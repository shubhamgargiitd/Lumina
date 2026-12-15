from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso
from backend.ingest import compute_sha256, ingest_folder
from backend.pipelines.face_adapter import DEFAULT_PREPROC_VERSION, ModelPackInfo
from backend.pipelines.faces import run_face_pipeline
from backend.pipelines.scenes import run_scene_pipeline
from backend.services.cache_store import PersistentCacheStore
from backend.stacks import rebuild
from lumina_grouping.features import Features, phashes as compute_phashes
from lumina_grouping.weights import DINO, SIGLIP


def _save_textured(
    path: Path,
    *,
    seed: int = 1,
    color: tuple[int, int, int] = (40, 90, 140),
    exif_dt: str | None = "2025:05:10 12:00:00",
) -> None:
    img = Image.new("RGB", (240, 180), color=color)
    draw = ImageDraw.Draw(img)
    for idx in range(20):
        x = (idx * 29 + seed * 11) % 210
        y = (idx * 23 + seed * 7) % 150
        draw.rectangle(
            [x, y, x + 22, y + 18],
            fill=(
                (color[0] + idx * 17) % 255,
                (color[1] + idx * 31) % 255,
                (color[2] + idx * 13) % 255,
            ),
        )
    if exif_dt:
        exif = Image.Exif()
        exif[36867] = exif_dt
        img.save(path, format="JPEG", exif=exif, quality=92)
    else:
        img.save(path, format="JPEG", quality=92)


def _norm_vec(seed_str: str, dim: int) -> np.ndarray:
    digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class _FakeFaceAnalyzer:
    def __init__(self, counter: dict[str, int]) -> None:
        self.counter = counter

    def get(self, bgr: np.ndarray):
        self.counter["calls"] += 1
        h, w = bgr.shape[:2]
        sig = hashlib.sha256(bgr.tobytes()[:4096]).hexdigest()
        emb = _norm_vec(f"face:{sig}", 512)
        return [
            SimpleNamespace(
                det_score=0.95,
                normed_embedding=emb,
                bbox=np.array([w * 0.2, h * 0.2, w * 0.6, h * 0.6], dtype=np.float32),
            )
        ]


class _FakeClipModel:
    def encode_text(self, tokens):
        import torch

        rows = []
        for idx in range(len(tokens)):
            rows.append(_norm_vec(f"cat:{idx}", 512))
        return torch.from_numpy(np.vstack(rows))

    def encode_image(self, batch_tensor):
        import torch

        arr = batch_tensor.detach().cpu().numpy()
        rows = []
        for idx in range(arr.shape[0]):
            sig = hashlib.sha256(arr[idx].tobytes()[:2048]).hexdigest()
            rows.append(_norm_vec(f"clip:{sig}", 512))
        return torch.from_numpy(np.vstack(rows))

    def to(self, _device):
        return self

    def eval(self):
        return self


def _install_fast_models(tmp_path: Path, monkeypatch) -> dict[str, int]:
    counts = {
        "feature_calls": 0,
        "face_load_calls": 0,
        "face_get_calls": 0,
        "clip_load_calls": 0,
    }
    weights_dir = tmp_path / "stub_weights"
    weights_dir.mkdir(exist_ok=True)
    (weights_dir / DINO.filename).write_bytes(b"stub_dino")
    (weights_dir / SIGLIP.filename).write_bytes(b"stub_siglip")
    monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(weights_dir))

    def _fake_extract(photos, _weights, _dir, _device, _progress):
        out = {}
        for p in photos:
            counts["feature_calls"] += 1
            with Image.open(p.path) as img:
                rgb = img.convert("RGB")
                hashes = compute_phashes(rgb)
            # Base seed on stem prefix before _edit/_copy only? No, true content hash so edits diverge naturally.
            out[p.sha256] = Features(
                dino=_norm_vec(f"dino:{p.sha256}", 1024),
                siglip=_norm_vec(f"siglip:{p.sha256}", 768),
                phashes=hashes,
            )
        return out

    monkeypatch.setattr("lumina_grouping.features.extract", _fake_extract)

    def _fake_load_face(cfg, _models_dir, _prefer_gpu):
        counts["face_load_calls"] += 1
        analyzer = _FakeFaceAnalyzer({"calls": 0})
        orig_get = analyzer.get

        def counted_get(bgr):
            counts["face_get_calls"] += 1
            return orig_get(bgr)

        analyzer.get = counted_get
        info = ModelPackInfo(
            model_name=cfg.model_name,
            path="stub",
            usable=True,
            model_fingerprint=f"{cfg.model_name}:stubfp123456",
            embedding_dim=512,
            roles_present=["detection", "recognition"],
            missing_required_roles=[],
            errors=[],
            sub_models=[],
            provenance="local_verified",
        )
        return analyzer, info

    monkeypatch.setattr("backend.pipelines.faces._load_face_analyzer", _fake_load_face)
    monkeypatch.setattr(
        "backend.pipelines.faces._verify_analyzer_providers",
        lambda _a, _g: {"active_providers": {"det": ["CPUExecutionProvider"]}},
    )

    def _fake_load_clip(_cfg, _models_dir, _device):
        counts["clip_load_calls"] += 1
        model = _FakeClipModel()

        def preprocess(img):
            import torch

            arr = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
            return torch.from_numpy(arr.transpose(2, 0, 1))

        def tokenizer(prompts):
            return list(prompts)

        return model, preprocess, tokenizer

    monkeypatch.setattr("backend.pipelines.scenes._load_clip_model", _fake_load_clip)
    return counts


def _stack_signature_map(db: Database) -> dict[str, set[str]]:
    """Return canonical map photo_rel_key -> set of co-member file names for active auto stacks."""
    rows = db.get_conn().execute(
        """
        SELECT sm.stack_id, p.file_path
        FROM stack_members sm
        JOIN photos p ON p.id = sm.photo_id
        ORDER BY sm.stack_id, p.file_path
        """
    ).fetchall()
    groups: dict[str, set[str]] = {}
    for r in rows:
        groups.setdefault(str(r["stack_id"]), set()).add(Path(r["file_path"]).name)
    out: dict[str, set[str]] = {}
    for members in groups.values():
        if len(members) >= 2:
            for m in members:
                out[m] = set(members)
    return out


def _clean_rebuild_stacks(folder: Path, tmp_dir: Path) -> dict[str, set[str]]:
    clean_data = tmp_dir
    clean_data.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    db = Database(clean_data / "gallery.db")
    try:
        folder_row = db.add_or_get_folder(str(folder.resolve()))
        ingest_folder(db, folder_row, clean_data, cfg.ingestion)
        rebuild(db, clean_data, False, lambda _m: None)
        return _stack_signature_map(db)
    finally:
        db.close()


def test_persistent_cache_warm_copy_rename_add_edit_remove(tmp_path: Path, monkeypatch) -> None:
    counts = _install_fast_models(tmp_path, monkeypatch)
    data = tmp_path / "catalog"
    models_dir = tmp_path / "models"
    cfg = AppConfig()
    cfg.faces.dbscan_min_samples = 1
    cfg.scenes.hdbscan_min_cluster_size = 2
    cfg.scenes.hdbscan_min_samples = 2

    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    p1 = photos_dir / "a1.jpg"
    p2 = photos_dir / "a2.jpg"
    p3 = photos_dir / "a3.jpg"
    p4 = photos_dir / "a4.jpg"
    _save_textured(p1, seed=1, color=(40, 80, 120), exif_dt="2025:05:10 12:00:00")
    _save_textured(p2, seed=2, color=(80, 40, 120), exif_dt="2025:05:10 12:00:02")
    _save_textured(p3, seed=3, color=(120, 80, 40), exif_dt="2025:05:10 12:05:00")
    _save_textured(p4, seed=4, color=(30, 110, 70), exif_dt="2025:05:10 12:15:00")
    original_hashes = {p.name: compute_sha256(p) for p in (p1, p2, p3, p4)}

    db = Database(data / "gallery.db")
    try:
        folder_row = db.add_or_get_folder(str(photos_dir.resolve()))

        # 1) Cold run
        ingest_folder(db, folder_row, data, cfg.ingestion)
        m_cold: dict[str, int] = {}
        assert rebuild(db, data, False, lambda _m: None, metrics_out=m_cold)
        face_cold = run_face_pipeline(db, data, models_dir, cfg.faces, cfg.hardware)
        scene_cold = run_scene_pipeline(db, data, models_dir, cfg.scenes, cfg.hardware)

        assert m_cold["feature_model_calls"] == 4
        assert face_cold["face_model_calls"] == 4
        assert scene_cold["clip_model_calls"] == 4
        assert counts["face_load_calls"] == 1
        assert counts["clip_load_calls"] == 1

        # 2) Warm unchanged run -> 0 model calls across all stages
        before = dict(counts)
        ingest_folder(db, folder_row, data, cfg.ingestion)
        m_warm: dict[str, int] = {}
        rebuild(db, data, False, lambda _m: None, metrics_out=m_warm)
        face_warm = run_face_pipeline(db, data, models_dir, cfg.faces, cfg.hardware)
        scene_warm = run_scene_pipeline(db, data, models_dir, cfg.scenes, cfg.hardware)

        assert m_warm["snapshot_hit"] == 1
        assert counts == before
        assert face_warm["face_model_calls"] == 0
        assert scene_warm["clip_model_calls"] == 0

        # 3) Exact binary copy added -> 0 model calls, grouped with p1, matches clean rebuild
        p1_copy = photos_dir / "a1_copy.jpg"
        shutil.copy2(p1, p1_copy)
        before = dict(counts)
        ingest_folder(db, folder_row, data, cfg.ingestion)
        m_copy: dict[str, int] = {}
        rebuild(db, data, False, lambda _m: None, metrics_out=m_copy)
        face_copy = run_face_pipeline(db, data, models_dir, cfg.faces, cfg.hardware)
        scene_copy = run_scene_pipeline(db, data, models_dir, cfg.scenes, cfg.hardware)

        assert m_copy["feature_model_calls"] == 0
        assert m_copy["feature_cache_hits"] == 4
        assert face_copy["face_model_calls"] == 0
        assert face_copy["face_cache_hits"] == 1
        assert scene_copy["clip_model_calls"] == 0
        # Binary copy inherits clip_embedding during ingest or hits cache; zero CLIP loads!
        assert counts == before
        assert _stack_signature_map(db) == _clean_rebuild_stacks(photos_dir, tmp_path / "clean_copy")

        # 4) Rename file -> 0 model calls across all stages
        p2_renamed = photos_dir / "a2_renamed.jpg"
        p2.rename(p2_renamed)
        before = dict(counts)
        ingest_folder(db, folder_row, data, cfg.ingestion)
        m_ren: dict[str, int] = {}
        rebuild(db, data, False, lambda _m: None, metrics_out=m_ren)
        face_ren = run_face_pipeline(db, data, models_dir, cfg.faces, cfg.hardware)
        scene_ren = run_scene_pipeline(db, data, models_dir, cfg.scenes, cfg.hardware)

        assert m_ren["feature_model_calls"] == 0
        assert face_ren["face_model_calls"] == 0
        assert scene_ren["clip_model_calls"] == 0
        assert counts == before

        # 5) Add 1 brand-new photo -> only 1 photo encoded in each stage, matches clean rebuild
        p5 = photos_dir / "a5_new.jpg"
        _save_textured(p5, seed=55, color=(180, 90, 60), exif_dt="2025:05:10 12:00:05")
        before = dict(counts)
        ingest_folder(db, folder_row, data, cfg.ingestion)
        m_add: dict[str, int] = {}
        rebuild(db, data, False, lambda _m: None, metrics_out=m_add)
        face_add = run_face_pipeline(db, data, models_dir, cfg.faces, cfg.hardware)
        scene_add = run_scene_pipeline(db, data, models_dir, cfg.scenes, cfg.hardware)

        assert m_add["feature_model_calls"] == 1
        assert face_add["face_model_calls"] == 1
        assert scene_add["clip_model_calls"] == 1
        assert counts["feature_calls"] - before["feature_calls"] == 1
        assert counts["face_get_calls"] - before["face_get_calls"] == 1
        assert _stack_signature_map(db) == _clean_rebuild_stacks(photos_dir, tmp_path / "clean_add")

        # 6) Edit 1 photo in-place -> only that 1 edited photo re-evaluated
        _save_textured(p3, seed=999, color=(200, 10, 10), exif_dt="2025:05:10 12:05:00")
        before = dict(counts)
        ingest_folder(db, folder_row, data, cfg.ingestion)
        m_edit: dict[str, int] = {}
        rebuild(db, data, False, lambda _m: None, metrics_out=m_edit)
        face_edit = run_face_pipeline(db, data, models_dir, cfg.faces, cfg.hardware)
        scene_edit = run_scene_pipeline(db, data, models_dir, cfg.scenes, cfg.hardware)

        assert m_edit["feature_model_calls"] == 1
        assert face_edit["face_model_calls"] == 1
        assert scene_edit["clip_model_calls"] == 1
        assert counts["feature_calls"] - before["feature_calls"] == 1

        # 7) Remove 1 photo -> 0 model calls, matches clean rebuild
        p4.unlink()
        before = dict(counts)
        ingest_folder(db, folder_row, data, cfg.ingestion)
        m_del: dict[str, int] = {}
        rebuild(db, data, False, lambda _m: None, metrics_out=m_del)
        face_del = run_face_pipeline(db, data, models_dir, cfg.faces, cfg.hardware)
        scene_del = run_scene_pipeline(db, data, models_dir, cfg.scenes, cfg.hardware)

        assert m_del["feature_model_calls"] == 0
        assert face_del["face_model_calls"] == 0
        assert scene_del["clip_model_calls"] == 0
        assert counts == before
        assert _stack_signature_map(db) == _clean_rebuild_stacks(photos_dir, tmp_path / "clean_del")

        # Original untouched files still have exact initial SHA-256
        assert compute_sha256(p1) == original_hashes["a1.jpg"]
    finally:
        db.close()


def test_cache_disconnected_drive_preserves_manual_decisions(tmp_path: Path, monkeypatch) -> None:
    _install_fast_models(tmp_path, monkeypatch)
    data = tmp_path / "catalog"
    monkeypatch.setenv("GALLERY_DATA_DIR", str(data))

    drive_a = tmp_path / "drive_a"
    drive_b = tmp_path / "drive_b"
    drive_a.mkdir()
    drive_b.mkdir()
    a1 = drive_a / "a1.jpg"
    a2 = drive_a / "a2.jpg"
    b1 = drive_b / "b1.jpg"
    _save_textured(a1, seed=10, color=(50, 80, 130))
    _save_textured(a2, seed=11, color=(130, 80, 50))
    _save_textured(b1, seed=20, color=(40, 140, 90))

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=data, config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        f_a = client.post("/api/folders", json={"path": str(drive_a), "trigger_scan": False}).json()["folder"]["id"]
        f_b = client.post("/api/folders", json={"path": str(drive_b), "trigger_scan": False}).json()["folder"]["id"]

        db = app.state.db
        ingest_folder(db, db.get_folder(f_a), data, cfg.ingestion)
        ingest_folder(db, db.get_folder(f_b), data, cfg.ingestion)
        rebuild(db, data, False, lambda _m: None)

        # User manually merges a1 + a2 into one stack and pins a2 as cover
        pids = [
            r["id"]
            for r in db.get_conn().execute(
                "SELECT id FROM photos WHERE folder_id = ? ORDER BY id", (f_a,)
            ).fetchall()
        ]
        merge_resp = client.post(
            "/api/stacks/merge",
            json={"photo_ids": pids, "group_type": "similar_stack", "cover_photo_id": pids[1]},
        )
        assert merge_resp.status_code == 200
        stack_id = merge_resp.json()["stack_id"]

        # Disconnect drive_a (rename directory away) and add a new photo to drive_b
        drive_a_offline = tmp_path / "drive_a_unplugged"
        drive_a.rename(drive_a_offline)
        b2 = drive_b / "b2.jpg"
        _save_textured(b2, seed=21, color=(90, 160, 40))

        # BackgroundWorker scan marks drive_a offline, keeps its indexed photos & manual merge intact
        worker = app.state.worker
        from backend.worker import ScanJob

        worker._execute_job(ScanJob(job_id="offline_test", folder_id=None, recluster_only=False))

        folder_a_row = db.get_folder(f_a)
        assert folder_a_row["status"] == "offline"
        assert len(db.get_folder_photo_index(f_a)) == 2

        stack_row = client.get(f"/api/stacks/{stack_id}")
        assert stack_row.status_code == 200
        assert stack_row.json()["cover_photo_id"] == pids[1]
        assert {m["photo_id"] for m in stack_row.json()["members"]} == set(pids)

        # Reconnect drive_a and rescan -> recovers cleanly to idle
        drive_a_offline.rename(drive_a)
        worker._execute_job(ScanJob(job_id="reconnect_test", folder_id=None, recluster_only=False))
        assert db.get_folder(f_a)["status"] == "idle"
        assert client.get(f"/api/stacks/{stack_id}").json()["cover_photo_id"] == pids[1]


def test_cache_corruption_recovery_budget_eviction_and_settings_invalidation(
    tmp_path: Path, monkeypatch
) -> None:
    counts = _install_fast_models(tmp_path, monkeypatch)
    data = tmp_path / "catalog"
    monkeypatch.setenv("GALLERY_DATA_DIR", str(data))

    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    p1 = photos_dir / "c1.jpg"
    p2 = photos_dir / "c2.jpg"
    _save_textured(p1, seed=31, color=(70, 90, 110))
    _save_textured(p2, seed=32, color=(110, 90, 70))

    # Zero-pickle verification in cache_store source
    cache_src = Path(__file__).resolve().parents[1] / "services" / "cache_store.py"
    assert "import pickle" not in cache_src.read_text(encoding="utf-8")

    # Budget eviction test (64 KiB floor -> insert 24 * 4 KiB vectors = 96 KiB -> evicts down below 64 KiB)
    small_cache = PersistentCacheStore(tmp_path / "budget_dir", max_cache_bytes=65536)
    try:
        blob = np.ones(1024, dtype=np.float32).tobytes()
        for idx in range(24):
            small_cache.put_clip_embedding(f"sha_{idx:02d}", "ViT-B-32", "stub", "clip_v1", blob)
        stats = small_cache.get_stats()
        assert stats["tracked_payload_bytes"] <= 65536
        assert stats["entries"]["media_clip_cache"] < 24
    finally:
        small_cache.close()

    # App settings invalidation + cache stats/rebuild preserving manual decisions
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=data, config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        db = app.state.db
        folder_row = db.add_or_get_folder(str(photos_dir.resolve()))
        ingest_folder(db, folder_row, data, cfg.ingestion)
        rebuild(db, data, False, lambda _m: None)
        run_face_pipeline(db, data, tmp_path / "models", cfg.faces, cfg.hardware)

        # Manual stack override added
        pids = [r["id"] for r in db.get_conn().execute("SELECT id FROM photos ORDER BY id").fetchall()]
        client.post("/api/stacks/merge", json={"photo_ids": pids, "group_type": "similar_stack"})

        stats_before = client.get("/api/cache/stats").json()
        assert stats_before["tracked_payload_bytes"] > 0

        # Changing faces.det_thresh invalidates faces_processed while keeping prior cache entry separate
        patch_resp = client.patch("/api/settings", json={"faces": {"det_thresh": 0.42}})
        assert patch_resp.status_code == 200
        pending_after_thresh = db.get_pending_face_photos()
        assert len(pending_after_thresh) == 2

        face_recheck = run_face_pipeline(db, data, tmp_path / "models", cfg.faces, cfg.hardware)
        assert face_recheck["face_model_calls"] == 2

        # Switch back to original threshold -> hits original cached settings_hash cleanly!
        client.patch("/api/settings", json={"faces": {"det_thresh": 0.55}})
        face_reverted = run_face_pipeline(db, data, tmp_path / "models", cfg.faces, cfg.hardware)
        assert face_reverted["face_model_calls"] == 0
        assert face_reverted["face_cache_hits"] == 2

        # Rebuild caches clears cache.db & snapshot but preserves manual stack_overrides
        rebuild_resp = client.post("/api/cache/rebuild")
        assert rebuild_resp.status_code == 200
        assert rebuild_resp.json()["manual_decisions_preserved"] is True
        active_overrides = db.get_conn().execute(
            "SELECT COUNT(*) FROM stack_overrides WHERE undone_at IS NULL"
        ).fetchone()[0]
        assert active_overrides == 1

    # Corrupt cache.db file directly -> PersistentCacheStore quarantines & recovers without touching gallery.db
    cache_path = data / "cache.db"
    gallery_before = hashlib.sha256((data / "gallery.db").read_bytes()).hexdigest()
    cache_path.write_bytes(b"corrupted sqlite header bytes !!!")
    recovered = PersistentCacheStore(data)
    try:
        assert recovered.corruption_recoveries >= 1
        assert recovered.get_stats()["entries"]["media_face_cache"] == 0
    finally:
        recovered.close()
    assert hashlib.sha256((data / "gallery.db").read_bytes()).hexdigest() == gallery_before


def test_cancellation_keeps_last_committed_snapshot(tmp_path: Path, monkeypatch) -> None:
    _install_fast_models(tmp_path, monkeypatch)
    data = tmp_path / "catalog"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    p1 = photos_dir / "s1.jpg"
    p2 = photos_dir / "s1_copy.jpg"
    _save_textured(p1, seed=41, color=(80, 120, 160))
    shutil.copy2(p1, p2)

    cfg = AppConfig()
    db = Database(data / "gallery.db")
    try:
        folder_row = db.add_or_get_folder(str(photos_dir.resolve()))
        ingest_folder(db, folder_row, data, cfg.ingestion)
        rebuild(db, data, False, lambda _m: None)
        snap_before = db.get_conn().execute("SELECT signature FROM stack_snapshot").fetchone()[0]
        count_before = db.get_conn().execute("SELECT COUNT(*) FROM stack_members").fetchone()[0]
        assert count_before == 2

        # Add 3rd photo, start rebuild with cancellation partway through
        p3 = photos_dir / "s3.jpg"
        _save_textured(p3, seed=42, color=(150, 90, 30))
        ingest_folder(db, folder_row, data, cfg.ingestion)

        def abort_progress(msg: str) -> None:
            if "Verifying" in msg or "Saving" in msg:
                raise InterruptedError("Simulated cancel")

        try:
            rebuild(db, data, False, abort_progress)
        except InterruptedError:
            pass

        # Previous committed snapshot & stack members remain intact and usable
        assert db.get_conn().execute("SELECT signature FROM stack_snapshot").fetchone()[0] == snap_before
        assert db.get_conn().execute("SELECT COUNT(*) FROM stack_members").fetchone()[0] == count_before
    finally:
        db.close()
