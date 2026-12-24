from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil
import sqlite3
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from backend.api import _prune_preview_cache, _stat_version_token, create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso
from backend.ingest import IngestSummary, ingest_folder
from backend.pipelines.search import evict_idle_text_encoder, unload_text_encoder
from backend.services.people_ops import get_people_overview
from backend.services.stack_ops import StackOpsError, _rebuild_or_queue
from backend.stacks import (
    EvidenceCacheMissError,
    _core_row_tuples,
    _rows,
    _serialize_evidence,
    photo_key,
    rebuild,
)
from backend.worker import BackgroundWorker, ProgressBroadcaster, ScanJob
from lumina_grouping.engine import DEFAULT_POLICY, DINO, SIGLIP
from lumina_grouping.features import Features, candidates
from lumina_grouping.rules import AUTO, EXACT, Evidence


def _save_rgb(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64), fmt: str = "JPEG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"quality": 90} if fmt == "JPEG" else {}
    Image.new("RGB", size, color=color).save(path, format=fmt, **save_kwargs)


def _reference_candidates(feats: dict[str, Features], k: int, radius: int) -> set[tuple[str, str]]:
    keys = sorted(feats)
    if len(keys) < 2:
        return set()
    matrix = np.stack([feats[key].dino for key in keys])
    hashes = np.array([feats[key].phashes for key in keys], dtype=np.uint64)
    out: set[tuple[str, str]] = set()
    for i, key in enumerate(keys):
        scores = np.einsum("ij,j->i", matrix, matrix[i])
        scores[i] = -np.inf
        top = np.argsort(-scores, kind="stable")[: min(k, len(keys) - 1)]
        close = np.bitwise_count(hashes ^ hashes[i, 0]).min(axis=1) <= radius
        for j in np.union1d(top, np.flatnonzero(close)):
            if i != j:
                out.add((key, keys[j]) if i < j else (keys[j], key))
    return out


def test_db_user_version_migration_and_grouping_section(tmp_path: Path) -> None:
    # Fresh DB starts at SCHEMA_VERSION (4) with captured_iso, partial sample index, FTS5, and stack covers.
    fresh_path = tmp_path / "fresh.db"
    db = Database(fresh_path)
    try:
        conn = db.get_conn()
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == Database.SCHEMA_VERSION == 4
        photo_cols = {r["name"] for r in conn.execute("PRAGMA table_info(photos)").fetchall()}
        assert "captured_iso" in photo_cols
        indexes = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert "idx_faces_person_sample" in indexes

        # grouping_section nesting and exception safety
        assert db.is_grouping_active() is False
        with db.grouping_section():
            assert db.is_grouping_active() is True
            with db.grouping_section():
                assert db.is_grouping_active() is True
            assert db.is_grouping_active() is True
        assert db.is_grouping_active() is False

        with pytest.raises(RuntimeError, match="boom"):
            with db.grouping_section():
                assert db.is_grouping_active() is True
                raise RuntimeError("boom")
        assert db.is_grouping_active() is False

        # get_photo_media_paths includes sha256
        folder = db.add_or_get_folder(str(tmp_path))
        now = utc_now_iso()
        with db.write_tx() as tx:
            cur = tx.execute(
                """
                INSERT INTO photos (
                    folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                    effective_at, thumbnail_path, ingest_status, created_at, updated_at
                ) VALUES (?, ?, 'a.jpg', 10, 1, 'deadbeef01234567', ?, 'de/dead.webp', 'indexed', ?, ?)
                """,
                (int(folder["id"]), str(tmp_path / "a.jpg"), now, now, now),
            )
            pid = int(cur.lastrowid)
        media = db.get_photo_media_paths(pid)
        assert media is not None
        assert media["sha256"] == "deadbeef01234567"
    finally:
        db.close()

    # Legacy v0 DB missing captured_iso upgrades cleanly to v2 without losing rows.
    v0_path = tmp_path / "legacy_v0.db"
    now = utc_now_iso()
    with closing(sqlite3.connect(str(v0_path))) as raw:
        raw.execute(
            """
            CREATE TABLE folders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL UNIQUE,
                added_at TEXT NOT NULL,
                last_scanned_at TEXT,
                status TEXT NOT NULL DEFAULT 'idle',
                photo_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        raw.execute(
            """
            CREATE TABLE photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folder_id INTEGER NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                file_name TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                effective_at TEXT NOT NULL,
                ingest_status TEXT NOT NULL DEFAULT 'indexed',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        raw.execute("INSERT INTO folders (path, added_at) VALUES (?, ?)", (str(tmp_path), now))
        raw.execute(
            """
            INSERT INTO photos (
                folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                effective_at, created_at, updated_at
            ) VALUES (1, ?, 'legacy.jpg', 42, 100, 'abc123', ?, ?, ?)
            """,
            (str(tmp_path / "legacy.jpg"), now, now, now),
        )
        raw.commit()

    v0_db = Database(v0_path)
    try:
        conn = v0_db.get_conn()
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == Database.SCHEMA_VERSION == 4
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(photos)").fetchall()}
        assert "captured_iso" in cols
        kept = conn.execute("SELECT file_name FROM photos").fetchall()
        assert [r["file_name"] for r in kept] == ["legacy.jpg"]
    finally:
        v0_db.close()

    # Re-opening upgraded DB is idempotent.
    v0_reopen = Database(v0_path)
    try:
        assert int(v0_reopen.get_conn().execute("PRAGMA user_version").fetchone()[0]) == Database.SCHEMA_VERSION == 4
    finally:
        v0_reopen.close()

    # Pre-v2 DB (user_version = 1) missing captured_iso and idx_faces_person_sample upgrades to v2.
    v1_path = tmp_path / "legacy_v1.db"
    with closing(sqlite3.connect(str(v1_path))) as raw:
        raw.execute(
            """
            CREATE TABLE photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folder_id INTEGER NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                file_name TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                taken_at TEXT,
                effective_at TEXT NOT NULL,
                camera_make TEXT,
                camera_model TEXT,
                lens_model TEXT,
                exif_json TEXT,
                gps_lat REAL,
                gps_lon REAL,
                thumbnail_path TEXT,
                clip_embedding BLOB,
                trip_cluster_id INTEGER,
                scene_cluster_id INTEGER,
                scene_category TEXT,
                scene_category_score REAL,
                faces_processed INTEGER NOT NULL DEFAULT 0,
                clip_processed INTEGER NOT NULL DEFAULT 0,
                favorite INTEGER NOT NULL DEFAULT 0,
                ingest_status TEXT NOT NULL DEFAULT 'indexed',
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        raw.execute(
            """
            CREATE TABLE faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id INTEGER NOT NULL,
                person_cluster_id INTEGER,
                det_score REAL NOT NULL
            )
            """
        )
        raw.execute("PRAGMA user_version = 1")
        raw.commit()

    v1_db = Database(v1_path)
    try:
        conn = v1_db.get_conn()
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == Database.SCHEMA_VERSION == 4
        assert "captured_iso" in {r["name"] for r in conn.execute("PRAGMA table_info(photos)").fetchall()}
        indexes = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert "idx_faces_person_sample" in indexes
    finally:
        v1_db.close()


def test_stack_rebuild_cached_evidence_only_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    empty_weights = tmp_path / "empty_weights"
    fake_weights = tmp_path / "fake_weights"
    empty_weights.mkdir()
    fake_weights.mkdir()

    p1 = photos_dir / "copy1.jpg"
    p2 = photos_dir / "copy2.jpg"
    _save_rgb(p1, (30, 80, 190))
    shutil.copyfile(p1, p2)

    db = Database(data_dir / "gallery.db")
    try:
        cfg = AppConfig()
        folder = db.add_or_get_folder(str(photos_dir))
        assert ingest_folder(db, folder, data_dir, cfg.ingestion).new_photos == 2

        # Exact-only mode (full=False) must succeed even with cached_evidence_only=True.
        monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(empty_weights))
        assert (
            rebuild(
                db,
                data_dir,
                False,
                lambda _m: None,
                force_recluster_from_cache=True,
                cached_evidence_only=True,
            )
            is False
        )

        # Full mode (weights files present) with missing stack_pair_evidence must raise.
        (fake_weights / DINO.filename).write_bytes(b"placeholder")
        (fake_weights / SIGLIP.filename).write_bytes(b"placeholder")
        monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(fake_weights))
        with db.write_tx() as tx:
            tx.execute("DELETE FROM stack_pair_evidence")
            tx.execute("DELETE FROM stack_snapshot")

        with pytest.raises(EvidenceCacheMissError):
            rebuild(
                db,
                data_dir,
                False,
                lambda _m: None,
                force_recluster_from_cache=True,
                cached_evidence_only=True,
            )

        # Seed matching stack_pair_evidence -> cached_evidence_only=True succeeds.
        rows = _rows(db.get_conn())
        version = f"2:{DEFAULT_POLICY}:True:{DINO.sha256}:{SIGLIP.sha256}"
        lib_sig = sha256((version + repr(_core_row_tuples(rows))).encode()).hexdigest()
        k1 = photo_key(rows[0]["file_path"], rows[0]["sha256"])
        k2 = photo_key(rows[1]["file_path"], rows[1]["sha256"])
        lk, rk = sorted((k1, k2))
        ev = Evidence(
            left_id=lk,
            right_id=rk,
            sha256_match=True,
            dino_cosine=None,
            siglip_cosine=None,
            phash_distance=None,
            time_delta_sec=None,
            same_day=None,
            trip_conflict=False,
            tentative_count=0,
            inlier_match_count=0,
            coverage=0.0,
            median_error=None,
            detail_cosine=None,
            changed_fraction=None,
            grid_drift=None,
            predicted_type=EXACT,
            decision=AUTO,
            match_type=EXACT,
            confidence=1.0,
            reason="identical SHA-256",
        )
        serialized = _serialize_evidence({(lk, rk): ev})
        with db.write_tx() as tx:
            tx.executemany(
                """
                INSERT INTO stack_pair_evidence (library_signature, left_key, right_key, evidence_json)
                VALUES (?, ?, ?, ?)
                """,
                [(lib_sig, left_k, right_k, ej) for left_k, right_k, ej in serialized],
            )

        metrics: dict[str, int] = {}
        assert (
            rebuild(
                db,
                data_dir,
                False,
                lambda _m: None,
                force_recluster_from_cache=True,
                cached_evidence_only=True,
                metrics_out=metrics,
            )
            is True
        )
        assert metrics["evidence_cache_hit"] == 1
    finally:
        db.close()


def test_stack_routes_grouping_lock_and_202_queueing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "catalog"
    photos_dir = tmp_path / "photos"
    empty_weights = tmp_path / "empty_weights"
    empty_weights.mkdir()
    monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(empty_weights))

    p1 = photos_dir / "copy1.jpg"
    p2 = photos_dir / "copy2.jpg"
    p3 = photos_dir / "copy3.jpg"
    p4 = photos_dir / "solo_a.jpg"
    p5 = photos_dir / "solo_b.jpg"
    _save_rgb(p1, (40, 80, 160))
    shutil.copyfile(p1, p2)
    shutil.copyfile(p1, p3)
    _save_rgb(p4, (200, 40, 40))
    _save_rgb(p5, (40, 200, 80))

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=data_dir, config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        db: Database = app.state.db
        folder = db.add_or_get_folder(str(photos_dir))
        assert ingest_folder(db, folder, data_dir, cfg.ingestion).new_photos == 5
        rebuild(db, data_dir, False, lambda _m: None)

        grouped = client.get("/api/photos", params={"grouped": True, "limit": 50}).json()["items"]
        stack_item = next(item for item in grouped if item["stack_size"] == 3)
        sid = stack_item["stack_id"]
        details = client.get(f"/api/stacks/{sid}").json()
        copy3_id = next(m["photo_id"] for m in details["members"] if m["file_name"] == "copy3.jpg")

        flat = client.get("/api/photos", params={"grouped": False, "limit": 50}).json()["items"]
        solo_a_id = next(p["id"] for p in flat if p["file_name"] == "solo_a.jpg")
        solo_b_id = next(p["id"] for p in flat if p["file_name"] == "solo_b.jpg")

        def _insert_suggestion(pid_l: int, pid_r: int) -> int:
            rows = db.get_conn().execute(
                "SELECT id, file_path, sha256 FROM photos WHERE id IN (?, ?)",
                (pid_l, pid_r),
            ).fetchall()
            keys = sorted(photo_key(r["file_path"], r["sha256"]) for r in rows)
            with db.write_tx() as tx:
                cur = tx.execute(
                    """
                    INSERT INTO stack_review_suggestions (
                        left_photo_id, right_photo_id, left_key, right_key,
                        group_type, confidence, reason, status, created_at
                    ) VALUES (?, ?, ?, ?, 'similar_stack', 0.85, 'Test cue', 'pending', ?)
                    """,
                    (pid_l, pid_r, keys[0], keys[1], utc_now_iso()),
                )
                return int(cur.lastrowid)

        sug_dismiss = _insert_suggestion(solo_a_id, solo_b_id)

        # While background grouping is active, mutating routes return 409; dismiss still succeeds.
        with db.grouping_section():
            assert client.patch(f"/api/stacks/{sid}", params={"expanded": True}).status_code == 409
            for resp in (
                client.post(f"/api/stacks/{sid}/remove-outlier", json={"photo_id": copy3_id}),
                client.post(f"/api/stacks/{sid}/split"),
                client.post("/api/stacks/merge", json={"photo_ids": [solo_a_id, solo_b_id]}),
                client.post("/api/stacks/undo"),
                client.post(f"/api/stacks/suggestions/{sug_dismiss}/resolve", json={"action": "accept"}),
                client.post(f"/api/stacks/suggestions/{sug_dismiss}/resolve", json={"action": "reject"}),
            ):
                assert resp.status_code == 409
                assert resp.json()["detail"]["code"] == "grouping_active"

            dismiss_res = client.post(
                f"/api/stacks/suggestions/{sug_dismiss}/resolve", json={"action": "dismiss"}
            )
            assert dismiss_res.status_code == 200
            assert dismiss_res.json()["status"] == "dismissed"

            # Direct _rebuild_or_queue check when grouping becomes active after commit.
            class _StubWorker:
                def enqueue_scan(self, *, recluster_only: bool = False) -> str:
                    assert recluster_only is True
                    return "job_grp"

            assert (
                _rebuild_or_queue(
                    db,
                    data_dir,
                    False,
                    cached_evidence_only=True,
                    worker=_StubWorker(),
                    cache_store=None,
                )
                == "job_grp"
            )
            with pytest.raises(StackOpsError) as exc_info:
                _rebuild_or_queue(
                    db,
                    data_dir,
                    False,
                    cached_evidence_only=True,
                    worker=None,
                    cache_store=None,
                )
            assert exc_info.value.status_code == 409
            assert exc_info.value.code == "grouping_active"

        # Evidence cache miss returns 202 Accepted and queues background recluster_only job.
        queued_calls: list[dict[str, object]] = []

        def fake_enqueue(**kwargs):
            queued_calls.append(kwargs)
            return "job_q1"

        def raise_cache_miss(*_args, **_kwargs):
            raise EvidenceCacheMissError("missing pair evidence")

        monkeypatch.setattr("backend.services.stack_ops.rebuild", raise_cache_miss)
        monkeypatch.setattr(app.state.worker, "enqueue_scan", fake_enqueue)

        rem = client.post(f"/api/stacks/{sid}/remove-outlier", json={"photo_id": copy3_id})
        assert rem.status_code == 202
        assert rem.json()["status"] == "queued"
        assert rem.json()["queued"] is True
        assert rem.json()["job_id"] == "job_q1"
        assert rem.json()["removed_photo_id"] == copy3_id

        spl = client.post(f"/api/stacks/{sid}/split")
        assert spl.status_code == 202
        assert spl.json()["status"] == "queued"
        assert spl.json()["queued"] is True
        assert spl.json()["job_id"] == "job_q1"

        mrg = client.post(
            "/api/stacks/merge",
            json={"photo_ids": [solo_a_id, solo_b_id], "cover_photo_id": solo_b_id},
        )
        assert mrg.status_code == 202
        assert mrg.json()["status"] == "queued"
        assert mrg.json()["queued"] is True
        assert mrg.json()["job_id"] == "job_q1"
        assert mrg.json()["stack_id"] is None

        und = client.post("/api/stacks/undo")
        assert und.status_code == 202
        assert und.json()["status"] == "queued"
        assert und.json()["queued"] is True
        assert und.json()["job_id"] == "job_q1"
        assert und.json()["undone_sequence"] is not None

        sug_accept = _insert_suggestion(solo_a_id, copy3_id)
        acc = client.post(f"/api/stacks/suggestions/{sug_accept}/resolve", json={"action": "accept"})
        assert acc.status_code == 202
        assert acc.json()["status"] == "queued"
        assert acc.json()["queued"] is True
        assert acc.json()["job_id"] == "job_q1"
        assert acc.json()["suggestion_id"] == sug_accept
        assert (
            db.get_conn()
            .execute("SELECT status FROM stack_review_suggestions WHERE id = ?", (sug_accept,))
            .fetchone()["status"]
            == "accepted"
        )

        sug_reject = _insert_suggestion(solo_b_id, copy3_id)
        rej = client.post(f"/api/stacks/suggestions/{sug_reject}/resolve", json={"action": "reject"})
        assert rej.status_code == 202
        assert rej.json()["status"] == "queued"
        assert rej.json()["queued"] is True
        assert rej.json()["job_id"] == "job_q1"
        assert rej.json()["suggestion_id"] == sug_reject
        assert (
            db.get_conn()
            .execute("SELECT status FROM stack_review_suggestions WHERE id = ?", (sug_reject,))
            .fetchone()["status"]
            == "rejected"
        )

        assert len(queued_calls) == 6
        assert all(call == {"recluster_only": True} for call in queued_calls)


def test_verify_hashes_endpoint_and_worker_no_coalesce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "catalog"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True)

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    db = Database(data_dir / "gallery.db")
    try:
        folder = db.add_or_get_folder(str(photos_dir))
        fid = int(folder["id"])
        job_starts: list[bool] = []
        worker = BackgroundWorker(
            db,
            data_dir,
            cfg,
            ProgressBroadcaster(),
            on_job_start=lambda: job_starts.append(True),
        )

        # Unstarted worker: verify_hashes=False coalesces, verify_hashes=True stays distinct.
        j1 = worker.enqueue_scan(folder_id=fid, verify_hashes=False)
        j2 = worker.enqueue_scan(folder_id=fid, verify_hashes=False)
        j3 = worker.enqueue_scan(folder_id=fid, verify_hashes=True)
        j4 = worker.enqueue_scan(folder_id=fid, verify_hashes=True)
        assert j2 == j1
        assert j3 != j1
        assert j4 == j3

        captured_verify: list[bool] = []

        def fake_ingest(_db, _folder, _data_dir, _cfg, **kwargs):
            captured_verify.append(bool(kwargs.get("verify_hashes", False)))
            return IngestSummary()

        monkeypatch.setattr("backend.worker.ingest_folder", fake_ingest)
        monkeypatch.setattr("backend.stacks.rebuild", lambda *_args, **_kwargs: True)
        monkeypatch.setattr("backend.worker.run_face_pipeline", lambda *_args, **_kwargs: {})
        monkeypatch.setattr("backend.worker.run_location_pipeline", lambda *_args, **_kwargs: {})
        monkeypatch.setattr("backend.worker.run_scene_pipeline", lambda *_args, **_kwargs: {})

        worker._execute_job(ScanJob(job_id=j3, folder_id=fid, verify_hashes=True))
        assert captured_verify == [True]
        assert job_starts == [True]
    finally:
        db.close()

    # HTTP route forwarding check
    app = create_app(cfg, data_dir=tmp_path / "http_catalog", config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        http_fid = int(app.state.db.add_or_get_folder(str(photos_dir))["id"])
        calls: list[dict[str, object]] = []

        def spy_enqueue(**kwargs):
            calls.append(kwargs)
            return f"job_{len(calls)}"

        monkeypatch.setattr(app.state.worker, "enqueue_scan", spy_enqueue)
        assert client.post(f"/api/folders/{http_fid}/rescan").status_code == 200
        assert client.post(f"/api/folders/{http_fid}/rescan?verify_hashes=true").status_code == 200
        assert (
            client.post("/api/jobs/scan", json={"folder_id": http_fid, "verify_hashes": True}).status_code
            == 200
        )
        assert calls == [
            {"folder_id": http_fid, "verify_hashes": False},
            {"folder_id": http_fid, "verify_hashes": True},
            {"folder_id": http_fid, "recluster_only": False, "verify_hashes": True},
        ]


def test_media_conditional_immutable_headers_and_tiff_preview_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "catalog"
    photos_dir = tmp_path / "photos"
    jpg_path = photos_dir / "thumb.jpg"
    tif_path = photos_dir / "preview.tif"
    _save_rgb(jpg_path, (90, 140, 210), size=(64, 48), fmt="JPEG")
    _save_rgb(tif_path, (210, 90, 40), size=(40, 32), fmt="TIFF")

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=data_dir, config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        db: Database = app.state.db
        folder = db.add_or_get_folder(str(photos_dir))
        assert ingest_folder(db, folder, data_dir, cfg.ingestion).new_photos == 2

        rows = {
            r["file_name"]: dict(r)
            for r in db.get_conn().execute("SELECT id, file_name, sha256 FROM photos").fetchall()
        }
        jpg_id = int(rows["thumb.jpg"]["id"])
        jpg_v = str(rows["thumb.jpg"]["sha256"])[:8]
        tif_id = int(rows["preview.tif"]["id"])

        # Thumbnail conditional immutable Cache-Control
        assert client.get(f"/api/media/thumb/{jpg_id}").headers["cache-control"] == "no-cache"
        assert client.get(f"/api/media/thumb/{jpg_id}?v=badtoken").headers["cache-control"] == "no-cache"
        assert (
            client.get(f"/api/media/thumb/{jpg_id}?v={jpg_v}").headers["cache-control"]
            == "public, max-age=31536000, immutable"
        )

        # Avatar conditional immutable Cache-Control
        avatar_file = data_dir / "avatars" / "person_1.webp"
        _save_rgb(avatar_file, (50, 50, 50), size=(16, 16), fmt="WEBP")
        now = utc_now_iso()
        with db.write_tx() as tx:
            cur = tx.execute(
                """
                INSERT INTO person_clusters (name, avatar_path, face_count, photo_count, created_at, updated_at)
                VALUES ('Test Person', 'person_1.webp', 1, 1, ?, ?)
                """,
                (now, now),
            )
            person_id = int(cur.lastrowid)
        avatar_v = _stat_version_token(avatar_file)
        assert avatar_v is not None
        assert client.get(f"/api/media/avatar/{person_id}").headers["cache-control"] == "no-cache"
        assert client.get(f"/api/media/avatar/{person_id}?v=wrong").headers["cache-control"] == "no-cache"
        assert (
            client.get(f"/api/media/avatar/{person_id}?v={avatar_v}").headers["cache-control"]
            == "public, max-age=31536000, immutable"
        )

        # Face crop conditional immutable Cache-Control
        crop_file = data_dir / "face_crops" / "face_1.webp"
        _save_rgb(crop_file, (70, 120, 70), size=(16, 16), fmt="WEBP")
        monkeypatch.setattr(
            "backend.routes.media.get_or_create_face_crop", lambda _db, _dd, _fid: crop_file
        )
        crop_v = _stat_version_token(crop_file)
        assert crop_v is not None
        assert client.get("/api/media/face/1").headers["cache-control"] == "no-cache"
        assert client.get("/api/media/face/1?v=wrong").headers["cache-control"] == "no-cache"
        assert (
            client.get(f"/api/media/face/1?v={crop_v}").headers["cache-control"]
            == "public, max-age=31536000, immutable"
        )

        # TIFF preview cache: first request decodes & persists JPEG, second serves from disk.
        open_calls = 0
        orig_open = Image.open

        def counted_open(*args, **kwargs):
            nonlocal open_calls
            open_calls += 1
            return orig_open(*args, **kwargs)

        monkeypatch.setattr("backend.routes.media.Image.open", counted_open)

        first = client.get(f"/api/media/full/{tif_id}")
        assert first.status_code == 200
        assert first.headers["content-type"] == "image/jpeg"
        assert open_calls == 1
        with orig_open(io.BytesIO(first.content)) as decoded:
            assert decoded.size == (40, 32)
        cached_files = list((data_dir / "preview_cache").glob("*.jpg"))
        assert len(cached_files) == 1

        second = client.get(f"/api/media/full/{tif_id}")
        assert second.status_code == 200
        assert second.headers["content-type"] == "image/jpeg"
        assert open_calls == 1

        # In-place modification invalidates cache entry by size/mtime_ns.
        tif_path.write_bytes(b"corrupt tiff bytes")
        corrupt_resp = client.get(f"/api/media/full/{tif_id}")
        assert corrupt_resp.status_code == 422
        assert open_calls == 2

    # _prune_preview_cache enforces max_files (preserving keep_path) and max_bytes.
    prune_dir = tmp_path / "prune_cache"
    prune_dir.mkdir()
    files = []
    for idx in range(4):
        f = prune_dir / f"p_{idx}.jpg"
        f.write_bytes(b"x" * 100)
        ts = 1_700_000_000 + idx * 10
        os.utime(f, (ts, ts))
        files.append(f)

    _prune_preview_cache(prune_dir, max_bytes=10_000, max_files=2, keep_path=files[0])
    remaining = sorted(p.name for p in prune_dir.glob("*.jpg"))
    assert remaining == ["p_0.jpg", "p_3.jpg"]

    for idx in range(1, 3):
        f = prune_dir / f"p_{idx}.jpg"
        f.write_bytes(b"y" * 100)
        ts = 1_700_000_100 + idx * 10
        os.utime(f, (ts, ts))
    _prune_preview_cache(prune_dir, max_bytes=200, max_files=10)
    assert sum(p.stat().st_size for p in prune_dir.glob("*.jpg")) <= 200


def test_people_overview_sample_faces_cte(tmp_path: Path) -> None:
    db = Database(tmp_path / "people.db")
    try:
        folder = db.add_or_get_folder(str(tmp_path))
        now = utc_now_iso()
        emb = np.ones(4, dtype=np.float32).tobytes()
        with db.write_tx() as tx:
            photo_ids: list[int] = []
            for idx in range(7):
                cur = tx.execute(
                    """
                    INSERT INTO photos (
                        folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                        effective_at, ingest_status, created_at, updated_at
                    ) VALUES (?, ?, ?, 10, 1, ?, ?, 'indexed', ?, ?)
                    """,
                    (
                        int(folder["id"]),
                        str(tmp_path / f"p{idx}.jpg"),
                        f"p{idx}.jpg",
                        f"{idx:064x}",
                        now,
                        now,
                        now,
                    ),
                )
                photo_ids.append(int(cur.lastrowid))

            p1 = int(
                tx.execute(
                    "INSERT INTO person_clusters (name, face_count, photo_count, created_at, updated_at) VALUES ('Alice', 6, 5, ?, ?)",
                    (now, now),
                ).lastrowid
            )
            p2 = int(
                tx.execute(
                    "INSERT INTO person_clusters (name, face_count, photo_count, created_at, updated_at) VALUES ('Bob', 2, 2, ?, ?)",
                    (now, now),
                ).lastrowid
            )

            def add_face(pid: int, person_id: int, score: float) -> int:
                return int(
                    tx.execute(
                        """
                        INSERT INTO faces (
                            photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                            det_score, embedding, person_cluster_id
                        ) VALUES (?, 0.1, 0.1, 0.5, 0.5, ?, ?, ?)
                        """,
                        (pid, score, emb, person_id),
                    ).lastrowid
                )

            f_p1_1a = add_face(photo_ids[0], p1, 0.99)
            _f_p1_1b = add_face(photo_ids[0], p1, 0.98)  # same photo, lower score -> skipped
            f_p1_2 = add_face(photo_ids[1], p1, 0.90)
            f_p1_3 = add_face(photo_ids[2], p1, 0.80)
            f_p1_4 = add_face(photo_ids[3], p1, 0.70)
            _f_p1_5 = add_face(photo_ids[4], p1, 0.60)  # 5th distinct photo -> truncated at 4

            f_p2_1 = add_face(photo_ids[5], p2, 0.95)
            f_p2_2 = add_face(photo_ids[6], p2, 0.85)

        overview = get_people_overview(db)
        by_id = {int(item["id"]): item for item in overview["items"]}
        assert by_id[p1]["sample_face_urls"] == [
            f"/api/media/face/{fid}" for fid in (f_p1_1a, f_p1_2, f_p1_3, f_p1_4)
        ]
        assert by_id[p2]["sample_face_urls"] == [
            f"/api/media/face/{f_p2_1}",
            f"/api/media/face/{f_p2_2}",
        ]
    finally:
        db.close()


def test_clip_text_encoder_eviction_and_job_start_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache: dict[str, object] = {}
    assert evict_idle_text_encoder(cache, ttl_sec=300.0) is False
    assert unload_text_encoder(cache) is False

    cache["clip_text_encoder"] = {
        "key": ("ViT-B-32", "openai", False),
        "model": object(),
        "tokenizer": object(),
        "device": None,
        "last_used_at": time.monotonic(),
    }
    assert evict_idle_text_encoder(cache, ttl_sec=300.0) is False
    assert "clip_text_encoder" in cache

    cache["clip_text_encoder"]["last_used_at"] = time.monotonic() - 301.0  # type: ignore[index]
    assert evict_idle_text_encoder(cache, ttl_sec=300.0) is True
    assert "clip_text_encoder" not in cache

    cache["clip_text_encoder"] = {
        "key": ("ViT-B-32", "openai", False),
        "model": object(),
        "tokenizer": object(),
        "device": None,
        "last_used_at": time.monotonic(),
    }
    assert unload_text_encoder(cache) is True
    assert "clip_text_encoder" not in cache

    # Integration check with create_app: job start and shutdown both unload clip_model_cache.
    monkeypatch.setattr("backend.stacks.rebuild", lambda *_args, **_kwargs: True)
    monkeypatch.setattr("backend.worker.run_face_pipeline", lambda *_args, **_kwargs: {})
    monkeypatch.setattr("backend.worker.run_location_pipeline", lambda *_args, **_kwargs: {})
    monkeypatch.setattr("backend.worker.run_scene_pipeline", lambda *_args, **_kwargs: {})

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=tmp_path / "catalog", config_path=tmp_path / "config.yaml")
    with TestClient(app):
        assert app.state.worker._on_job_start is not None
        app.state.clip_model_cache["clip_text_encoder"] = {
            "key": ("ViT-B-32", "openai", False),
            "model": object(),
            "tokenizer": object(),
            "device": None,
            "last_used_at": time.monotonic(),
        }
        app.state.worker._execute_job(ScanJob(job_id="job_unload", recluster_only=True))
        assert "clip_text_encoder" not in app.state.clip_model_cache

        app.state.clip_model_cache["clip_text_encoder"] = {
            "key": ("ViT-B-32", "openai", False),
            "model": object(),
            "tokenizer": object(),
            "device": None,
            "last_used_at": time.monotonic(),
        }
    assert "clip_text_encoder" not in app.state.clip_model_cache


def test_lumina_grouping_candidates_matches_reference() -> None:
    rng = np.random.default_rng(42)

    # Small random normalized vectors across k edge cases (0, small, n-1, > n-1).
    small_feats: dict[str, Features] = {}
    for i in range(15):
        v = rng.normal(size=16)
        v = v / np.linalg.norm(v)
        h = int(i * 0x1111111111111111) & ((1 << 64) - 1)
        small_feats[f"k_{i:02d}"] = Features(dino=v, siglip=v, phashes=(h, h, h, h))
    for k in (0, 3, 14, 50):
        got = list(candidates(small_feats, k=k, radius=4))
        assert all(a < b for a, b in got)
        assert set(got) == _reference_candidates(small_feats, k=k, radius=4)

    # Exact cosine ties must match stable reference ordering.
    tie_vecs = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0]),
    ]
    tie_feats = {
        f"t_{i:02d}": Features(dino=vec, siglip=vec, phashes=(i * 1000, i * 1000, i * 1000, i * 1000))
        for i, vec in enumerate(tie_vecs)
    }
    assert set(candidates(tie_feats, k=3, radius=0)) == _reference_candidates(tie_feats, k=3, radius=0)

    # Multi-block run (> 256) with intentionally close pHash pair outside top-k DINO neighbors.
    large_feats: dict[str, Features] = {}
    for i in range(280):
        v = rng.normal(size=12)
        v = v / np.linalg.norm(v)
        h = int(rng.integers(0, 1 << 63, dtype=np.uint64))
        large_feats[f"l_{i:03d}"] = Features(dino=v, siglip=v, phashes=(h, h, h, h))
    # Force l_005 and l_275 to have close pHashes (Hamming distance 1) regardless of DINO similarity.
    h_base = large_feats["l_005"].phashes[0]
    h_near = h_base ^ 1
    large_feats["l_275"] = Features(
        dino=large_feats["l_275"].dino,
        siglip=large_feats["l_275"].siglip,
        phashes=(h_near, h_near, h_near, h_near),
    )
    large_got = set(candidates(large_feats, k=5, radius=2))
    large_ref = _reference_candidates(large_feats, k=5, radius=2)
    assert ("l_005", "l_275") in large_got
    assert large_got == large_ref


def test_stacks_analyse_incremental_forwards_batched_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.stacks import _analyse_incremental
    from lumina_grouping import features as grouping_features
    from lumina_grouping.catalog import Photo

    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.jpg"
    _save_rgb(p1, (10, 20, 30))
    _save_rgb(p2, (200, 180, 160))
    photos = [
        Photo(id="k1", path=str(p1), sha256="a" * 64, captured=None),
        Photo(id="k2", path=str(p2), sha256="b" * 64, captured=None),
    ]

    class _EmptyCache:
        def get_grouping_features(self, _sha, _ver):
            return None

        def put_grouping_features(self, _sha, _ver, _feat):
            pass

        def get_grouping_geometry(self, _a, _b, _ver):
            return None

        def put_grouping_geometry(self, _a, _b, _ver, _geom):
            pass

    captured_calls: list[dict[str, object]] = []

    def spy_extract(items, _root, _weights, device, _progress, *, deterministic=True, batch_size=None):
        captured_calls.append({"device": device, "deterministic": deterministic, "batch_size": batch_size})
        v = np.array([1.0, 0.0], dtype=np.float64)
        return {p.sha256: Features(dino=v, siglip=v, phashes=(0, 0, 0, 0)) for p in items}

    monkeypatch.setattr(grouping_features, "extract", spy_extract)
    metrics = {"feature_cache_hits": 0, "feature_model_calls": 0, "geometry_cache_hits": 0, "geometry_verify_calls": 0}
    _analyse_incremental(
        photos,
        tmp_path,
        "cpu",
        DEFAULT_POLICY,
        [],
        lambda _m: None,
        _EmptyCache(),
        "v1",
        "g1",
        metrics,
    )
    _analyse_incremental(
        photos,
        tmp_path,
        "cuda",
        DEFAULT_POLICY,
        [],
        lambda _m: None,
        _EmptyCache(),
        "v1",
        "g1",
        metrics,
    )
    assert captured_calls == [
        {"device": "cpu", "deterministic": False, "batch_size": 8},
        {"device": "cuda", "deterministic": False, "batch_size": 16},
    ]

    # Legacy 5-arg monkeypatch remains supported.
    def legacy_extract(items, _root, _weights, _device, _progress):
        v = np.array([1.0, 0.0], dtype=np.float64)
        return {p.sha256: Features(dino=v, siglip=v, phashes=(0, 0, 0, 0)) for p in items}

    monkeypatch.setattr(grouping_features, "extract", legacy_extract)
    _analyse_incremental(
        photos,
        tmp_path,
        "cpu",
        DEFAULT_POLICY,
        [],
        lambda _m: None,
        _EmptyCache(),
        "v1",
        "g1",
        metrics,
    )
