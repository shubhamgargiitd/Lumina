from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.config import CategoryPromptConfig, HardwareConfig, ScenesConfig
from backend.db import Database, vector_to_blob
from backend.pipelines import scenes
from backend.pipelines.scenes import _reduce_for_hdbscan, run_scene_pipeline
from backend.tests.test_db_batch import _make_photo_record


def _unit_vec(rng: np.random.Generator, center: np.ndarray, noise: float = 0.02) -> np.ndarray:
    v = center + rng.normal(0.0, noise, size=center.shape).astype(np.float32)
    return v / np.linalg.norm(v)


def _seed_embedded_photo(
    db: Database, folder_id: int, tmp_path: Path, name: str, sha: str, vec: np.ndarray
) -> int:
    rec = _make_photo_record(folder_id, str(tmp_path / name), name, sha)
    pid = db.upsert_photo(rec)
    db.save_clip_embeddings([(pid, vector_to_blob(vec))])
    return pid


def _install_stub_clip(monkeypatch: pytest.MonkeyPatch, dim: int = 16) -> dict[str, int]:
    counts = {"load_calls": 0, "prompt_calls": 0}

    def fake_load(_cfg, _models_dir, _device):
        counts["load_calls"] += 1
        return object(), lambda _im: None, None

    def fake_prompts(_model, _tokenizer, cfg, _device):
        counts["prompt_calls"] += 1
        cats = [c.name for c in (cfg.categories or []) if c.prompts]
        mat = np.zeros((len(cats), dim), dtype=np.float32)
        for idx in range(len(cats)):
            mat[idx, idx % dim] = 1.0
        return cats, mat

    monkeypatch.setattr(scenes, "_load_clip_model", fake_load)
    monkeypatch.setattr(scenes, "_encode_category_prompts", fake_prompts)
    return counts


def test_scene_snapshot_skips_unchanged_and_invalidates_on_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(7)
    dim = 16
    c0 = np.zeros(dim, dtype=np.float32)
    c0[0] = 1.0
    c1 = np.zeros(dim, dtype=np.float32)
    c1[1] = 1.0

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    db = Database(data_dir / "gallery.db")
    hw = HardwareConfig(prefer_gpu=False, unload_models_between_stages=True)
    cats = [
        CategoryPromptConfig(name="Alpha", prompts=["alpha"]),
        CategoryPromptConfig(name="Beta", prompts=["beta"]),
    ]
    cfg = ScenesConfig(
        categories=cats,
        zero_shot_threshold=0.5,
        hdbscan_min_cluster_size=3,
        hdbscan_min_samples=2,
    )
    stub = _install_stub_clip(monkeypatch, dim=dim)

    try:
        # Empty library first run saves snapshot; second run skips replace_scene_assignments.
        res_empty_1 = run_scene_pipeline(db, data_dir, models_dir, ScenesConfig(categories=[]), hw)
        assert res_empty_1["themes_recomputed"] == 1
        replace_calls = 0
        orig_replace = db.replace_scene_assignments

        def spy_replace(*args, **kwargs):
            nonlocal replace_calls
            replace_calls += 1
            return orig_replace(*args, **kwargs)

        monkeypatch.setattr(db, "replace_scene_assignments", spy_replace)
        res_empty_2 = run_scene_pipeline(db, data_dir, models_dir, ScenesConfig(categories=[]), hw)
        assert res_empty_2["themes_recomputed"] == 0
        assert replace_calls == 0

        # Seed two clusters of 4 photos each.
        fid = db.add_or_get_folder(str(tmp_path))["id"]
        pids: list[int] = []
        for i in range(4):
            pids.append(_seed_embedded_photo(db, fid, tmp_path, f"a_{i}.jpg", f"sa{i}", _unit_vec(rng, c0)))
        for i in range(4):
            pids.append(_seed_embedded_photo(db, fid, tmp_path, f"b_{i}.jpg", f"sb{i}", _unit_vec(rng, c1)))

        res1 = run_scene_pipeline(db, data_dir, models_dir, cfg, hw)
        assert res1["themes_recomputed"] == 1
        assert res1["themes"] == 2
        assert res1["categorized"] == 8
        assert res1["pca_applied"] == 0
        assert replace_calls == 1
        loads_after_first = stub["load_calls"]

        # Warm unchanged run must not open cache, load CLIP, call HDBSCAN, or write DB.
        def fail_cache(*_args, **_kwargs):
            raise AssertionError("Cache store must not be opened on scene snapshot hit")

        def fail_hdbscan(*_args, **_kwargs):
            raise AssertionError("HDBSCAN must not run on scene snapshot hit")

        monkeypatch.setattr(scenes, "PersistentCacheStore", fail_cache)
        monkeypatch.setattr("sklearn.cluster.HDBSCAN", fail_hdbscan)

        res2 = run_scene_pipeline(db, data_dir, models_dir, cfg, hw)
        assert res2["themes_recomputed"] == 0
        assert res2["themes"] == 2
        assert res2["categorized"] == 8
        assert res2["clip_model_calls"] == 0
        assert res2["clip_cache_hits"] == 0
        assert replace_calls == 1
        assert stub["load_calls"] == loads_after_first

        # Restore real PersistentCacheStore and HDBSCAN for invalidation checks.
        monkeypatch.undo()
        stub = _install_stub_clip(monkeypatch, dim=dim)
        monkeypatch.setattr(db, "replace_scene_assignments", spy_replace)

        # Adding an unreadable pending photo yields no new embedding -> skips HDBSCAN.
        bad_pid = db.upsert_photo(
            _make_photo_record(fid, str(tmp_path / "missing_corrupt.jpg"), "missing_corrupt.jpg", "sbad")
        )
        res_bad_pending = run_scene_pipeline(db, data_dir, models_dir, cfg, hw)
        assert res_bad_pending["encoded_photos"] == 1
        assert res_bad_pending["themes_recomputed"] == 0
        assert replace_calls == 1
        with db.write_tx() as conn:
            conn.execute("DELETE FROM photos WHERE id = ?", (bad_pid,))

        # Changing scene settings invalidates snapshot and recomputes.
        cfg_thresh = cfg.model_copy(update={"zero_shot_threshold": 0.9999})
        res_cfg = run_scene_pipeline(db, data_dir, models_dir, cfg_thresh, hw)
        assert res_cfg["themes_recomputed"] == 1
        assert res_cfg["categorized"] == 0
        assert replace_calls == 2

        # Raw SQL edit to clip_embedding invalidates snapshot and recomputes.
        with db.write_tx() as conn:
            conn.execute(
                "UPDATE photos SET clip_embedding = ? WHERE id = ?",
                (vector_to_blob(c1), pids[0]),
            )
        res_raw = run_scene_pipeline(db, data_dir, models_dir, cfg_thresh, hw)
        assert res_raw["themes_recomputed"] == 1
        assert replace_calls == 3

        # Manual wipe of scene_clusters self-invalidates snapshot and restores themes.
        with db.write_tx() as conn:
            conn.execute("DELETE FROM scene_clusters")
        assert db.get_scene_snapshot() is None
        res_heal = run_scene_pipeline(db, data_dir, models_dir, cfg_thresh, hw)
        assert res_heal["themes_recomputed"] == 1
        assert res_heal["themes"] == 2
        assert replace_calls == 4

        # Deleting a photo invalidates snapshot and recomputes.
        with db.write_tx() as conn:
            conn.execute("DELETE FROM photos WHERE id = ?", (pids[-1],))
        res_del = run_scene_pipeline(db, data_dir, models_dir, cfg_thresh, hw)
        assert res_del["themes_recomputed"] == 1
        assert replace_calls == 5
    finally:
        db.close()


def test_reduce_for_hdbscan_pca_boundaries_and_pipeline_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(123)

    # At or below threshold: returns original array untouched.
    mat_small = rng.normal(size=(10, 64)).astype(np.float32)
    out_small, applied_small = _reduce_for_hdbscan(mat_small, pca_threshold=10, pca_components=16)
    assert applied_small is False
    assert out_small is mat_small

    # Feature dim <= target components: returns original array untouched.
    mat_narrow = rng.normal(size=(20, 16)).astype(np.float32)
    out_narrow, applied_narrow = _reduce_for_hdbscan(mat_narrow, pca_threshold=10, pca_components=16)
    assert applied_narrow is False
    assert out_narrow is mat_narrow

    # Above threshold with high dim: projects deterministically to contiguous float32.
    mat_big = rng.normal(size=(120, 512)).astype(np.float32)
    out_1, applied_1 = _reduce_for_hdbscan(mat_big, pca_threshold=50, pca_components=48)
    out_2, applied_2 = _reduce_for_hdbscan(mat_big, pca_threshold=50, pca_components=48)
    assert applied_1 is True and applied_2 is True
    assert out_1.shape == (120, 48)
    assert out_1.dtype == np.float32
    assert out_1.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(out_1, out_2, rtol=0, atol=0)

    # Degenerate constant matrix skips PCA without crashing or warnings.
    mat_const = np.ones((60, 64), dtype=np.float32)
    out_const, applied_const = _reduce_for_hdbscan(mat_const, pca_threshold=10, pca_components=16)
    assert applied_const is False
    assert out_const is mat_const
    assert np.all(np.isfinite(out_const))

    # End-to-end run_scene_pipeline uses PCA above threshold and keeps labels/centroids in 512-d.
    dim = 64
    c0 = np.zeros(dim, dtype=np.float32)
    c0[0] = 1.0
    c1 = np.zeros(dim, dtype=np.float32)
    c1[1] = 1.0

    monkeypatch.setattr(scenes, "HDBSCAN_PCA_THRESHOLD", 10)
    monkeypatch.setattr(scenes, "HDBSCAN_PCA_COMPONENTS", 8)
    _install_stub_clip(monkeypatch, dim=dim)

    seen_shapes: list[tuple[int, ...]] = []
    from sklearn.cluster import HDBSCAN as RealHDBSCAN

    class SpyHDBSCAN(RealHDBSCAN):
        def fit_predict(self, X, y=None):
            seen_shapes.append(tuple(X.shape))
            return super().fit_predict(X, y=y)

    monkeypatch.setattr("sklearn.cluster.HDBSCAN", SpyHDBSCAN)

    data_dir = tmp_path / "data"
    db = Database(data_dir / "gallery.db")
    try:
        fid = db.add_or_get_folder(str(tmp_path))["id"]
        for i in range(8):
            _seed_embedded_photo(db, fid, tmp_path, f"p0_{i}.jpg", f"p0{i}", _unit_vec(rng, c0))
        for i in range(8):
            _seed_embedded_photo(db, fid, tmp_path, f"p1_{i}.jpg", f"p1{i}", _unit_vec(rng, c1))

        cfg = ScenesConfig(
            categories=[
                CategoryPromptConfig(name="Beach", prompts=["beach"]),
                CategoryPromptConfig(name="City", prompts=["city"]),
            ],
            zero_shot_threshold=0.5,
            hdbscan_min_cluster_size=4,
            hdbscan_min_samples=2,
        )
        res = run_scene_pipeline(
            db, data_dir, tmp_path / "models", cfg, HardwareConfig(prefer_gpu=False)
        )
        assert res["pca_applied"] == 1
        assert res["themes_recomputed"] == 1
        assert res["themes"] == 2
        assert seen_shapes == [(16, 8)]

        _, themes = db.list_categories()
        labels = {t["label"].split(" · ")[0] for t in themes}
        assert labels == {"Beach", "City"}
    finally:
        db.close()
