from __future__ import annotations

import os
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database
from backend.ingest import compute_sha256, ingest_folder
from backend.services.cache_store import PersistentCacheStore


def _write_jpeg(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG", quality=90)


def test_ingest_stat_fast_path_skips_sha256_and_verify_hashes_forces_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos_dir = tmp_path / "photos"
    data_dir = tmp_path / "data"
    photos = [photos_dir / f"img_{i}.jpg" for i in range(3)]
    old_ts = time.time() - 30.0
    for idx, p in enumerate(photos):
        _write_jpeg(p, color=(30 + idx * 50, 80, 140))
        os.utime(p, (old_ts, old_ts))

    db = Database(data_dir / "gallery.db")
    try:
        cfg = AppConfig().ingestion
        folder = db.add_or_get_folder(str(photos_dir))
        first = ingest_folder(db, folder, data_dir, cfg)
        assert first.new_photos == 3
        assert first.skipped_photos == 0

        hash_calls: list[str] = []
        orig_hash = compute_sha256

        def counted_hash(file_path: Path, chunk_size: int = 1048576) -> str:
            hash_calls.append(file_path.name)
            return orig_hash(file_path, chunk_size=chunk_size)

        monkeypatch.setattr("backend.ingest.compute_sha256", counted_hash)

        # Warm rescan on non-racy unchanged files must skip SHA-256 reads completely.
        second = ingest_folder(db, folder, data_dir, cfg)
        assert second.new_photos == 0
        assert second.skipped_photos == 3
        assert hash_calls == []

        # Missing thumbnail forces hash + repair only for that photo.
        row0 = db.get_folder_photo_index(int(folder["id"]))[str(photos[0].resolve())]
        (data_dir / "thumbnails" / row0["thumbnail_path"]).unlink()
        repaired = ingest_folder(db, folder, data_dir, cfg)
        assert repaired.skipped_photos == 2
        assert repaired.new_photos == 1
        assert hash_calls == ["img_0.jpg"]

        # Explicit verify_hashes=True forces full SHA-256 verification.
        hash_calls.clear()
        verified = ingest_folder(db, folder, data_dir, cfg, verify_hashes=True)
        assert verified.skipped_photos == 3
        assert sorted(hash_calls) == ["img_0.jpg", "img_1.jpg", "img_2.jpg"]
    finally:
        db.close()


def test_ingest_racy_window_hashes_recent_overwrite(tmp_path: Path) -> None:
    photos_dir = tmp_path / "photos"
    data_dir = tmp_path / "data"
    img_path = photos_dir / "racy.jpg"
    _write_jpeg(img_path, color=(200, 20, 20), size=(32, 32))

    db = Database(data_dir / "gallery.db")
    try:
        cfg = AppConfig().ingestion
        folder = db.add_or_get_folder(str(photos_dir))
        ingest_folder(db, folder, data_dir, cfg)
        before_sha = db.get_folder_photo_index(int(folder["id"]))[str(img_path.resolve())]["sha256"]
        st_before = img_path.stat()

        # Overwrite immediately within the racy window and pin mtime_ns to simulate same-tick write.
        _write_jpeg(img_path, color=(20, 20, 200), size=(32, 32))
        os.utime(img_path, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))

        res = ingest_folder(db, folder, data_dir, cfg)
        after_sha = db.get_folder_photo_index(int(folder["id"]))[str(img_path.resolve())]["sha256"]
        assert res.new_photos == 1
        assert after_sha != before_sha
    finally:
        db.close()


def test_ingest_stop_event_cancels_cleanly_without_deleting_existing(tmp_path: Path) -> None:
    photos_dir = tmp_path / "photos"
    data_dir = tmp_path / "data"
    for idx in range(3):
        _write_jpeg(photos_dir / f"init_{idx}.jpg", color=(40 * idx, 100, 180))

    db = Database(data_dir / "gallery.db")
    try:
        cfg = AppConfig().ingestion
        folder = db.add_or_get_folder(str(photos_dir))
        assert ingest_folder(db, folder, data_dir, cfg).new_photos == 3

        for idx in range(10):
            _write_jpeg(photos_dir / f"more_{idx:02d}.jpg", color=(15 * idx, 160, 90))

        stop_event = threading.Event()
        seen_progress = 0

        def on_progress(_cur: int, _tot: int, _msg: str, _summary) -> None:
            nonlocal seen_progress
            seen_progress += 1
            if seen_progress >= 2:
                stop_event.set()

        with pytest.raises(InterruptedError):
            ingest_folder(db, folder, data_dir, cfg, progress_cb=on_progress, stop_event=stop_event)

        # Interruption must not mark folder as error or idle, and must keep previously indexed rows.
        folder_after = db.get_folder(int(folder["id"]))
        assert folder_after is not None
        assert folder_after["status"] == "scanning"
        assert len(db.get_folder_photo_index(int(folder["id"]))) >= 3

        # Resuming without stop_event completes cleanly.
        resumed = ingest_folder(db, folder, data_dir, cfg)
        assert resumed.total_files == 13
        assert len(db.get_folder_photo_index(int(folder["id"]))) == 13
        assert db.get_folder(int(folder["id"]))["status"] == "idle"
    finally:
        db.close()


def test_cache_store_lru_indexes_batch_commits_and_throttled_touch(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    store = PersistentCacheStore(cache_dir, max_cache_bytes=65536, touch_interval_sec=3600.0)
    try:
        conn = store._ensure_open()
        indexes = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert {
            "idx_grouping_features_lru",
            "idx_grouping_geometry_lru",
            "idx_media_face_lru",
            "idx_media_clip_lru",
        }.issubset(indexes)

        blob = np.ones(1024, dtype=np.float32).tobytes()  # 4 KiB
        with store.batch(flush_every=8):
            for idx in range(24):
                store.put_clip_embedding(f"sha_{idx:02d}", "ViT-B-32", "stub", "clip_v1", blob)

        stats = store.get_stats()
        assert stats["tracked_payload_bytes"] <= 65536
        assert stats["entries"]["media_clip_cache"] < 24

        # Fresh read must not leave an uncommitted SQLite transaction open.
        assert store.get_clip_embedding("sha_23", "ViT-B-32", "stub", "clip_v1") == blob
        assert conn.in_transaction is False
    finally:
        store.close()

    # With touch_interval_sec=0.0, touching the oldest entry protects it from LRU eviction.
    lru_store = PersistentCacheStore(tmp_path / "cache_lru", max_cache_bytes=65536, touch_interval_sec=0.0)
    try:
        blob = np.ones(1024, dtype=np.float32).tobytes()  # 4 KiB (16 fit in 64 KiB)
        for idx in range(16):
            lru_store.put_clip_embedding(f"k_{idx:02d}", "ViT-B-32", "stub", "clip_v1", blob)
            time.sleep(0.002)

        # Touch k_00 so k_01 becomes the oldest entry.
        assert lru_store.get_clip_embedding("k_00", "ViT-B-32", "stub", "clip_v1") == blob
        assert lru_store._ensure_open().in_transaction is False

        # Trigger eviction with a 17th entry.
        lru_store.put_clip_embedding("k_16", "ViT-B-32", "stub", "clip_v1", blob)
        assert lru_store.get_clip_embedding("k_00", "ViT-B-32", "stub", "clip_v1") == blob
        assert lru_store.get_clip_embedding("k_01", "ViT-B-32", "stub", "clip_v1") is None
    finally:
        lru_store.close()


def test_shared_cache_store_lifecycle_on_app_state(tmp_path: Path) -> None:
    data_dir = tmp_path / "catalog"
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=data_dir, config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        assert app.state.cache_store is app.state.worker.cache_store
        stats_resp = client.get("/api/cache/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["tracked_payload_bytes"] == 0

        rebuild_resp = client.post("/api/cache/rebuild")
        assert rebuild_resp.status_code == 200
        assert rebuild_resp.json()["cleared"] is True

    assert app.state.cache_store._conn is None


def test_full_check_finds_same_size_same_time_edit_and_retries_corrupt_file(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    path = photos / "test.bmp"
    Image.new("RGB", (16, 16), "red").save(path)
    stamp = time.time() - 60
    os.utime(path, (stamp, stamp))
    original = path.stat()
    (photos / "bad.jpg").write_bytes(b"unreadable")
    db = Database(tmp_path / "gallery.db")
    try:
        folder = db.add_or_get_folder(str(photos))
        args = (db, folder, tmp_path, AppConfig().ingestion)
        assert ingest_folder(*args).errors == 1
        Image.new("RGB", (16, 16), "blue").save(path)
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        assert path.stat().st_size == original.st_size
        assert ingest_folder(*args).skipped_photos == 2
        verified = ingest_folder(*args, verify_hashes=True)
        assert (verified.changed_hashes, verified.new_photos, verified.errors) == (1, 1, 1)
        row = db.get_folder_photo_index(folder["id"])[str(path.resolve())]
        assert row["sha256"] == compute_sha256(path)
    finally:
        db.close()


def test_index_benchmark_exercises_all_three_modes() -> None:
    from scripts.benchmark_ingest import benchmark

    results = benchmark(3)
    assert [row["mode"] for row in results] == ["initial", "quick", "verify"]
    assert all(row["files"] == 3 and row["peak_rss_mib"] > 0 for row in results)
