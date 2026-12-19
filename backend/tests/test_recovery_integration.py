"""Complementary fast integration tests for interrupted-scan recovery and populated backup/restore."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import shutil
import sqlite3
import threading

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, vector_to_blob
from backend.ingest import ingest_folder
from backend.services import catalog_backup
from backend.services.job_recovery import JobRecoveryStore
from backend.worker import BackgroundWorker, ProgressBroadcaster
from scripts import verify_recovery


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jpeg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 72), color=color).save(path, format="JPEG", quality=90)


def test_mid_ingest_two_folder_recovery_and_populated_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder_a = tmp_path / "fixtures" / "folder_a"
    folder_b = tmp_path / "fixtures" / "folder_b"
    _write_jpeg(folder_a / "a1.jpg", (210, 80, 60))
    _write_jpeg(folder_a / "a2.jpg", (60, 180, 90))
    _write_jpeg(folder_b / "b1.jpg", (70, 90, 210))
    shutil.copyfile(folder_b / "b1.jpg", folder_b / "b1_copy.jpg")

    expected_hashes = {
        str(p.resolve()): _sha256(p)
        for p in sorted(list(folder_a.iterdir()) + list(folder_b.iterdir()))
    }

    data_dir = tmp_path / "catalog"
    restore_dir = tmp_path / "restored_catalog"
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    cfg_path = tmp_path / "config.yaml"
    restored_cfg_path = tmp_path / "restored_config.yaml"

    # Phase 1: Interrupt right after folder_a finishes ingesting and before folder_b starts
    db1 = Database(data_dir / "gallery.db")
    fa = db1.add_or_get_folder(str(folder_a))
    fb = db1.add_or_get_folder(str(folder_b))
    fa_id, fb_id = int(fa["id"]), int(fb["id"])

    ingest_calls_run1: list[int] = []
    worker1: BackgroundWorker | None = None
    stopped_after_fa = threading.Event()
    orig_ingest = ingest_folder

    def interrupt_on_folder_b(db, fld, ddir, icfg, progress_cb=None):
        fid = int(fld["id"])
        ingest_calls_run1.append(fid)
        if fid == fa_id:
            return orig_ingest(db, fld, ddir, icfg, progress_cb=progress_cb)
        assert worker1 is not None
        worker1._stop_event.set()
        stopped_after_fa.set()
        raise InterruptedError("Simulated shutdown mid-folder B")

    monkeypatch.setattr("backend.worker.ingest_folder", interrupt_on_folder_b)
    worker1 = BackgroundWorker(db1, data_dir, cfg, ProgressBroadcaster())
    job_id = worker1.enqueue_scan(folder_id=None, recluster_only=False)
    worker1.start()
    assert stopped_after_fa.wait(timeout=5.0)
    assert worker1.stop(timeout=5.0) is True

    snap_interrupted = JobRecoveryStore(db1).get_job(job_id)
    assert snap_interrupted is not None
    assert snap_interrupted.status == "queued"
    assert snap_interrupted.stage == "ingesting"
    assert snap_interrupted.completed_folder_ids == (fa_id,)
    pre_recovery_ids = {
        r["file_path"]: int(r["id"])
        for r in db1.get_conn().execute("SELECT id, file_path FROM photos").fetchall()
    }
    assert len(pre_recovery_ids) == 2
    db1.close()

    # Phase 2: Resume via real create_app + TestClient (fast stubbed ML populating clusters)
    ingest_calls_run2: list[int] = []

    def resume_ingest(db, fld, ddir, icfg, progress_cb=None):
        ingest_calls_run2.append(int(fld["id"]))
        return orig_ingest(db, fld, ddir, icfg, progress_cb=progress_cb)

    def populate_faces(db, ddir, mdir, fcfg, hcfg, progress_cb=None):
        photos = db.get_pending_face_photos()
        if photos:
            import numpy as np

            emb = np.ones(512, dtype=np.float32)
            emb /= np.linalg.norm(emb)
            target_pid = int(photos[0]["id"])
            db.save_photo_faces(
                target_pid,
                [
                    {
                        "bbox_x1": 0.2,
                        "bbox_y1": 0.2,
                        "bbox_x2": 0.6,
                        "bbox_y2": 0.6,
                        "det_score": 0.99,
                        "embedding": vector_to_blob(emb),
                    }
                ],
            )
            with db.write_tx() as conn:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, centroid_embedding, face_count, photo_count, created_at, updated_at) "
                    "VALUES ('Person 1', 0, ?, 1, 1, ?, ?)",
                    (vector_to_blob(emb), now, now),
                )
                person_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
                conn.execute("UPDATE faces SET person_cluster_id = ? WHERE photo_id = ?", (person_id, target_pid))
        if progress_cb:
            progress_cb(1, 1, "Faces done", 1)
        return {"faces_detected": 1}

    monkeypatch.setattr("backend.worker.ingest_folder", resume_ingest)
    monkeypatch.setattr("backend.stacks.rebuild", lambda db, ddir, gpu, cb: False)
    monkeypatch.setattr("backend.worker.run_face_pipeline", populate_faces)
    monkeypatch.setattr("backend.worker.run_location_pipeline", lambda db, lcfg: {"gps_photos": 0, "trips": 0})
    monkeypatch.setattr("backend.worker.run_scene_pipeline", lambda db, ddir, mdir, scfg, hcfg, progress_cb=None: {"encoded_photos": 0})

    app = create_app(cfg, data_dir, config_path=cfg_path)
    with TestClient(app) as client:
        app.state.worker._queue.join()
        assert ingest_calls_run2 == [fb_id]

        stats = client.get("/api/stats").json()
        assert stats["total_photos"] == 4
        assert stats["total_folders"] == 2
        assert stats["total_people"] == 1

        photos = client.get("/api/photos?grouped=false&limit=50").json()
        assert photos["total"] == 4
        for item in photos["items"]:
            pid = int(item["id"])
            detail = client.get(f"/api/photos/{pid}").json()
            if detail["file_path"] in pre_recovery_ids:
                assert pid == pre_recovery_ids[detail["file_path"]]
            thumb = client.get(f"/api/media/thumb/{pid}")
            assert thumb.status_code == 200
            with Image.open(io.BytesIO(thumb.content)) as im:
                im.load()
                assert im.format == "WEBP" and im.width > 0 and im.height > 0

        people = client.get("/api/people").json()
        person_id = int(people["items"][0]["id"])
        assert client.patch(f"/api/people/{person_id}", json={"name": "Recovered Name"}).status_code == 200

        bk = client.post("/api/backups")
        assert bk.status_code == 200
        manual_name = bk.json()["latest"]
        assert manual_name.startswith("manual-")

    # Phase 3: Restore into separate directory and verify IDs, rename, and thumbnail regeneration
    restored_db = catalog_backup.restore(data_dir / "backups" / manual_name, restore_dir)
    with closing(sqlite3.connect(str(restored_db))) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT COUNT(*), COUNT(DISTINCT file_path) FROM photos").fetchone() == (4, 4)

    monkeypatch.setattr("backend.worker.run_face_pipeline", lambda db, ddir, mdir, fcfg, hcfg, progress_cb=None: {"faces_detected": 0})
    restored_app = create_app(cfg, restore_dir, config_path=restored_cfg_path)
    with TestClient(restored_app) as rclient:
        restored_app.state.worker._queue.join()
        assert rclient.get("/health").json()["active_job"] is None
        rphotos = rclient.get("/api/photos?grouped=false&limit=50").json()
        assert rphotos["total"] == 4
        rpeople = rclient.get("/api/people").json()
        assert any(p["name"] == "Recovered Name" and p["is_user_named"] for p in rpeople["items"])
        for item in rphotos["items"]:
            pid = int(item["id"])
            assert rclient.get(f"/api/media/thumb/{pid}").status_code == 404
            full = rclient.get(f"/api/media/full/{pid}")
            assert full.status_code == 200

        assert rclient.post("/api/jobs/scan", json={"folder_id": None, "recluster_only": False}).status_code == 200
        restored_app.state.worker._queue.join()
        for item in rphotos["items"]:
            pid = int(item["id"])
            thumb = rclient.get(f"/api/media/thumb/{pid}")
            assert thumb.status_code == 200

    for path_str, expected_digest in expected_hashes.items():
        assert _sha256(Path(path_str)) == expected_digest


def test_verify_recovery_fixture_and_inspection_helpers(tmp_path: Path) -> None:
    hashes = verify_recovery._create_fixtures(tmp_path / "fixtures")
    assert len(hashes) == 8
    verify_recovery._verify_fixture_hashes(hashes)

    db = Database(tmp_path / "catalog" / "gallery.db")
    JobRecoveryStore(db).ensure_schema()
    db.add_or_get_folder(str(tmp_path / "fixtures" / "folder_a"))
    db.close()

    inspected = verify_recovery._inspect_sqlite(tmp_path / "catalog" / "gallery.db")
    assert inspected["integrity"] == ["ok"]
    assert inspected["fk_errors"] == []
    assert inspected["duplicate_file_paths"] == []
    assert len(inspected["folders"]) == 1
