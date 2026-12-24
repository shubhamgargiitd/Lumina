from __future__ import annotations

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image
import pytest

from backend.config import AppConfig
from backend.db import Database, utc_now_iso
from backend.ingest import ingest_folder
from backend.services.job_recovery import JobRecoveryStore
from backend.worker import BackgroundWorker, ProgressBroadcaster


def _write_test_jpeg(path: Path, color: tuple[int, int, int] = (80, 120, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color=color).save(path, format="JPEG", quality=90)


def _stub_ml_pipelines(
    monkeypatch: pytest.MonkeyPatch,
    *,
    calls: list[str] | None = None,
    on_grouping=None,
    on_faces=None,
    on_locations=None,
    on_scenes=None,
) -> list[str]:
    recorded = calls if calls is not None else []

    def fake_rebuild(db, data_dir, prefer_gpu, progress_cb):
        recorded.append("grouping")
        if on_grouping is not None:
            return on_grouping(db, data_dir, prefer_gpu, progress_cb)
        progress_cb("Grouping 1/1")
        return True

    def fake_faces(db, data_dir, models_dir, faces_cfg, hw_cfg, progress_cb=None):
        recorded.append("faces")
        if on_faces is not None:
            return on_faces(db, data_dir, models_dir, faces_cfg, hw_cfg, progress_cb)
        if progress_cb:
            progress_cb(1, 1, "Faces 1/1", 0)
        return {"faces_detected": 0}

    def fake_locations(db, loc_cfg):
        recorded.append("locations")
        if on_locations is not None:
            return on_locations(db, loc_cfg)
        return {"gps_photos": 0, "trips": 0}

    def fake_scenes(db, data_dir, models_dir, scenes_cfg, hw_cfg, progress_cb=None):
        recorded.append("scenes")
        if on_scenes is not None:
            return on_scenes(db, data_dir, models_dir, scenes_cfg, hw_cfg, progress_cb)
        if progress_cb:
            progress_cb(1, 1, "Scenes 1/1")
        return {"encoded_photos": 0}

    monkeypatch.setattr("backend.stacks.rebuild", fake_rebuild)
    monkeypatch.setattr("backend.worker.run_face_pipeline", fake_faces)
    monkeypatch.setattr("backend.worker.run_location_pipeline", fake_locations)
    monkeypatch.setattr("backend.worker.run_scene_pipeline", fake_scenes)
    return recorded


def test_persisted_job_intent_recovers_after_restart_and_never_reruns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos_dir = tmp_path / "photos"
    _write_test_jpeg(photos_dir / "a.jpg")
    data_dir = tmp_path / "catalog"
    db_path = data_dir / "gallery.db"

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    db1 = Database(db_path)
    folder = db1.add_or_get_folder(str(photos_dir))
    folder_id = int(folder["id"])

    worker1 = BackgroundWorker(db1, data_dir, cfg, ProgressBroadcaster())
    job1_id = worker1.enqueue_scan(folder_id=folder_id, recluster_only=False)
    job2_id = worker1.enqueue_scan(folder_id=None, recluster_only=True)
    assert job1_id != job2_id

    store1 = JobRecoveryStore(db1)
    persisted = store1.list_jobs()
    assert [(j.job_id, j.folder_id, j.recluster_only, j.status) for j in persisted] == [
        (job1_id, folder_id, False, "queued"),
        (job2_id, None, True, "queued"),
    ]
    db1.close()

    # Restart on the same catalog without calling enqueue_scan again
    db2 = Database(db_path)
    executed: list[tuple[str, int | None, bool]] = []
    _stub_ml_pipelines(monkeypatch)
    worker2 = BackgroundWorker(db2, data_dir, cfg, ProgressBroadcaster())
    orig_execute = worker2._execute_job

    def wrapped_execute(job):
        executed.append((job.job_id, job.folder_id, job.recluster_only))
        return orig_execute(job)

    worker2._execute_job = wrapped_execute
    worker2.start()
    worker2._queue.join()
    assert worker2.stop() is True

    assert executed == [
        (job1_id, folder_id, False),
        (job2_id, None, True),
    ]
    store2 = JobRecoveryStore(db2)
    assert all(j.status == "completed" for j in store2.list_jobs())
    db2.close()

    # Third restart must not rerun completed jobs
    db3 = Database(db_path)
    executed_third: list[str] = []
    worker3 = BackgroundWorker(db3, data_dir, cfg, ProgressBroadcaster())
    worker3._execute_job = lambda job: executed_third.append(job.job_id)
    worker3.start()
    worker3._queue.join()
    assert worker3.stop() is True
    assert executed_third == []
    db3.close()


def test_shutdown_interruption_resumes_from_stage_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos_dir = tmp_path / "photos"
    _write_test_jpeg(photos_dir / "one.jpg")
    data_dir = tmp_path / "catalog"
    db_path = data_dir / "gallery.db"

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    db1 = Database(db_path)
    folder = db1.add_or_get_folder(str(photos_dir))
    folder_id = int(folder["id"])

    ingest_calls: list[int] = []
    orig_ingest = ingest_folder

    def counted_ingest(db, fld, ddir, icfg, progress_cb=None):
        ingest_calls.append(int(fld["id"]))
        return orig_ingest(db, fld, ddir, icfg, progress_cb=progress_cb)

    monkeypatch.setattr("backend.worker.ingest_folder", counted_ingest)

    worker1: BackgroundWorker | None = None
    interrupted = threading.Event()
    calls_run1: list[str] = []

    def stop_during_faces(db, ddir, mdir, fcfg, hcfg, progress_cb=None):
        assert worker1 is not None
        # Request shutdown while inside faces stage, then trigger progress callback check
        worker1._stop_event.set()
        interrupted.set()
        if progress_cb:
            progress_cb(1, 2, "Detecting faces (1/2)", 0)
        return {"faces_detected": 0}

    _stub_ml_pipelines(monkeypatch, calls=calls_run1, on_faces=stop_during_faces)
    worker1 = BackgroundWorker(db1, data_dir, cfg, ProgressBroadcaster())
    job_id = worker1.enqueue_scan(folder_id=folder_id)
    worker1.start()
    assert interrupted.wait(timeout=5.0)
    assert worker1.stop(timeout=5.0) is True

    # Verify job is preserved as queued at checkpoint stage='faces'
    snap = JobRecoveryStore(db1).get_job(job_id)
    assert snap is not None
    assert snap.status == "queued"
    assert snap.stage == "faces"
    assert snap.completed_folder_ids == (folder_id,)
    assert calls_run1 == ["grouping", "faces"]
    assert ingest_calls == [folder_id]
    db1.close()

    # Restart: must skip already-finished ingest + grouping and resume from faces -> locations -> scenes
    db2 = Database(db_path)
    ingest_calls.clear()
    calls_run2: list[str] = []
    _stub_ml_pipelines(monkeypatch, calls=calls_run2)

    worker2 = BackgroundWorker(db2, data_dir, cfg, ProgressBroadcaster())
    worker2.start()
    worker2._queue.join()
    assert worker2.stop() is True

    assert ingest_calls == []
    assert calls_run2 == ["faces", "locations", "scenes"]
    snap2 = JobRecoveryStore(db2).get_job(job_id)
    assert snap2 is not None
    assert snap2.status == "completed"
    assert snap2.stage == "complete"
    assert snap2.attempt_count == 2
    db2.close()


def test_crash_mid_ingest_reuses_completed_folders_and_incremental_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    _write_test_jpeg(folder_a / "a1.jpg", (200, 50, 50))
    _write_test_jpeg(folder_b / "b1.jpg", (50, 200, 50))
    _write_test_jpeg(folder_b / "b2.jpg", (50, 50, 200))

    data_dir = tmp_path / "catalog"
    db_path = data_dir / "gallery.db"
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    db1 = Database(db_path)
    fa = db1.add_or_get_folder(str(folder_a))
    fb = db1.add_or_get_folder(str(folder_b))
    fa_id = int(fa["id"])
    fb_id = int(fb["id"])

    # Simulate partial ingest saved before hard crash: folder_a done, b1 already in DB
    ingest_folder(db1, fa, data_dir, cfg.ingestion)
    b1_only = tmp_path / "b1_tmp"
    _write_test_jpeg(b1_only / "b1.jpg", (50, 200, 50))
    # Insert b1 directly into folder_b index via single-file ingest
    (folder_b / "b2.jpg").unlink()
    ingest_folder(db1, fb, data_dir, cfg.ingestion)
    _write_test_jpeg(folder_b / "b2.jpg", (50, 50, 200))

    # Persist an interrupted 'running' job row (simulating hard crash)
    store1 = JobRecoveryStore(db1)
    store1.ensure_schema()
    store1.create_job("job_crashed", folder_id=None, recluster_only=False)
    store1.mark_running("job_crashed")
    store1.update_stage("job_crashed", "ingesting")
    store1.mark_folder_completed("job_crashed", fa_id)
    db1.close()

    # Restart on same catalog
    db2 = Database(db_path)
    ingested_folders: list[tuple[int, int, int]] = []
    orig_ingest = ingest_folder

    def spy_ingest(db, fld, ddir, icfg, progress_cb=None):
        summary = orig_ingest(db, fld, ddir, icfg, progress_cb=progress_cb)
        ingested_folders.append((int(fld["id"]), summary.new_photos, summary.skipped_photos))
        return summary

    monkeypatch.setattr("backend.worker.ingest_folder", spy_ingest)
    calls: list[str] = []
    _stub_ml_pipelines(monkeypatch, calls=calls)

    worker2 = BackgroundWorker(db2, data_dir, cfg, ProgressBroadcaster())
    worker2.start()
    worker2._queue.join()
    assert worker2.stop() is True

    # Folder A was skipped; Folder B skipped b1 and only indexed b2
    assert ingested_folders == [(fb_id, 1, 1)]
    assert calls == ["grouping", "faces", "locations", "scenes"]
    assert db2.get_stats()["total_photos"] == 3
    recovered = JobRecoveryStore(db2).get_job("job_crashed")
    assert recovered is not None and recovered.status == "completed"
    db2.close()


def test_failed_and_completed_jobs_do_not_rerun_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photos_dir = tmp_path / "photos"
    _write_test_jpeg(photos_dir / "img.jpg")
    data_dir = tmp_path / "catalog"
    db_path = data_dir / "gallery.db"

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    db1 = Database(db_path)
    folder = db1.add_or_get_folder(str(photos_dir))
    folder_id = int(folder["id"])

    def exploding_faces(*_args, **_kwargs):
        raise RuntimeError("Face failure near C:/Users/Alice/Private/img.jpg")

    _stub_ml_pipelines(monkeypatch, on_faces=exploding_faces)
    worker1 = BackgroundWorker(db1, data_dir, cfg, ProgressBroadcaster())
    failed_id = worker1.enqueue_scan(folder_id=folder_id)
    worker1.start()
    worker1._queue.join()
    assert worker1.stop() is True

    failed_row = JobRecoveryStore(db1).get_job(failed_id)
    assert failed_row is not None
    assert failed_row.status == "failed"
    assert failed_row.error_code == "RuntimeError"
    db1.close()

    # Restart on same catalog: failed job must NOT rerun
    db2 = Database(db_path)
    ran: list[str] = []
    worker2 = BackgroundWorker(db2, data_dir, cfg, ProgressBroadcaster())
    worker2._execute_job = lambda job: ran.append(job.job_id)
    worker2.start()
    worker2._queue.join()
    assert worker2.stop() is True
    assert ran == []
    db2.close()


def test_removed_folder_cancels_pending_job_on_restart_and_in_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder_1 = tmp_path / "f1"
    folder_2 = tmp_path / "f2"
    _write_test_jpeg(folder_1 / "a.jpg")
    _write_test_jpeg(folder_2 / "b.jpg")
    data_dir = tmp_path / "catalog"
    db_path = data_dir / "gallery.db"

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    # Case A: folder deleted before restart recovery
    db1 = Database(db_path)
    f1_id = int(db1.add_or_get_folder(str(folder_1))["id"])
    f2_id = int(db1.add_or_get_folder(str(folder_2))["id"])

    worker1 = BackgroundWorker(db1, data_dir, cfg, ProgressBroadcaster())
    removed_job_id = worker1.enqueue_scan(folder_id=f1_id)
    db1.delete_folder(f1_id)
    db1.close()

    db2 = Database(db_path)
    ingested: list[int] = []
    monkeypatch.setattr(
        "backend.worker.ingest_folder",
        lambda db, fld, *_a, **_kw: ingested.append(int(fld["id"])) or ingest_folder(db, fld, *_a, **_kw),
    )
    _stub_ml_pipelines(monkeypatch)

    worker2 = BackgroundWorker(db2, data_dir, cfg, ProgressBroadcaster())
    worker2.start()
    worker2._queue.join()

    row = JobRecoveryStore(db2).get_job(removed_job_id)
    assert row is not None
    assert row.status == "cancelled"
    assert row.error_code == "folder_removed"
    assert ingested == []

    # Case B: folder_2 queued behind a blocking job and deleted before execution
    gate = threading.Event()
    started_blocker = threading.Event()
    orig_exec = worker2._execute_job

    def gated_exec(job):
        if job.recluster_only:
            started_blocker.set()
            gate.wait(timeout=5.0)
        return orig_exec(job)

    worker2._execute_job = gated_exec
    worker2.enqueue_scan(recluster_only=True)
    assert started_blocker.wait(timeout=5.0)
    queued_f2_job = worker2.enqueue_scan(folder_id=f2_id)
    db2.delete_folder(f2_id)
    gate.set()
    worker2._queue.join()
    assert worker2.stop() is True

    row_f2 = JobRecoveryStore(db2).get_job(queued_f2_job)
    assert row_f2 is not None
    assert row_f2.status == "cancelled"
    assert row_f2.error_code == "folder_removed"
    db2.close()


def test_disconnected_drive_preserved_on_recovered_job_and_completes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive_a = tmp_path / "drive_a"
    drive_b = tmp_path / "drive_b"
    _write_test_jpeg(drive_a / "a1.jpg", (200, 100, 50))
    _write_test_jpeg(drive_b / "b1.jpg", (50, 100, 200))

    data_dir = tmp_path / "catalog"
    db_path = data_dir / "gallery.db"
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    db1 = Database(db_path)
    fa = db1.add_or_get_folder(str(drive_a))
    fb = db1.add_or_get_folder(str(drive_b))
    ingest_folder(db1, fa, data_dir, cfg.ingestion)
    ingest_folder(db1, fb, data_dir, cfg.ingestion)

    # Queue scan, unplug drive_a, and simulate restart before it runs
    worker1 = BackgroundWorker(db1, data_dir, cfg, ProgressBroadcaster())
    job_id = worker1.enqueue_scan(folder_id=None, recluster_only=False)
    db1.close()

    unplugged = tmp_path / "drive_a_offline"
    drive_a.rename(unplugged)

    db2 = Database(db_path)
    _stub_ml_pipelines(monkeypatch)
    worker2 = BackgroundWorker(db2, data_dir, cfg, ProgressBroadcaster())
    worker2.start()
    worker2._queue.join()
    assert worker2.stop() is True

    assert db2.get_folder(int(fa["id"]))["status"] == "offline"
    assert len(db2.get_folder_photo_index(int(fa["id"]))) == 1
    assert db2.get_folder(int(fb["id"]))["status"] == "idle"

    persisted = JobRecoveryStore(db2).get_job(job_id)
    assert persisted is not None
    assert persisted.status == "completed"
    db2.close()

    # Next restart does not endlessly rerun the completed offline-aware scan
    db3 = Database(db_path)
    ran: list[str] = []
    worker3 = BackgroundWorker(db3, data_dir, cfg, ProgressBroadcaster())
    worker3._execute_job = lambda j: ran.append(j.job_id)
    worker3.start()
    worker3._queue.join()
    assert worker3.stop() is True
    assert ran == []
    db3.close()


def test_duplicate_jobs_deduplicated_on_enqueue_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1_dir = tmp_path / "f1"
    f2_dir = tmp_path / "f2"
    _write_test_jpeg(f1_dir / "a.jpg")
    _write_test_jpeg(f2_dir / "b.jpg")
    data_dir = tmp_path / "catalog"
    db_path = data_dir / "gallery.db"

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    db = Database(db_path)
    f1_id = int(db.add_or_get_folder(str(f1_dir))["id"])
    f2_id = int(db.add_or_get_folder(str(f2_dir))["id"])

    worker = BackgroundWorker(db, data_dir, cfg, ProgressBroadcaster())
    j_full_1 = worker.enqueue_scan()
    j_full_2 = worker.enqueue_scan()
    j_f1_a = worker.enqueue_scan(folder_id=f1_id)
    j_f1_b = worker.enqueue_scan(folder_id=f1_id)
    j_f2 = worker.enqueue_scan(folder_id=f2_id)
    j_recluster_1 = worker.enqueue_scan(recluster_only=True)
    j_recluster_2 = worker.enqueue_scan(recluster_only=True)

    assert j_full_1 == j_full_2
    assert j_f1_a == j_f1_b
    assert j_recluster_1 == j_recluster_2
    assert len({j_full_1, j_f1_a, j_f2, j_recluster_1}) == 4

    # Calling start() twice must not duplicate queued jobs in memory
    ran: list[str] = []
    gate = threading.Event()
    worker._execute_job = lambda j: (gate.wait(timeout=5.0), ran.append(j.job_id))
    worker.start()
    worker.start()
    gate.set()
    worker._queue.join()
    assert worker.stop() is True
    assert ran == [j_full_1, j_f1_a, j_f2, j_recluster_1]

    # Pre-seeded duplicate persisted rows are coalesced during recovery
    store = JobRecoveryStore(db)
    store.create_job("dup_1", folder_id=f1_id, recluster_only=False)
    store.create_job("dup_2", folder_id=f1_id, recluster_only=False)
    recovered = store.recover_pending_jobs(is_folder_present=lambda _: True)
    assert [r.job_id for r in recovered] == ["dup_1"]
    dup_2_row = store.get_job("dup_2")
    assert dup_2_row is not None
    assert dup_2_row.status == "cancelled"
    assert dup_2_row.error_code == "deduplicated"
    db.close()


def test_checkpoint_does_not_discard_followup_scan(tmp_path):
    db = Database(tmp_path / "gallery.db")
    store = JobRecoveryStore(db)
    store.create_job("first")
    store.mark_running("first")
    store.update_stage("first", "faces")
    store.create_job("new-files")
    store.mark_interrupted("first")
    assert store.find_queued_job().job_id == "new-files"
    assert [job.job_id for job in store.recover_pending_jobs()] == ["first", "new-files"]
    db.close()


def test_no_paths_or_personal_data_in_worker_and_recovery_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret_folder = tmp_path / "Alice_Family_Vault" / "Summer_2025"
    _write_test_jpeg(secret_folder / "alice_portrait.jpg")
    removed_folder = tmp_path / "Bob_Private_Deleted"
    _write_test_jpeg(removed_folder / "bob.jpg")

    data_dir = tmp_path / "catalog"
    db = Database(data_dir / "gallery.db")
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    offline_id = int(db.add_or_get_folder(str(secret_folder))["id"])
    removed_id = int(db.add_or_get_folder(str(removed_folder))["id"])
    # Unplug secret_folder so FolderOfflineError carries its full path in exc message
    secret_folder.rename(tmp_path / "moved_away")

    caplog.set_level(logging.DEBUG, logger="backend.worker")
    caplog.set_level(logging.DEBUG, logger="backend.services.job_recovery")

    def fail_scenes(*_args, **_kwargs):
        raise ValueError(f"Failed near {secret_folder / 'alice_portrait.jpg'}")

    _stub_ml_pipelines(monkeypatch, on_scenes=fail_scenes)
    worker = BackgroundWorker(db, data_dir, cfg, ProgressBroadcaster())
    worker.enqueue_scan(folder_id=offline_id)
    worker.enqueue_scan(folder_id=removed_id)
    db.delete_folder(removed_id)

    worker.start()
    worker._queue.join()
    assert worker.stop() is True
    db.close()

    log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
    for sensitive in (
        "Alice_Family_Vault",
        "Summer_2025",
        "alice_portrait",
        "Bob_Private_Deleted",
        str(tmp_path),
        str(secret_folder),
    ):
        assert sensitive not in log_blob


def test_schema_creation_and_worker_work_with_test_doubles(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False

    # 1) Minimal non-SQLite SimpleNamespace double
    ns_db = SimpleNamespace(list_folders=lambda: [], get_folder=lambda _fid: None)
    w_ns = BackgroundWorker(ns_db, tmp_path, cfg, ProgressBroadcaster())
    ran_ns: list[str] = []
    w_ns._execute_job = lambda j: ran_ns.append(j.job_id)
    jid = w_ns.enqueue_scan()
    w_ns.start()
    w_ns._queue.join()
    assert w_ns.stop() is True
    assert ran_ns == [jid]

    # 2) MagicMock double
    mock_db = MagicMock()
    mock_db.list_folders.return_value = []
    w_mock = BackgroundWorker(mock_db, tmp_path, cfg, ProgressBroadcaster())
    ran_mock: list[str] = []
    w_mock._execute_job = lambda j: ran_mock.append(j.job_id)
    jid_mock = w_mock.enqueue_scan()
    w_mock.start()
    w_mock._queue.join()
    assert w_mock.stop() is True
    assert ran_mock == [jid_mock]

    # 3) Raw sqlite3.Connection without row_factory and without folders table
    raw_conn = sqlite3.connect(":memory:", check_same_thread=False)
    raw_store = JobRecoveryStore(raw_conn)
    assert raw_store.ensure_schema() is True
    raw_store.create_job("raw_1", folder_id=7, recluster_only=False)
    assert raw_store.get_job("raw_1").folder_id == 7
    raw_conn.close()

    # 4) Minimal FakeTxDb with write_tx() yielding bare sqlite3.Connection (no folders table, no get_folder)
    bare_conn = sqlite3.connect(str(tmp_path / "bare.db"), check_same_thread=False)

    class FakeTxDb:
        @contextmanager
        def write_tx(self):
            yield bare_conn
            bare_conn.commit()

        def get_conn(self):
            return bare_conn

        def list_folders(self):
            return []

    fake_tx_db = FakeTxDb()
    w_tx = BackgroundWorker(fake_tx_db, tmp_path, cfg, ProgressBroadcaster())
    ran_tx: list[str] = []
    w_tx._execute_job = lambda j: ran_tx.append(j.job_id)
    jid_tx = w_tx.enqueue_scan(folder_id=42)
    w_tx.start()
    w_tx._queue.join()
    assert w_tx.stop() is True
    assert ran_tx == [jid_tx]
    assert JobRecoveryStore(fake_tx_db).get_job(jid_tx).status == "completed"
    bare_conn.close()

    # 5) Minimal FakeConnOnlyDb with get_conn() only (no write_tx)
    conn_only = sqlite3.connect(str(tmp_path / "conn_only.db"), check_same_thread=False)

    class FakeConnOnlyDb:
        def get_conn(self):
            return conn_only

    conn_only_store = JobRecoveryStore(FakeConnOnlyDb())
    assert conn_only_store.ensure_schema() is True
    conn_only_store.create_job("co_1", folder_id=None, recluster_only=True)
    assert conn_only_store.get_job("co_1").recluster_only is True
    conn_only.close()

    # 6) Minimal FakeWriteOnlyDb with write_tx() only (no get_conn)
    write_only_conn = sqlite3.connect(str(tmp_path / "write_only.db"), check_same_thread=False)

    class FakeWriteOnlyDb:
        @contextmanager
        def write_tx(self):
            yield write_only_conn
            write_only_conn.commit()

    wo_store = JobRecoveryStore(FakeWriteOnlyDb())
    assert wo_store.ensure_schema() is True
    wo_store.create_job("wo_1", folder_id=3, recluster_only=False)
    assert wo_store.get_job("wo_1").folder_id == 3
    write_only_conn.close()


def test_full_verification_recovers_separately_from_quick_scan(tmp_path: Path) -> None:
    db = Database(tmp_path / "gallery.db")
    try:
        folder_id = db.add_or_get_folder(str(tmp_path))["id"]
        store = JobRecoveryStore(db)
        store.create_job("verify", folder_id, verify_hashes=True)
        assert store.find_queued_job(folder_id) is None
        assert store.find_queued_job(folder_id, verify_hashes=True).job_id == "verify"
        store.mark_running("verify")
        store.update_stage("verify", "ingesting")
        store.create_job("quick", folder_id)
        recovered = JobRecoveryStore(db).recover_pending_jobs()
        jobs = [BackgroundWorker._job_from_persisted(row) for row in recovered]
        assert [(j.job_id, j.verify_hashes) for j in jobs] == [("verify", True), ("quick", False)]
    finally:
        db.close()
