from contextlib import closing
import logging
import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database
from backend.services import catalog_backup as backups
from backend.services.diagnostics import EventFormatter


def test_snapshot_includes_committed_wal_and_never_overwrites(tmp_path):
    gallery = Database(tmp_path / "gallery.db")
    db = gallery.get_conn()
    db.execute("PRAGMA wal_autocheckpoint=0")
    db.execute("INSERT INTO stack_preferences VALUES ('example', 4, 1, NULL, NULL)")
    db.commit()
    db.execute("UPDATE stack_preferences SET cover=99")
    backup = backups.create(tmp_path)
    db.rollback()
    gallery.close()
    target = tmp_path / "recovered"
    with closing(sqlite3.connect(backups.restore(backup, target))) as restored:
        assert restored.execute("SELECT cover,expanded FROM stack_preferences").fetchone() == (4, 1)
        assert restored.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    with pytest.raises(FileExistsError):
        backups.restore(backup, target)
    backup.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        backups.restore(backup, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_rotation_only_automatics_and_failure_is_atomic(tmp_path, monkeypatch):
    gallery = Database(tmp_path / "gallery.db")
    manual = backups.create(tmp_path)
    untouched = manual.parent / "another.sqlite"
    untouched.write_bytes(b"keep")
    for _ in range(backups.KEEP + 2):
        with gallery.write_tx() as db:
            gallery.bump_membership_version(db)
        last = backups.create(tmp_path, "auto")
    assert backups.create(tmp_path, "auto") == last
    assert len(backups.snapshots(tmp_path)) == backups.KEEP + 1
    assert manual.exists() and untouched.read_bytes() == b"keep"
    before = list(backups.snapshots(tmp_path))
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(backups, "_copy", fail)
    with pytest.raises(OSError):
        backups.create(tmp_path, "auto")
    assert before == backups.snapshots(tmp_path)
    gallery.close()


def test_api_and_pre_migration_snapshot(tmp_path, monkeypatch):
    db = Database(tmp_path / "gallery.db")
    with db.write_tx() as c:
        for trig in ("tr_photos_fts_ai", "tr_photos_fts_au", "tr_photos_fts_ad"):
            c.execute(f"DROP TRIGGER IF EXISTS {trig}")
        c.execute("DROP TABLE IF EXISTS photos_fts")
        c.execute("ALTER TABLE photos DROP COLUMN lens_model")
    db.close()
    app = create_app(AppConfig(), tmp_path)
    first = backups.snapshots(tmp_path)[0]
    with closing(backups._readonly(first)) as original:
        assert "lens_model" not in {row[1] for row in original.execute("PRAGMA table_info(photos)")}
    with TestClient(app) as client:
        assert client.get("/api/backups").json()["count"] == 1
        assert client.post("/api/backups").json()["count"] == 2
        assert client.post("/api/backups", headers={"Origin": "https://invalid.test"}).status_code == 403
        with monkeypatch.context() as scoped:
            def fail(*args):
                raise OSError("private path")
            scoped.setattr(backups, "create", fail)
            result = client.post("/api/backups")
            assert result.status_code == 503 and "private path" not in result.text
            assert client.get("/api/backups").json()["warning"]
            assert client.get("/health").status_code == 200
    assert len(backups.snapshots(tmp_path)) == 3


def test_log_omits_private_values():
    record = logging.LogRecord("backend.worker", logging.WARNING, "private.py", 1,
                               "private file %s", ("family.jpg",), None)
    message = EventFormatter().format(record)
    assert "WARNING" in message and "private" not in message and "family" not in message


def test_gallery_available_during_hardware_probe(tmp_path, monkeypatch):
    from threading import Event
    from backend.hardware import HardwareStatus
    started, release = Event(), Event()

    def slow_probe(prefer_gpu):
        started.set()
        assert release.wait(10)
        return HardwareStatus(False, None, "CPUExecutionProvider", [])

    monkeypatch.setattr("backend.api.probe_hardware", slow_probe)
    with TestClient(create_app(AppConfig(), tmp_path, defer_probe=True)) as client:
        try:
            assert started.wait(5)
            assert client.get("/health").json()["hardware_pending"]
            assert client.get("/api/photos").json()["total"] == 0
        finally:
            release.set()
        for _ in range(100):
            if not client.get("/health").json()["hardware_pending"]:
                return
        pytest.fail("Probe did not publish hardware state")


def test_restore_cancels_pending_scans_in_copy_only(tmp_path):
    from backend.services.job_recovery import JobRecoveryStore

    gallery = Database(tmp_path / "gallery.db")
    jobs = JobRecoveryStore(gallery)
    jobs.create_job("queued")
    jobs.create_job("running")
    jobs.mark_running("running")
    snapshot = backups.create(tmp_path)
    target = backups.restore(snapshot, tmp_path / "recovered")
    with closing(sqlite3.connect(target)) as conn:
        assert conn.execute("SELECT status FROM scan_jobs").fetchall() == [("cancelled",)] * 2
    assert jobs.get_job("queued").status == "queued"
    assert jobs.get_job("running").status == "running"
    gallery.close()
