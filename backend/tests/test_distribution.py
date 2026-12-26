from hashlib import sha256

import pytest
from PIL import Image

from backend.config import AppConfig
from backend.db import Database
from backend.services.identity_diagnostics import ReadOnlyDatabase
from backend.services.job_recovery import JobRecoveryStore
from backend.worker import BackgroundWorker, ProgressBroadcaster
from scripts import setup_models


def test_diagnostics_supports_hash_and_percent_in_paths(tmp_path):
    path = tmp_path / "gallery #1 100%.db"
    Database(path).close()
    diagnostic = ReadOnlyDatabase(path)
    try:
        assert diagnostic.get_conn().execute("PRAGMA query_only").fetchone()[0] == 1
    finally:
        diagnostic.get_conn().close()


def test_standard_install_keeps_faces_pending_and_completes_scan(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (128, 96), "seagreen").save(photos / "sample.jpg")
    catalog = tmp_path / "catalog"
    db = Database(catalog / "gallery.db")
    folder = db.add_or_get_folder(str(photos))
    stages = []
    monkeypatch.setattr("backend.stacks.rebuild", lambda *args, **kwargs: True)
    monkeypatch.setattr("backend.worker.run_location_pipeline", lambda *args: stages.append("trips"))
    monkeypatch.setattr("backend.worker.run_scene_pipeline", lambda *args, **kwargs: stages.append("scenes"))
    worker = BackgroundWorker(db, catalog, AppConfig(), ProgressBroadcaster(), models_dir=tmp_path / "models")
    worker.start()
    try:
        worker.enqueue_scan(folder_id=folder["id"])
        worker._queue.join()
        assert JobRecoveryStore(db).list_jobs()[0].status == "completed"
        assert stages == ["trips", "scenes"]
        assert len(db.get_pending_face_photos()) == 1
    finally:
        worker.stop()
        db.close()


def test_model_download_checks_bytes_and_reuses_verified_files(tmp_path, monkeypatch):
    payload = b"sample weights"
    digest = sha256(payload).hexdigest()
    path = tmp_path / "model.safetensors"
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        response = setup_models.requests.Response()
        response.status_code = 200
        response._content = payload
        response._content_consumed = True
        return response

    monkeypatch.setattr(setup_models.requests, "get", download)
    with pytest.raises(ValueError, match="Checksum"):
        setup_models.fetch("bad", path, "0" * 64)
    assert not list(tmp_path.iterdir())
    setup_models.fetch("good", path, digest)
    setup_models.fetch("cached", path, digest)
    with pytest.raises(ValueError, match="Checksum"):
        setup_models.fetch("different", path, "0" * 64)
    assert calls == ["bad", "good"]
    assert path.read_bytes() == payload
