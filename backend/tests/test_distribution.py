from hashlib import sha256

import pytest
from PIL import Image

from backend.config import AppConfig
from backend.db import Database
from backend.services.identity_diagnostics import ReadOnlyDatabase
from backend.services.job_recovery import JobRecoveryStore
from backend.worker import BackgroundWorker, ProgressBroadcaster
from scripts import setup_models


def test_bundled_face_archive_is_used_without_requesting_a_download(tmp_path, monkeypatch):
    archive = tmp_path / "bundled/buffalo_s.zip"
    archive.parent.mkdir()
    archive.write_bytes(b"verified test archive")
    monkeypatch.setattr(setup_models, "FACE_HASH", sha256(archive.read_bytes()).hexdigest())
    imported, downloads = [], []
    monkeypatch.setattr("backend.pipelines.face_adapter.import_local_face_model",
                        lambda source, models, **kwargs: imported.append((source, models)))
    monkeypatch.setattr(setup_models, "fetch", lambda url, *args: downloads.append(url))
    setup_models.setup(tmp_path / "data", include_faces=False)
    assert imported == [(archive, tmp_path / "data/models")]
    assert len(downloads) == 3 and setup_models.FACE_URL not in downloads
    archive.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Checksum"):
        setup_models.setup(tmp_path / "data", include_faces=False)
    assert len(imported) == 1


def test_standard_zip_does_not_install_face_model(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_models, "setup_faces", lambda *args: pytest.fail("unexpected face install"))
    monkeypatch.setattr(setup_models, "fetch", lambda *args: None)
    setup_models.setup(tmp_path / "data", include_faces=False)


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
