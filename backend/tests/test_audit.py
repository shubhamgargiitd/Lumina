from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.api import _contained_file, create_app
from backend.config import AppConfig, load_config
from backend.db import Database
from backend.ingest import ingest_folder
from backend.tests.test_db_batch import _make_photo_record
from backend.tests.test_people_ops import _setup_test_app
from backend.services.people_ops import apply_face_overrides
from backend.worker import BackgroundWorker, ProgressBroadcaster


def test_migrate_legacy_gallery_twice(tmp_path):
    path = tmp_path / "gallery.db"
    db = Database(path)
    folder = db.add_or_get_folder(str(tmp_path))
    photo = db.upsert_photo(_make_photo_record(folder["id"], str(tmp_path / "a.jpg"), "a.jpg", "old"))
    db.close()
    with sqlite3.connect(path) as conn:
        for trig in ("tr_photos_fts_ai", "tr_photos_fts_au", "tr_photos_fts_ad"):
            conn.execute(f"DROP TRIGGER IF EXISTS {trig}")
        conn.execute("DROP TABLE IF EXISTS photos_fts")
        conn.execute("DROP INDEX idx_photos_scene_cat")
        conn.execute("ALTER TABLE photos DROP COLUMN scene_category")
        conn.execute("ALTER TABLE person_overrides DROP COLUMN merged_into_anchor_face_id")
        conn.execute("INSERT INTO person_overrides(person_id, custom_name, updated_at) VALUES (1,'Jane','now')")
    for _ in range(2):
        db = Database(path)
        conn = db.get_conn()
        assert conn.execute("SELECT sha256, scene_category FROM photos WHERE id=?", (photo,)).fetchone()[:] == ("old", None)
        assert conn.execute("SELECT custom_name, merged_into_anchor_face_id FROM person_overrides").fetchone()[:] == ("Jane", None)
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        db.close()


def test_concurrent_readers_writers_and_watcher_followup(tmp_path):
    db = Database(tmp_path / "gallery.db")
    def register(i):
        folder = db.add_or_get_folder(str(tmp_path / str(i % 10)))
        db.get_stats()
        return folder["id"]
    with ThreadPoolExecutor(max_workers=12) as pool:
        assert len(set(pool.map(register, range(120)))) == 10
    worker = BackgroundWorker(db, tmp_path, AppConfig(), ProgressBroadcaster())
    runs = []
    def run(job):
        runs.append(job)
        if len(runs) == 1:
            for _ in range(8):
                worker._on_watcher_change()
    worker._execute_job = run
    worker.enqueue_scan()
    worker.start()
    worker._queue.join()
    assert worker.stop() and len(runs) == 2
    db.close()


def test_unchanged_repaired_thumbnail_preserves_faces_and_changed_hash_expires(tmp_path):
    db = Database(tmp_path / "data/gallery.db")
    folder = db.add_or_get_folder(str(tmp_path / "photos"))
    photos = Path(folder["path"])
    photos.mkdir()
    path = photos / "a.jpg"
    Image.new("RGB", (16, 16), "red").save(path)
    data = db.db_path.parent
    cfg = AppConfig().ingestion
    ingest_folder(db, folder, data, cfg)
    row = next(iter(db.get_folder_photo_index(folder["id"]).values()))
    with db.write_tx() as conn:
        conn.execute("UPDATE photos SET faces_processed=1")
    (data / "thumbnails" / row["thumbnail_path"]).unlink()
    ingest_folder(db, folder, data, cfg)
    assert db.get_conn().execute("SELECT faces_processed FROM photos").fetchone()[0] == 1
    Image.new("RGB", (16, 16), "blue").save(path)
    ingest_folder(db, folder, data, cfg)
    db.close()


def test_manual_edits_with_new_ids_and_dbscan_noise(tmp_path):
    client, db, data, (target, source), (anchor, removed, moved) = _setup_test_app(tmp_path)
    assert client.put(f"/api/people/{target}/avatar", json={"face_id": moved}).status_code == 404
    assert client.patch(f"/api/people/{target}", json={"name":"Jane"}).status_code == 200
    assert client.put(f"/api/people/{target}/avatar", json={"face_id":anchor}).status_code == 200
    assert client.post("/api/people/merge", json={"source_id":source, "target_id":target}).status_code == 200
    assert client.delete(f"/api/people/{target}/faces/{removed}").status_code == 200
    for _ in range(2):
        db.replace_person_clusters([], [(None, face) for face in (moved, anchor, removed)])
        apply_face_overrides(db, data)
        people, unassigned = db.list_people()
        assert len(people) == 1 and unassigned == 1
        person = people[0]
        assert person["name"] == "Jane" and person["face_count"] == 2
        assert db.get_conn().execute("SELECT representative_face_id FROM person_clusters WHERE id=?",
                                     (person["id"],)).fetchone()[0] == anchor
        assert (data / "avatars" / person["avatar_path"]).is_file()
    db.close()


def test_cache_boundaries(tmp_path):
    cache = tmp_path / "thumbnails"
    cache.mkdir()
    thumb = cache / "sample.webp"
    thumb.touch()
    assert _contained_file(cache, thumb) == thumb
    assert _contained_file(cache, cache) is None
    assert _contained_file(tmp_path / "other", thumb) is None


def test_recluster_claim_is_atomic(tmp_path):
    db = Database(tmp_path / "gallery.db")
    worker = BackgroundWorker(db, tmp_path, AppConfig(), ProgressBroadcaster())
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: worker.enqueue_recluster_if_idle(), range(32)))
    assert sum(job is not None for job in results) == 1
    db.close()


def test_heif_decode_and_thumbnail_revalidation(tmp_path):
    import io
    import pillow_heif

    photos = tmp_path / "photos"
    photos.mkdir()
    path = photos / "sample.heic"
    pillow_heif.from_pillow(Image.new("RGB", (40, 32), "blue")).save(path)
    data = tmp_path / "data"
    cfg = AppConfig()
    app = create_app(cfg, data)
    with TestClient(app) as client:
        db = app.state.db
        folder = db.add_or_get_folder(str(photos))
        assert ingest_folder(db, folder, data, cfg.ingestion).new_photos == 1
        item = client.get("/api/photos").json()["items"][0]
        thumb = client.get(item["thumbnail_url"])
        assert thumb.status_code == 200 and thumb.headers["cache-control"] == "no-cache"
        url = f"/api/media/full/{item['id']}"
        full = client.get(url)
        assert full.headers["content-type"] == "image/jpeg"
        with Image.open(io.BytesIO(full.content)) as image:
            assert image.size == (40, 32)
        path.write_bytes(b"corrupt synthetic HEIC")
        assert client.get(url).status_code == 422


def test_settings_restart_validation_io_failure_and_shutdown(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    cfg = load_config()
    events = []
    app = create_app(cfg, tmp_path, lambda: events.append("shutdown"), config_path)
    with TestClient(app) as client:
        assert client.patch("/api/settings", json={"scenes":{"batch_size_gpu":0}}).status_code == 422
        assert client.patch("/api/settings", json={"locations":{"trip_gap_hours":"bad"}}).status_code == 422
        assert not config_path.exists()
        assert client.patch("/api/settings", json={"scenes":{"batch_size_gpu":12}}).status_code == 200
        assert load_config(config_path).scenes.batch_size_gpu == 12
        def denied(*args):
            raise PermissionError("read only")
        with monkeypatch.context() as scoped:
            scoped.setattr("backend.api.os.replace", denied)
            assert client.patch("/api/settings", json={"scenes":{"batch_size_gpu":7}}).status_code == 500
        assert client.get("/api/settings").json()["scenes"]["batch_size_gpu"] == 12
        assert client.post("/api/shutdown", headers={"Origin": "https://example.invalid"}).status_code == 403
        assert not events
        with client.stream("GET", "/events/progress") as stream:
            lines = stream.iter_lines()
            assert next(lines).startswith("data: ")
            assert client.post("/api/shutdown").json() == {"status":"shutting_down"}
            assert list(lines) in ([], [""])
        print("ASGI /health", client.get("/health").json())
    assert events == ["shutdown"]
    captured = {}
    def capture(**args):
        captured.update(args)
        return app
    monkeypatch.setattr(main, "create_app", capture)
    monkeypatch.setattr(main, "parse_args", lambda: SimpleNamespace(config=None, data_dir=tmp_path,
                        host=None, port=None, parent_pid=None))
    monkeypatch.setattr(main.uvicorn.Server, "run", lambda self: None)
    main.main()
    assert captured["config_path"] == config_path
    assert captured["config"].scenes.batch_size_gpu == 12

def test_incomplete_folder_walk_keeps_index(tmp_path, monkeypatch):
    import pytest

    db = Database(tmp_path / "gallery.db")
    folder = db.add_or_get_folder(str(tmp_path))
    db.upsert_photo(_make_photo_record(folder["id"], str(tmp_path / "a.jpg"), "a.jpg", "original"))
    def unreadable(path, onerror):
        onerror(PermissionError("temporarily unavailable"))
    monkeypatch.setattr("backend.ingest.os.walk", unreadable)
    with pytest.raises(PermissionError):
        ingest_folder(db, folder, tmp_path / "data", AppConfig().ingestion)
    assert len(db.get_folder_photo_index(folder["id"])) == 1
    assert db.get_folder(folder["id"])["status"] == "error"
    db.close()

def test_uvicorn_startup_and_shutdown_with_asgi_transport(tmp_path, monkeypatch, capsys):
    """Start a real listener and target its running app via in-process HTTP transport."""
    import asyncio
    import httpx

    async def exercise(server):
        serving = asyncio.create_task(server.serve())
        try:
            async with asyncio.timeout(20):
                while not server.started:
                    if serving.done():
                        await serving
                        raise AssertionError("Uvicorn exited before startup")
                    await asyncio.sleep(.02)
            port = server.servers[0].sockets[0].getsockname()[1]
            assert port > 0
            transport = httpx.ASGITransport(app=server.config.app)
            async with httpx.AsyncClient(transport=transport, base_url=f"http://127.0.0.1:{port}") as client:
                health = await client.get("/health")
                assert health.status_code == 200 and health.json()["db_ready"]
                assert health.json()["hardware"]["onnx_provider"].endswith("ExecutionProvider")
                shutdown = await client.post("/api/shutdown")
                assert shutdown.status_code == 200 and shutdown.json()["status"] == "shutting_down"
                print("ASGI transport:", health.status_code, health.json()["hardware"], shutdown.json())
            await asyncio.wait_for(serving, 10)
            return port
        finally:
            server.should_exit = True
            if not serving.done():
                await asyncio.wait_for(serving, 10)

    ports = []
    def run(server):
        # A worker thread uses the same offline event-loop policy as TestClient.
        with ThreadPoolExecutor(1) as pool:
            ports.append(pool.submit(asyncio.run, exercise(server)).result(timeout=45))

    monkeypatch.setattr(main, "parse_args", lambda: SimpleNamespace(config=None, data_dir=tmp_path,
                        host="127.0.0.1", port=0, parent_pid=None))
    monkeypatch.setattr(main.uvicorn.Server, "run", run)
    main.main()
    output = capsys.readouterr().out
    assert f"READY http://127.0.0.1:{ports[0]}" in output
    print(output)


def test_model_choice_validation_and_catalog_lock(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    models = tmp_path / "models"
    monkeypatch.setenv("GALLERY_MODELS_DIR", str(models))
    app = create_app(load_config(), tmp_path, config_path=config_path)
    with TestClient(app) as client:
        def choose(name):
            return client.patch("/api/settings", json={"faces": {"model_name": name}})

        assert choose("../outside").status_code == 422
        assert choose("buffalo_l").status_code == 422
        assert not config_path.exists()
        pack = models / "insightface" / "models" / "buffalo_l"
        pack.mkdir(parents=True)
        (pack / "stub.onnx").touch()
        monkeypatch.setattr("backend.pipelines.face_adapter.inspect_face_model_dir",
                            lambda path: SimpleNamespace(usable=path == pack))
        status = client.get("/api/settings").json()["face_model_options"]
        assert status == {"locked": False, "installed": ["buffalo_l"]}
        assert choose("buffalo_l").status_code == 200
        assert load_config(config_path).faces.model_name == "buffalo_l"
        app.state.db.add_or_get_folder(str(tmp_path))
        assert client.get("/api/settings").json()["face_model_options"]["locked"]
        assert choose("buffalo_s").status_code == 409
        assert choose("buffalo_l").status_code == 200
        assert load_config(config_path).faces.model_name == "buffalo_l"
