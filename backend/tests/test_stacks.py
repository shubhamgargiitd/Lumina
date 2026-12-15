from pathlib import Path
import shutil

from fastapi.testclient import TestClient
from PIL import Image

from backend.api import create_app
from backend.config import AppConfig
from backend.ingest import ingest_folder
from backend.stacks import rebuild


def test_gallery_stacks(tmp_path: Path, monkeypatch):
    data = tmp_path / "catalog"
    monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(tmp_path / "empty"))
    config = AppConfig()
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    Image.new("RGB", (100, 80), "blue").save(a / "first.jpg")
    shutil.copyfile(a / "first.jpg", a / "second.jpg")
    shutil.copyfile(a / "first.jpg", b / "third.jpg")
    Image.new("RGB", (100, 80), "green").save(b / "other.jpg")

    def photos(**params):
        response = client.get("/api/photos", params=params)
        assert response.status_code == 200
        return response.json()

    app = create_app(config, data)
    with TestClient(app) as client:
        db = app.state.db
        for folder in [a, b]:
            ingest_folder(db, db.add_or_get_folder(str(folder)), data, config.ingestion)
        rebuild(db, data, False, print)
        assert photos()["total"] == 4
        assert photos(grouped=True, limit=1, offset=1)["total"] == 2
        assert photos(grouped=True, limit=1, offset=2)["total"] == 2
        assert photos(grouped=True, limit=1, offset=2)["items"] == []
        assert photos(stacks_only=True)["total"] == 1
        stack = next(p for p in photos(grouped=True)["items"] if p["stack_size"] == 3)
        key = stack["stack_id"]
        assert stack["stack_kind"] == "exact"
        members = photos(stack_id=key)["items"]
        assert len(members) == 3 and members[0]["id"] == stack["id"]
        assert client.get(members[0]["thumbnail_url"]).status_code == 200
        cover = next(p for p in members if p["file_name"] == "third.jpg")
        route = "/api/stacks/" + key
        assert client.patch(route, params={"cover": 999}).status_code == 409
        assert client.patch(route, params={"cover": cover["id"]}).is_success
        assert photos(stack_id=key)["items"][0]["id"] == cover["id"]
        assert photos(grouped=True, folder_id=1)["items"][0]["stack_size"] == 2
        assert photos(grouped=True, folder_id=2)["total"] == 2
        assert client.patch(route, params={"expanded": True}).is_success
        assert photos(stacks_only=True)["total"] == 0
        assert photos(grouped=True)["total"] == 4
    app = create_app(config, data)
    with TestClient(app) as client:
        db = app.state.db
        with db.write_tx() as conn:
            conn.execute("DELETE FROM stack_snapshot")
        rebuild(db, data, False, print)
        assert photos(grouped=True)["total"] == 4
        assert client.patch(route, params={"expanded": False}).is_success
        assert photos(grouped=True)["total"] == 2
        assert photos(stack_id=key)["items"][0]["id"] == cover["id"]
        assert client.delete("/api/folders/2").is_success
        assert photos(grouped=True)["items"][0]["stack_size"] == 2
        assert (b / "third.jpg").exists()
