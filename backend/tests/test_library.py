"""Catalog-only organization, combined filters, ranking and migration tests."""
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, vector_to_blob
from backend.services import catalog_backup
from backend.tests.test_db_batch import _make_photo_record


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    from backend.hardware import HardwareStatus
    monkeypatch.setattr("backend.api.probe_hardware", lambda **_: HardwareStatus(False, "CPU", "CPU", []))
    with TestClient(create_app(AppConfig(), tmp_path)) as client:
        db = client.app.state.db
        folder = db.add_or_get_folder(str(tmp_path / "samples"))
        records = []
        for i, name in enumerate(("IMG_1%.jpg", "IMGx10.jpg", "Straße.jpg", "other.png")):
            rec = _make_photo_record(folder["id"], str(tmp_path / "samples" / name), name, f"sha-{i}",
                                     width=[80, 50, 100, 100][i], height=80)
            rec.update(effective_at=f"2026-01-0{i + 1}T23:59:59.800", gps_lat=0 if i == 1 else None,
                       gps_lon=0 if i == 1 else None)
            records.append(rec)
        db.upsert_photos_batch(records)
        with db.write_tx() as conn:
            conn.execute(
                "UPDATE photos SET camera_make='Sony', camera_model='A7 IV', lens_model='FE 35mm' WHERE id=1"
            )
            conn.execute(
                "UPDATE photos SET camera_make='Apple', camera_model='iPhone 15_Pro', lens_model='Main' WHERE id=3"
            )
        db.save_clip_embeddings([(1, vector_to_blob([1, 0])), (2, vector_to_blob([.9, .1])),
                                 (3, vector_to_blob([0, 1]))])
        yield client, db


def test_create_rename_conflict_and_delete_album(gallery):
    client, db = gallery
    created = client.post("/api/albums", json={"name": "  Café  ", "photo_ids": [2, 1, 1]})
    assert created.status_code == 201
    assert created.json() == {"album_id": 1, "changed_ids": [2, 1]}
    assert client.post("/api/albums", json={"name": "CAFE\u0301"}).status_code == 409
    for name in (" ", "x" * 81, "first\nsecond"):
        assert client.post("/api/albums", json={"name": name}).status_code == 422
    client.post("/api/albums", json={"name": "Other"}).raise_for_status()
    assert client.patch("/api/albums/1", json={"name": "other"}).status_code == 409
    client.patch("/api/albums/1", json={"name": "City walks"}).raise_for_status()
    assert client.get("/api/library").json()["albums"][0] == {
        "id": 1, "name": "City walks", "photo_count": 2, "cover_photo_id": 2}
    assert client.get("/api/photos", params={"album_id": 1}).json()["total"] == 2
    assert client.get("/api/photos", params={"unfiled": True}).json()["total"] == 2
    client.delete("/api/albums/1").raise_for_status()
    assert client.delete("/api/albums/1").status_code == 404
    assert db.get_conn().execute("SELECT COUNT(*) FROM album_photos").fetchone()[0] == 0
    assert client.get("/api/photos").json()["total"] == 4


def test_atomic_membership_and_precise_undo(gallery):
    client, db = gallery
    assert client.post("/api/albums", json={"name": "Broken", "photo_ids": [1, 999]}).status_code == 409
    assert not client.get("/api/library").json()["albums"]
    client.post("/api/albums", json={"name": "Travel"}).raise_for_status()
    for url in ("/api/albums/1/photos", "/api/favorites"):
        def edit(ids, present=True):
            return client.put(url, json={"photo_ids": ids, "present": present})
        for ids in ([], [0], [True], [1.5], ["1"], [2**65], [1] * 5001):
            assert edit(ids).status_code == 422
        assert edit([2, 99]).status_code == 409
        assert edit([2]).json()["changed_ids"] == [2]
        change = edit([1, 2, 3, 3]).json()["changed_ids"]
        assert change == [1, 3]
        assert edit([1, 2, 3]).json()["changed_ids"] == []
        assert edit(change, False).json()["changed_ids"] == [1, 3]
    assert client.get("/api/photos/2").json()["favorite"] is True
    library = client.get("/api/library").json()
    assert library["albums"][0]["photo_count"] == library["favorite_count"] == 1
    with db.write_tx() as conn:
        conn.execute("DELETE FROM photos WHERE id=2")
    assert client.get("/api/library").json()["albums"][0]["photo_count"] == 0
    assert client.get("/api/library").json()["favorite_count"] == 0


def test_filters_are_identical_for_browse_and_search(gallery):
    client, db = gallery
    client.post("/api/albums", json={"name": "One", "photo_ids": [1, 2, 3]}).raise_for_status()
    client.put("/api/favorites", json={"photo_ids": [2, 3], "present": True}).raise_for_status()
    db.save_photo_faces(2, [{"bbox_x1": 1, "bbox_y1": 2, "bbox_x2": 4, "bbox_y2": 5,
                             "det_score": .9, "embedding": b"x" * 16}])
    for url in ("/api/photos", "/api/search"):
        for params, expected in [
            ({"favorite": True, "album_id": 1, "date_to": "2026-01-02", "has_faces": True}, [2]),
            ({"filename": "_1%"}, [1]), ({"filename": "STRASSE"}, [3]),
            ({"has_gps": True, "orientation": "portrait"}, [2]),
            ({"has_faces": False, "has_gps": False, "unfiled": True}, [4]),
            ({"orientation": "square"}, [1]),
            ({"orientation": "landscape", "sort": "date_asc"}, [3, 4]),
            ({"camera": "35mm"}, [1]),
            ({"camera": "15_pro"}, [3]),
            ({"camera": "sony", "album_id": 1}, [1]),
        ]:
            response = client.get(url, params=params)
            assert response.status_code == 200, response.text
            assert [r["id"] for r in response.json()["items"]] == expected
        assert client.get(url, params={"orientation": "bad"}).status_code == 422
        assert client.get(url, params={"album_id": -1}).status_code == 422


def test_stack_counts_follow_cover_scope_digest_and_paging(gallery):
    client, db = gallery
    other = db.add_or_get_folder("other")["id"]
    with db.write_tx() as conn:
        conn.execute("UPDATE photos SET folder_id=? WHERE id=1", (other,))
        conn.execute("""INSERT INTO stack_members(photo_id,digest,stack_id,kind,score)
                        SELECT id,sha256,'A','similar_stack',1 FROM photos WHERE id<4""")
        conn.execute("INSERT INTO stack_preferences(stack_id,cover) VALUES ('A',1)")

    def page(**params):
        res = client.get("/api/photos", params={"grouped": True, **params})
        res.raise_for_status()
        data = res.json()
        return data["total"], data["stack_count"], [
            (item["id"], item["stack_size"]) for item in data["items"]]

    assert page() == (2, 1, [(4, 1), (1, 3)])
    assert page(limit=1) == (2, 1, [(4, 1)])
    assert page(offset=5) == (2, 1, [])
    assert page(folder_id=other) == (1, 0, [(1, 1)])
    assert page(folder_id=1, sort="date_asc") == (2, 1, [(2, 2), (4, 1)])
    assert page(stacks_only=True) == (1, 1, [(1, 3)])
    assert page(stack_id="A") == (3, 0, [(1, 3), (2, 3), (3, 3)])
    with db.write_tx() as conn:
        conn.execute("UPDATE stack_preferences SET expanded=1")
        conn.execute("UPDATE photos SET sha256='new' WHERE id=2")
    assert page() == (4, 0, [(4, 1), (3, 2), (2, 1), (1, 2)])
    assert page(stacks_only=True) == (0, 0, [])
    assert page(stack_id="A") == (2, 0, [(1, 2), (3, 2)])
    assert page(grouped=False) == (4, 0, [(4, 1), (3, 1), (2, 1), (1, 1)])


def test_similarity_excludes_source_and_skips_invalid_vectors(gallery, monkeypatch):
    client, db = gallery
    def no_encoder(*args, **kwargs):
        pytest.fail("Image-to-image search must not load the text encoder")
    monkeypatch.setattr("backend.pipelines.search.encode_text_query", no_encoder)
    result = client.get("/api/search?similar_to=1&limit=1").json()
    assert result["total"] == 2 and result["items"][0]["id"] == 2
    assert client.get("/api/search?similar_to=1&offset=1").json()["items"][0]["id"] == 3
    assert client.get("/api/search?similar_to=1&has_gps=true").json()["total"] == 1
    assert client.get("/api/search?similar_to=1&q=cat").status_code == 422
    assert client.get("/api/search?similar_to=4").status_code == 409
    assert client.get("/api/search?similar_to=99").status_code == 404
    for blob in (b"x", vector_to_blob([1, 2, 3]), b"\0" * 8, np.array([np.nan, 0], dtype="f").tobytes()):
        db.save_clip_embeddings([(2, blob)])
        assert client.get("/api/search?similar_to=1").json()["total"] == 1


def test_large_edits_and_paging(gallery):
    client, db = gallery
    db.upsert_photos_batch([_make_photo_record(1, f"synthetic/{i}", f"{i}.jpg", str(i)) for i in range(601)])
    ids = list(range(1, 606))
    db.save_clip_embeddings([(i, vector_to_blob([1, 0])) for i in ids])
    assert client.put("/api/favorites", json={"photo_ids": ids + [999], "present": True}).status_code == 409
    assert client.get("/api/library").json()["favorite_count"] == 0
    assert client.put("/api/favorites", json={"photo_ids": ids, "present": True}).json()["changed_ids"] == ids
    res = client.get("/api/search?similar_to=1&favorite=true&limit=15&offset=50").json()
    assert res["total"] == 60 and len(res["items"]) == 10
    assert len({r["id"] for r in res["items"]}) == 10


def test_album_and_favorites_survive_updates_backups_and_schema_upgrade(gallery, tmp_path):
    client, db = gallery
    client.post("/api/albums", json={"name": "Keepsakes", "photo_ids": [1]}).raise_for_status()
    client.put("/api/favorites", json={"photo_ids": [1], "present": True}).raise_for_status()
    first = db.get_photo_detail(1)
    db.upsert_photo(_make_photo_record(1, first["file_path"], first["file_name"], "changed"))
    snapshot = catalog_backup.create(tmp_path)
    path = catalog_backup.restore(snapshot, tmp_path / "restored")
    restored = Database(path)
    try:
        assert restored.get_photo_detail(1)["favorite"] == 1
        assert restored.get_conn().execute("SELECT * FROM album_photos").fetchone()[:] == (1, 1)
    finally:
        restored.close()
    with sqlite3.connect(path) as conn:
        conn.executescript("DROP TABLE album_photos; DROP TABLE albums; DROP INDEX idx_favorite_date;"
                           "ALTER TABLE photos DROP COLUMN favorite;")
    for _ in range(2):
        upgraded = Database(path)
        assert upgraded.get_photo_detail(1)["favorite"] == 0
        assert upgraded.query_photos()[1] == 4
        assert not upgraded.get_conn().execute("PRAGMA foreign_key_check").fetchall()
        upgraded.close()
