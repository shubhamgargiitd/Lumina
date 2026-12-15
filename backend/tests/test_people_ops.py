from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.db import Database, utc_now_iso, vector_to_blob
from backend.routes.people import router as people_router
from backend.services.people_ops import apply_face_overrides


def _setup_test_app(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / "test.db")
    db.init_schema()

    img1_path = tmp_path / "photo1.jpg"
    img2_path = tmp_path / "photo2.jpg"
    Image.new("RGB", (200, 200), color=(200, 100, 100)).save(img1_path)
    Image.new("RGB", (200, 200), color=(100, 200, 100)).save(img2_path)

    now = utc_now_iso()
    emb = vector_to_blob(np.ones(512, dtype=np.float32))
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'ready')",
            (str(tmp_path), now),
        )
        folder_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """
            INSERT INTO photos (
                folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                effective_at, created_at, updated_at
            ) VALUES (?, ?, 'photo1.jpg', 100, 1, 'a', ?, ?, ?)
            """,
            (folder_id, str(img1_path), now, now, now),
        )
        p1_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """
            INSERT INTO photos (
                folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                effective_at, created_at, updated_at
            ) VALUES (?, ?, 'photo2.jpg', 100, 1, 'b', ?, ?, ?)
            """,
            (folder_id, str(img2_path), now, now, now),
        )
        p2_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """
            INSERT INTO person_clusters (name, face_count, photo_count, created_at, updated_at)
            VALUES ('Person 1', 2, 2, ?, ?)
            """,
            (now, now),
        )
        c1_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """
            INSERT INTO person_clusters (name, face_count, photo_count, created_at, updated_at)
            VALUES ('Person 2', 1, 1, ?, ?)
            """,
            (now, now),
        )
        c2_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """
            INSERT INTO faces (photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding, person_cluster_id)
            VALUES (?, 0.1, 0.1, 0.5, 0.5, 0.99, ?, ?)
            """,
            (p1_id, emb, c1_id),
        )
        f1_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """
            INSERT INTO faces (photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding, person_cluster_id)
            VALUES (?, 0.2, 0.2, 0.6, 0.6, 0.95, ?, ?)
            """,
            (p2_id, emb, c1_id),
        )
        f2_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """
            INSERT INTO faces (photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding, person_cluster_id)
            VALUES (?, 0.3, 0.3, 0.7, 0.7, 0.92, ?, ?)
            """,
            (p2_id, emb, c2_id),
        )
        f3_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    app = FastAPI()
    app.state.db = db
    app.state.data_dir = data_dir
    app.include_router(people_router)
    client = TestClient(app)
    return client, db, data_dir, (c1_id, c2_id), (f1_id, f2_id, f3_id)


def test_rename_and_persist_across_recluster(tmp_path: Path) -> None:
    client, db, data_dir, (c1_id, _), _ = _setup_test_app(tmp_path)

    resp = client.patch(f"/api/people/{c1_id}", json={"name": "Alice"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "Alice"
    assert body["is_user_named"] is True

    # Simulate re-clustering overwriting person_clusters.name
    with db.write_tx() as conn:
        conn.execute(
            "UPDATE person_clusters SET name = 'Person 1', is_user_named = 0 WHERE id = ?",
            (c1_id,),
        )

    apply_face_overrides(db, data_dir)

    conn = db.get_conn()
    row = conn.execute("SELECT name, is_user_named FROM person_clusters WHERE id = ?", (c1_id,)).fetchone()
    assert row["name"] == "Alice"
    assert row["is_user_named"] == 1


def test_merge_and_persist_across_recluster(tmp_path: Path) -> None:
    client, db, data_dir, (c1_id, c2_id), (f1_id, f2_id, f3_id) = _setup_test_app(tmp_path)

    resp = client.post("/api/people/merge", json={"source_id": c2_id, "target_id": c1_id})
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == c1_id
    assert body["face_count"] == 3

    # Simulate re-clustering recreating c2_id and assigning f3_id back to c2_id
    now = utc_now_iso()
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO person_clusters (id, name, face_count, photo_count, created_at, updated_at) VALUES (?, 'Person 2', 1, 1, ?, ?)",
            (c2_id, now, now),
        )
        conn.execute("UPDATE faces SET person_cluster_id = ? WHERE id = ?", (c2_id, f3_id))

    apply_face_overrides(db, data_dir)

    conn = db.get_conn()
    c2 = conn.execute("SELECT id FROM person_clusters WHERE id = ?", (c2_id,)).fetchone()
    f3 = conn.execute("SELECT person_cluster_id FROM faces WHERE id = ?", (f3_id,)).fetchone()
    c1 = conn.execute("SELECT face_count FROM person_clusters WHERE id = ?", (c1_id,)).fetchone()
    assert c2 is None
    assert f3["person_cluster_id"] == c1_id
    assert c1["face_count"] == 3


def test_remove_face_and_persist_across_recluster(tmp_path: Path) -> None:
    client, db, data_dir, (c1_id, _), (_, f2_id, _) = _setup_test_app(tmp_path)

    resp = client.delete(f"/api/people/{c1_id}/faces/{f2_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    # Simulate re-clustering putting f2_id back into c1_id
    with db.write_tx() as conn:
        conn.execute("UPDATE faces SET person_cluster_id = ? WHERE id = ?", (c1_id, f2_id))

    apply_face_overrides(db, data_dir)

    conn = db.get_conn()
    f2 = conn.execute("SELECT person_cluster_id FROM faces WHERE id = ?", (f2_id,)).fetchone()
    c1 = conn.execute("SELECT face_count FROM person_clusters WHERE id = ?", (c1_id,)).fetchone()
    assert f2["person_cluster_id"] is None
    assert c1["face_count"] == 1


def test_custom_avatar_and_list_faces(tmp_path: Path) -> None:
    client, db, data_dir, (c1_id, _), (f1_id, _, _) = _setup_test_app(tmp_path)

    faces_resp = client.get(f"/api/people/{c1_id}/faces")
    assert faces_resp.status_code == 200
    assert len(faces_resp.json()["faces"]) == 2
    # Set thumbnail_path on photo1 to verify /api/media/thumb/{photo_id}
    with db.write_tx() as conn:
        conn.execute("UPDATE photos SET thumbnail_path = 'thumb1.webp' WHERE id = (SELECT photo_id FROM faces WHERE id = ?)", (f1_id,))
    faces_resp2 = client.get(f"/api/people/{c1_id}/faces")
    f1_item = [f for f in faces_resp2.json()["faces"] if f["id"] == f1_id][0]
    assert f1_item["thumbnail_url"] == f"/api/media/thumb/{f1_item['photo_id']}"

    avatar_resp = client.put(f"/api/people/{c1_id}/avatar", json={"face_id": f1_id})
    assert avatar_resp.status_code == 200
    assert avatar_resp.json()["avatar_url"] == f"/api/media/avatar/{c1_id}"

    avatar_file = data_dir / "avatars" / f"person_{c1_id}.webp"
    assert avatar_file.exists()

    # Simulate real re-clustering with AUTOINCREMENT new IDs via db.replace_person_clusters
    avatar_file.unlink()
    emb = vector_to_blob(np.ones(512, dtype=np.float32))
    db.replace_person_clusters(
        [
            {
                "temp_id": 0,
                "name": "Person 1",
                "avatar_path": None,
                "representative_face_id": f1_id,
                "centroid_embedding": emb,
                "face_count": 1,
                "photo_count": 1,
            }
        ],
        [(0, f1_id)],
    )

    apply_face_overrides(db, data_dir)

    conn = db.get_conn()
    row = conn.execute(
        "SELECT id, avatar_path, representative_face_id FROM person_clusters WHERE representative_face_id = ?",
        (f1_id,),
    ).fetchone()
    new_id = row["id"]
    assert new_id != c1_id
    assert row["avatar_path"] == f"person_{new_id}.webp"
    assert (data_dir / "avatars" / f"person_{new_id}.webp").exists()
