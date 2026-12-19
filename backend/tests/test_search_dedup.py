from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import AppConfig
from backend.db import Database, utc_now_iso, vector_to_blob
from backend.pipelines.dedup import find_duplicate_groups
from backend.pipelines.search import search_photos
from backend.routes.search import router as search_router


def _make_unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _seed_db(tmp_path: Path) -> Dict[str, object]:
    data_dir = tmp_path / "data"
    thumbs_dir = data_dir / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)

    db = Database(data_dir / "gallery.db")
    now = utc_now_iso()

    with db.write_tx() as conn:
        f1 = conn.execute(
            "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'indexed')",
            (str(photos_dir / "f1"), now),
        ).lastrowid
        f2 = conn.execute(
            "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'indexed')",
            (str(photos_dir / "f2"), now),
        ).lastrowid
        t1 = conn.execute(
            "INSERT INTO trip_clusters (name, center_lat, center_lon, photo_count) VALUES ('Tokyo', 35.6, 139.7, 2)"
        ).lastrowid
        s1 = conn.execute(
            "INSERT INTO scene_clusters (label, photo_count) VALUES ('Beach', 2)"
        ).lastrowid
        p1_cluster = conn.execute(
            "INSERT INTO person_clusters (name, created_at, updated_at) VALUES ('Alice', ?, ?)",
            (now, now),
        ).lastrowid

    v_target = _make_unit_vec(1)
    v_close = (0.98 * v_target + 0.02 * _make_unit_vec(2)).astype(np.float32)
    v_close /= np.linalg.norm(v_close)
    v_far = _make_unit_vec(99)

    img_a = photos_dir / "a.jpg"
    img_b = photos_dir / "b.jpg"
    img_c = photos_dir / "c.jpg"

    Image.new("RGB", (64, 64), color=(20, 120, 220)).save(img_a)
    Image.new("RGB", (64, 64), color=(21, 121, 221)).save(img_b)
    # Distinct gradient image for c
    arr_c = np.zeros((64, 64, 3), dtype=np.uint8)
    arr_c[:, :32] = [255, 0, 0]
    arr_c[:, 32:] = [0, 255, 0]
    Image.fromarray(arr_c).save(img_c)

    with db.write_tx() as conn:
        pid_a = conn.execute(
            """
            INSERT INTO photos (
                folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                width, height, effective_at, clip_embedding, trip_cluster_id,
                scene_cluster_id, scene_category, clip_processed, ingest_status,
                created_at, updated_at
            ) VALUES (?, ?, 'a.jpg', 100, 1, 'sha_a', 64, 64, '2024-05-01T10:00:00', ?, ?, ?, 'travel', 1, 'indexed', ?, ?)
            """,
            (f1, str(img_a), vector_to_blob(v_target), t1, s1, now, now),
        ).lastrowid

        pid_b = conn.execute(
            """
            INSERT INTO photos (
                folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                width, height, effective_at, clip_embedding, trip_cluster_id,
                scene_cluster_id, scene_category, clip_processed, ingest_status,
                created_at, updated_at
            ) VALUES (?, ?, 'b.jpg', 100, 2, 'sha_b', 64, 64, '2024-05-05T10:00:00', ?, ?, ?, 'travel', 1, 'indexed', ?, ?)
            """,
            (f1, str(img_b), vector_to_blob(v_close), t1, s1, now, now),
        ).lastrowid

        pid_c = conn.execute(
            """
            INSERT INTO photos (
                folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                width, height, effective_at, clip_embedding, trip_cluster_id,
                scene_cluster_id, scene_category, clip_processed, ingest_status,
                created_at, updated_at
            ) VALUES (?, ?, 'c.jpg', 100, 3, 'sha_c', 64, 64, '2024-06-10T10:00:00', ?, NULL, NULL, 'food', 1, 'indexed', ?, ?)
            """,
            (f2, str(img_c), vector_to_blob(v_far), now, now),
        ).lastrowid

        conn.execute(
            """
            INSERT INTO faces (photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding, person_cluster_id)
            VALUES (?, 0, 0, 10, 10, 0.99, ?, ?)
            """,
            (pid_a, vector_to_blob(_make_unit_vec(7)), p1_cluster),
        )

    return {
        "db": db,
        "data_dir": data_dir,
        "v_target": v_target,
        "pid_a": pid_a,
        "pid_b": pid_b,
        "pid_c": pid_c,
        "f1": f1,
        "f2": f2,
        "t1": t1,
        "s1": s1,
        "person1": p1_cluster,
        "files": [img_a, img_b, img_c],
    }


def _make_test_client(db: Database, data_dir: Path) -> TestClient:
    app = FastAPI()
    app.include_router(search_router)
    app.state.db = db
    app.state.data_dir = data_dir
    app.state.config = AppConfig()
    return TestClient(app)


def test_semantic_search_ranking_and_filters(tmp_path: Path, monkeypatch) -> None:
    seeded = _seed_db(tmp_path)
    db: Database = seeded["db"]  # type: ignore[assignment]
    data_dir: Path = seeded["data_dir"]  # type: ignore[assignment]
    v_target: np.ndarray = seeded["v_target"]  # type: ignore[assignment]

    monkeypatch.setattr(
        "backend.pipelines.search.encode_text_query",
        lambda q, config, data_dir, cache=None: v_target,
    )

    res = search_photos(
        db,
        q="ocean",
        config=AppConfig(),
        data_dir=data_dir,
    )
    assert res["total"] == 3
    ids = [item["id"] for item in res["items"]]
    assert ids[0] == seeded["pid_a"]
    assert ids[1] == seeded["pid_b"]
    assert res["items"][0]["score"] >= res["items"][1]["score"]
    assert res["items"][0]["thumbnail_url"] == f"/api/media/thumb/{seeded['pid_a']}"

    # Combined multi-filter: person + trip + category + scene_cluster + folder + date range
    filtered = search_photos(
        db,
        q="ocean",
        person_id=seeded["person1"],  # type: ignore[arg-type]
        trip_id=seeded["t1"],  # type: ignore[arg-type]
        category="travel",
        scene_cluster_id=seeded["s1"],  # type: ignore[arg-type]
        folder_id=seeded["f1"],  # type: ignore[arg-type]
        date_from="2024-05-01",
        date_to="2024-05-02",
        config=AppConfig(),
        data_dir=data_dir,
    )
    assert filtered["total"] == 1
    assert filtered["items"][0]["id"] == seeded["pid_a"]

    # photo_categories table match test
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO photo_categories (photo_id, category_name, score) VALUES (?, 'dessert', 0.91)",
            (seeded["pid_c"],),
        )
    cat_res = search_photos(db, category="dessert")
    assert cat_res["total"] == 1
    assert cat_res["items"][0]["id"] == seeded["pid_c"]
    assert cat_res["items"][0]["thumbnail_url"] == f"/api/media/thumb/{seeded['pid_c']}"

    # FastAPI route test
    client = _make_test_client(db, data_dir)
    resp = client.get("/api/search", params={"q": "ocean", "date_from": "2024-05-04", "date_to": "2024-05-06"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["items"][0]["id"] == seeded["pid_b"]


def test_near_duplicate_grouping_without_deleting_files(tmp_path: Path) -> None:
    seeded = _seed_db(tmp_path)
    db: Database = seeded["db"]  # type: ignore[assignment]
    data_dir: Path = seeded["data_dir"]  # type: ignore[assignment]

    result = find_duplicate_groups(db, data_dir, clip_threshold=0.96, max_hamming=10)
    assert result["total_groups"] == 1
    assert result["total_duplicate_photos"] == 2
    group_ids = {p["id"] for p in result["groups"][0]["photos"]}
    assert group_ids == {seeded["pid_a"], seeded["pid_b"]}

    # Verify lazy photo_hashes table was populated
    cnt = db.get_conn().execute("SELECT COUNT(*) AS c FROM photo_hashes").fetchone()["c"]
    assert cnt == 3

    # Verify no files were deleted
    for fpath in seeded["files"]:  # type: ignore[attr-defined]
        assert Path(fpath).exists()

    # photo_categories table match test
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO photo_categories (photo_id, category_name, score) VALUES (?, 'dessert', 0.91)",
            (seeded["pid_c"],),
        )
    cat_res = search_photos(db, category="dessert")
    assert cat_res["total"] == 1
    assert cat_res["items"][0]["id"] == seeded["pid_c"]
    assert cat_res["items"][0]["thumbnail_url"] == f"/api/media/thumb/{seeded['pid_c']}"

    # FastAPI route test
    client = _make_test_client(db, data_dir)
    resp = client.get("/api/duplicates", params={"clip_threshold": 0.96, "max_hamming": 10})
    assert resp.status_code == 200
    assert resp.json()["total_groups"] == 1

    # Zero-norm CLIP vectors must be ignored safely in vectorized dedup without crashing
    with db.write_tx() as conn:
        conn.execute("UPDATE photos SET clip_embedding = ? WHERE id = ?", (np.zeros(512, dtype=np.float32).tobytes(), seeded["pid_a"]))
    after_zero = find_duplicate_groups(db, data_dir, clip_threshold=0.96, max_hamming=10)
    assert after_zero["total_groups"] == 0
