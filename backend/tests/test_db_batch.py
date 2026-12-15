from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from backend.config import IngestionConfig
from backend.db import Database
from backend.ingest import ingest_folder


def _make_photo_record(
    folder_id: int,
    file_path: str,
    file_name: str,
    sha256: str,
    *,
    width: int = 800,
    height: int = 600,
    ingest_status: str = "indexed",
) -> Dict[str, Any]:
    return {
        "folder_id": folder_id,
        "file_path": file_path,
        "file_name": file_name,
        "file_size": 1234,
        "mtime_ns": 1000,
        "sha256": sha256,
        "width": width,
        "height": height,
        "taken_at": "2025-01-01T12:00:00",
        "effective_at": "2025-01-01T12:00:00",
        "camera_make": "Canon",
        "camera_model": "EOS R6",
        "lens_model": "RF 50mm",
        "exif_json": "{}",
        "gps_lat": None,
        "gps_lon": None,
        "thumbnail_path": f"{sha256[:2]}/{sha256}.webp",
        "clip_embedding": None,
        "faces_processed": 0,
        "clip_processed": 0,
        "ingest_status": ingest_status,
        "error_message": None,
    }


def test_upsert_photos_batch_insert_and_update_resets_relations(tmp_path: Path) -> None:
    db = Database(tmp_path / "gallery.db")
    db.init_schema()
    folder = db.add_or_get_folder(str(tmp_path / "photos"))
    folder_id = int(folder["id"])

    r1 = _make_photo_record(folder_id, str(tmp_path / "p1.jpg"), "p1.jpg", "sha1")
    r2 = _make_photo_record(folder_id, str(tmp_path / "p2.jpg"), "p2.jpg", "sha2")

    ids = db.upsert_photos_batch([r1, r2])
    assert len(ids) == 2
    assert ids[0] != ids[1]

    # Attach faces to p1 so we can verify update resets them
    db.save_photo_faces(
        ids[0],
        [
            {
                "bbox_x1": 1.0,
                "bbox_y1": 2.0,
                "bbox_x2": 10.0,
                "bbox_y2": 20.0,
                "det_score": 0.99,
                "embedding": b"\x00" * 16,
            }
        ],
    )
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO photo_categories (photo_id, category_name, score) VALUES (?, ?, ?)",
            (ids[0], "nature", 0.9),
        )

    # Update p1 and insert p3 in a single batch
    r1_updated = _make_photo_record(
        folder_id, str(tmp_path / "p1.jpg"), "p1.jpg", "sha1_new", width=1024
    )
    r3 = _make_photo_record(folder_id, str(tmp_path / "p3.jpg"), "p3.jpg", "sha3")
    ids2 = db.upsert_photos_batch([r1_updated, r3])

    assert ids2[0] == ids[0]
    assert ids2[1] != ids[0] and ids2[1] != ids[1]

    conn = db.get_conn()
    p1_row = conn.execute("SELECT width, sha256 FROM photos WHERE id = ?", (ids[0],)).fetchone()
    assert p1_row["width"] == 1024
    assert p1_row["sha256"] == "sha1_new"
    assert conn.execute("SELECT COUNT(*) FROM faces WHERE photo_id = ?", (ids[0],)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM photo_categories WHERE photo_id = ?", (ids[0],)).fetchone()[0] == 0


def test_save_photo_faces_batch(tmp_path: Path) -> None:
    db = Database(tmp_path / "gallery.db")
    db.init_schema()
    folder = db.add_or_get_folder(str(tmp_path / "photos"))
    folder_id = int(folder["id"])

    ids = db.upsert_photos_batch(
        [
            _make_photo_record(folder_id, str(tmp_path / "a.jpg"), "a.jpg", "sa"),
            _make_photo_record(folder_id, str(tmp_path / "b.jpg"), "b.jpg", "sb"),
        ]
    )

    db.save_photo_faces_batch(
        [
            (
                ids[0],
                [
                    {
                        "bbox_x1": 0.0,
                        "bbox_y1": 0.0,
                        "bbox_x2": 50.0,
                        "bbox_y2": 50.0,
                        "det_score": 0.95,
                        "embedding": b"\x01" * 16,
                    }
                ],
            ),
            (ids[1], []),
        ]
    )

    conn = db.get_conn()
    assert conn.execute("SELECT COUNT(*) FROM faces WHERE photo_id = ?", (ids[0],)).fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM faces WHERE photo_id = ?", (ids[1],)).fetchone()[0] == 0
    for pid in ids:
        row = conn.execute("SELECT faces_processed FROM photos WHERE id = ?", (pid,)).fetchone()
        assert row["faces_processed"] == 1


def test_ingest_folder_batches_and_in_batch_sha256_reuse(tmp_path: Path) -> None:
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Create 25 distinct images + 1 exact duplicate of img_00.jpg (26 total > batch_size=24)
    for i in range(25):
        img = Image.new("RGB", (64, 64), color=(i * 9 % 255, (i * 17) % 255, 100))
        img.save(photos_dir / f"img_{i:02d}.jpg", format="JPEG")
    shutil.copy2(photos_dir / "img_00.jpg", photos_dir / "img_00_dup.jpg")

    db = Database(data_dir / "gallery.db")
    db.init_schema()
    folder = db.add_or_get_folder(str(photos_dir))
    cfg = IngestionConfig()

    summary = ingest_folder(db, folder, data_dir, cfg)
    assert summary.total_files == 26
    assert summary.new_photos == 26
    assert summary.errors == 0

    conn = db.get_conn()
    rows = conn.execute(
        "SELECT file_name, sha256, thumbnail_path FROM photos WHERE folder_id = ?",
        (folder["id"],),
    ).fetchall()
    assert len(rows) == 26
    by_name = {r["file_name"]: r for r in rows}
    assert by_name["img_00.jpg"]["sha256"] == by_name["img_00_dup.jpg"]["sha256"]
    assert by_name["img_00.jpg"]["thumbnail_path"] == by_name["img_00_dup.jpg"]["thumbnail_path"]

    # Re-ingest should skip all 26 unchanged files
    summary2 = ingest_folder(db, folder, data_dir, cfg)
    assert summary2.skipped_photos == 26
    assert summary2.new_photos == 0
