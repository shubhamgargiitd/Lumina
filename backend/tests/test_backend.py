from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Tuple

import insightface
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from PIL.TiffImagePlugin import IFDRational

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, vector_to_blob
from backend.ingest import ingest_folder
from backend.pipelines.faces import run_face_pipeline
from backend.pipelines.locations import run_location_pipeline


SHARED_MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"


def _deg_to_dms_rational(deg: float) -> Tuple[IFDRational, IFDRational, IFDRational]:
    d = int(abs(deg))
    rem = (abs(deg) - d) * 60.0
    m = int(rem)
    s = int(round((rem - m) * 60.0 * 100.0))
    return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(s, 100))


def _write_jpeg(
    path: Path,
    color: Tuple[int, int, int],
    size: Tuple[int, int] = (640, 480),
    taken_dt: datetime | None = None,
    gps: Tuple[float, float] | None = None,
    pattern: str = "solid",
) -> None:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    if pattern == "beach":
        draw.rectangle([0, 0, size[0], size[1] // 2], fill=(120, 190, 245))
        draw.rectangle([0, size[1] // 2, size[0], int(size[1] * 0.72)], fill=(25, 110, 175))
        draw.rectangle([0, int(size[1] * 0.72), size[0], size[1]], fill=(228, 205, 155))
        draw.ellipse([size[0] - 120, 30, size[0] - 40, 110], fill=(255, 230, 120))
    elif pattern == "mountain":
        draw.rectangle([0, 0, size[0], size[1]], fill=(160, 205, 235))
        draw.polygon([(40, size[1]), (220, 140), (420, size[1])], fill=(70, 95, 80))
        draw.polygon([(220, size[1]), (440, 110), (620, size[1])], fill=(55, 80, 65))
    elif pattern == "city":
        draw.rectangle([0, 0, size[0], size[1]], fill=(30, 35, 55))
        for bx in range(30, size[0] - 60, 95):
            draw.rectangle([bx, 120, bx + 70, size[1]], fill=(85, 95, 115))
            for wy in range(145, size[1] - 30, 35):
                draw.rectangle([bx + 12, wy, bx + 28, wy + 18], fill=(240, 220, 130))
                draw.rectangle([bx + 42, wy, bx + 58, wy + 18], fill=(240, 220, 130))
    elif pattern == "doc":
        draw.rectangle([0, 0, size[0], size[1]], fill=(248, 248, 244))
        for ly in range(45, size[1] - 40, 26):
            draw.rectangle([50, ly, size[0] - 70, ly + 8], fill=(40, 40, 45))

    exif = Image.Exif()
    if taken_dt is not None:
        exif[306] = taken_dt.strftime("%Y:%m:%d %H:%M:%S")
        exif[271] = "TestCam"
        exif[272] = "Gallery-1"
    if gps is not None:
        lat, lon = gps
        exif[0x8825] = {
            1: "N" if lat >= 0 else "S",
            2: _deg_to_dms_rational(lat),
            3: "E" if lon >= 0 else "W",
            4: _deg_to_dms_rational(lon),
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=90, exif=exif.tobytes())


def test_ingest_skip_corrupt_and_thumbnails(tmp_path: Path) -> None:
    photo_dir = tmp_path / "photos"
    data_dir = tmp_path / "data"
    photo_dir.mkdir()

    t0 = datetime(2024, 10, 10, 9, 0, 0, tzinfo=timezone.utc)
    _write_jpeg(photo_dir / "img1.jpg", (200, 100, 50), size=(1200, 800), taken_dt=t0, gps=(35.6762, 139.6503))
    _write_jpeg(photo_dir / "img2_no_exif.jpg", (50, 150, 200), size=(800, 1000))
    # Corrupt image should be ignored without crashing
    (photo_dir / "corrupt.jpg").write_bytes(b"not a valid jpeg payload")

    db = Database(data_dir / "gallery.db")
    cfg = AppConfig()
    folder = db.add_or_get_folder(str(photo_dir))

    # Check WAL mode enabled
    wal_mode = db.get_conn().execute("PRAGMA journal_mode;").fetchone()[0]
    assert wal_mode.lower() == "wal"

    first = ingest_folder(db, folder, data_dir, cfg.ingestion)
    assert first.total_files == 3
    assert first.new_photos == 2
    assert first.errors == 1

    # Verify 300px WebP thumbnail created
    rows, total = db.query_photos()
    assert total == 2
    for item in rows:
        detail = db.get_photo_detail(item["id"])
        assert detail is not None
        thumb_abs = data_dir / "thumbnails" / detail["thumbnail_path"]
        assert thumb_abs.exists()
        with Image.open(thumb_abs) as th:
            assert th.format == "WEBP"
            assert max(th.size) <= 300

    # Second scan skips all unchanged files by SHA-256
    second = ingest_folder(db, folder, data_dir, cfg.ingestion)
    assert second.new_photos == 0
    assert second.skipped_photos == 3
    db.close()


def test_location_clustering_48h_trip_split(tmp_path: Path) -> None:
    photo_dir = tmp_path / "gps_photos"
    data_dir = tmp_path / "data"
    photo_dir.mkdir()

    base = datetime(2024, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
    # Trip A: Tokyo May 1 (3 photos within 6 hours)
    for i in range(3):
        _write_jpeg(
            photo_dir / f"tokyo_a_{i}.jpg",
            (100, 120, 140),
            taken_dt=base + timedelta(hours=i * 2),
            gps=(35.6762 + i * 0.001, 139.6503 + i * 0.001),
        )
    # Trip B: Same Tokyo area 72h later (>48h gap -> distinct trip!)
    for i in range(3):
        _write_jpeg(
            photo_dir / f"tokyo_b_{i}.jpg",
            (140, 120, 100),
            taken_dt=base + timedelta(hours=72 + i * 2),
            gps=(35.6770 + i * 0.001, 139.6510 + i * 0.001),
        )
    # Trip C: Paris
    for i in range(2):
        _write_jpeg(
            photo_dir / f"paris_{i}.jpg",
            (90, 160, 120),
            taken_dt=base + timedelta(days=30, hours=i),
            gps=(48.8566 + i * 0.001, 2.3522 + i * 0.001),
        )

    db = Database(data_dir / "gallery.db")
    cfg = AppConfig()
    folder = db.add_or_get_folder(str(photo_dir))
    ingest_folder(db, folder, data_dir, cfg.ingestion)

    res = run_location_pipeline(db, cfg.locations)
    assert res["gps_photos"] == 8
    assert res["trips"] == 3

    trips = db.list_trips()
    assert len(trips) == 3
    tokyo_trips = [t for t in trips if "Tokyo" in t["name"] or t["country_code"] == "JP"]
    paris_trips = [t for t in trips if "Paris" in t["name"] or t["country_code"] == "FR"]
    assert len(tokyo_trips) == 2
    assert len(paris_trips) == 1
    db.close()


def test_face_dbscan_clustering_and_avatar_preserve_name(tmp_path: Path) -> None:
    photo_dir = tmp_path / "face_photos"
    data_dir = tmp_path / "data"
    photo_dir.mkdir()

    for i in range(4):
        _write_jpeg(photo_dir / f"p_{i}.jpg", (180, 160, 150))

    db = Database(data_dir / "gallery.db")
    cfg = AppConfig()
    folder = db.add_or_get_folder(str(photo_dir))
    ingest_folder(db, folder, data_dir, cfg.ingestion)

    rows, _ = db.query_photos(sort="date_asc")
    assert len(rows) == 4

    rng = np.random.default_rng(42)
    vec_a = rng.normal(size=512).astype(np.float32)
    vec_b = rng.normal(size=512).astype(np.float32)

    # Inject deterministic face embeddings across 4 photos (2 people, 2 detections each)
    for idx, row in enumerate(rows):
        base_vec = vec_a if idx < 2 else vec_b
        noisy = base_vec + rng.normal(scale=0.02, size=512).astype(np.float32)
        db.save_photo_faces(
            row["id"],
            [
                {
                    "bbox_x1": 0.25,
                    "bbox_y1": 0.2,
                    "bbox_x2": 0.65,
                    "bbox_y2": 0.7,
                    "det_score": 0.95,
                    "embedding": vector_to_blob(noisy),
                }
            ],
        )

    res = run_face_pipeline(db, data_dir, data_dir / "models", cfg.faces, cfg.hardware)
    assert res["people_clusters"] == 2

    people, unassigned = db.list_people()
    assert len(people) == 2
    assert unassigned == 0
    for p in people:
        assert p["avatar_path"] is not None
        assert (data_dir / "avatars" / p["avatar_path"]).exists()

    # Rename Person 1 and re-run clustering -> name must survive!
    first_id = people[0]["id"]
    db.rename_person(first_id, "Alice")
    run_face_pipeline(db, data_dir, data_dir / "models", cfg.faces, cfg.hardware)
    people_after, _ = db.list_people()
    assert any(p["name"] == "Alice" and p["is_user_named"] == 1 for p in people_after)
    db.close()


def test_full_e2e_real_faces_trips_scenes_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GALLERY_MODELS_DIR", str(SHARED_MODELS_DIR))
    photo_dir = tmp_path / "gallery_sample"
    data_dir = tmp_path / "data"
    photo_dir.mkdir()

    # Copy/crop real face images from insightface's bundled assets so buffalo_s detects real people across multiple photos
    insight_imgs = Path(insightface.__file__).parent / "data" / "images"
    t1_img = Image.open(insight_imgs / "t1.jpg").convert("RGB")
    tw, th = t1_img.size
    t1_img.save(photo_dir / "group_full.jpg", format="JPEG", quality=92)
    t1_img.crop((0, 0, int(tw * 0.6), th)).save(photo_dir / "group_left.jpg", format="JPEG", quality=92)
    t1_img.crop((int(tw * 0.35), 0, tw, th)).save(photo_dir / "group_right.jpg", format="JPEG", quality=92)

    tom_img = Image.open(insight_imgs / "Tom_Hanks_54745.png").convert("RGB")
    tom_img.save(photo_dir / "portrait_1.png", format="PNG")
    tom_img.resize((int(tom_img.width * 0.9), int(tom_img.height * 0.9))).save(
        photo_dir / "portrait_2.jpg", format="JPEG", quality=92
    )

    # Create 22 varied scene/GPS photos across 4 visual patterns (27 total photos + 1 corrupt)
    base = datetime(2024, 8, 1, 12, 0, 0, tzinfo=timezone.utc)
    for i in range(6):
        _write_jpeg(
            photo_dir / f"beach_{i}.jpg",
            (20, 20, 20),
            taken_dt=base + timedelta(hours=i),
            gps=(25.7617, -80.1918),
            pattern="beach",
        )
    for i in range(6):
        _write_jpeg(
            photo_dir / f"mountain_{i}.jpg",
            (20, 20, 20),
            taken_dt=base + timedelta(days=5, hours=i),
            gps=(46.5775, 7.9052),
            pattern="mountain",
        )
    for i in range(5):
        _write_jpeg(
            photo_dir / f"city_{i}.jpg",
            (20, 20, 20),
            taken_dt=base + timedelta(days=10, hours=i),
            pattern="city",
        )
    for i in range(5):
        _write_jpeg(
            photo_dir / f"doc_{i}.jpg",
            (20, 20, 20),
            taken_dt=base + timedelta(days=15, hours=i),
            pattern="doc",
        )
    # 1 corrupt file
    (photo_dir / "broken.jpg").write_bytes(b"\xff\xd8broken")

    cfg = AppConfig()
    cfg.hardware.prefer_gpu = True
    cfg.scenes.hdbscan_min_cluster_size = 4
    cfg.scenes.hdbscan_min_samples = 2

    app = create_app(cfg, data_dir)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        add_res = client.post("/api/folders", json={"path": str(photo_dir), "trigger_scan": True})
        assert add_res.status_code == 200
        folder_id = add_res.json()["folder"]["id"]
        job_id = add_res.json()["job_id"]
        assert job_id is not None

        # TestClient buffers responses until EOF. Consume the live SSE iterator
        # directly because the gallery keeps this connection open across jobs.
        async def wait_job(expected):
            endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/events/progress")
            request = AsyncMock()
            request.is_disconnected.return_value = False
            response = await endpoint(request)
            try:
                async with asyncio.timeout(240):
                    async for line in response.body_iterator:
                        if line.startswith("data: "):
                            evt = json.loads(line[6:])
                            if evt["job_id"] == expected and evt["state"] in ("complete", "error"):
                                return evt
            finally:
                await response.body_iterator.aclose()

        complete_evt = client.portal.call(wait_job, job_id)

        assert complete_evt is not None
        assert complete_evt["state"] == "complete", complete_evt
        assert complete_evt["stats"]["new_photos"] == 27
        assert complete_evt["stats"]["errors"] == 1

        stats = client.get("/api/stats").json()
        assert stats["total_photos"] == 27
        assert stats["total_people"] >= 2
        assert stats["total_trips"] == 2
        assert stats["total_themes"] >= 1

        # Verify People endpoint + avatar serving + rename
        people_res = client.get("/api/people").json()
        assert len(people_res["items"]) >= 2
        first_person = people_res["items"][0]
        if first_person["avatar_url"]:
            av_res = client.get(first_person["avatar_url"])
            assert av_res.status_code == 200
            assert av_res.headers["content-type"] == "image/webp"

        rename_res = client.patch(f"/api/people/{first_person['id']}", json={"name": "Sample Person"})
        assert rename_res.status_code == 200
        assert rename_res.json()["name"] == "Sample Person"

        # Verify Categories + HDBSCAN themes
        cat_res = client.get("/api/categories").json()
        assert len(cat_res["themes"]) >= 1

        # Verify paginated photos + thumbnail + full image + detail
        photos_res = client.get("/api/photos?offset=0&limit=10").json()
        assert photos_res["total"] == 27
        assert len(photos_res["items"]) == 10

        first_id = photos_res["items"][0]["id"]
        thumb_res = client.get(f"/api/media/thumb/{first_id}")
        assert thumb_res.status_code == 200
        assert thumb_res.headers["content-type"] == "image/webp"

        full_res = client.get(f"/api/media/full/{first_id}")
        assert full_res.status_code == 200

        detail_res = client.get(f"/api/photos/{first_id}")
        assert detail_res.status_code == 200
        assert detail_res.json()["sha256"]

        # Re-scan unchanged folder -> all 28 files (27 + 1 corrupt) skipped via SHA-256
        rescan_res = client.post(f"/api/folders/{folder_id}/rescan")
        assert rescan_res.status_code == 200
        rescan_job = rescan_res.json()["job_id"]
        evt = client.portal.call(wait_job, rescan_job)
        assert evt["state"] == "complete", evt
        assert evt["stats"]["new_photos"] == 0
        assert evt["stats"]["skipped_photos"] == 28
