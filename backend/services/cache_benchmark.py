"""Controlled real-model benchmark for V2.5 persistent caches & incremental indexing."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import tracemalloc

from PIL import Image, ImageDraw, ImageEnhance

from backend.config import AppConfig
from backend.db import Database
from backend.ingest import ingest_folder
from backend.pipelines.faces import run_face_pipeline
from backend.pipelines.scenes import run_scene_pipeline
from backend.services.cache_store import PersistentCacheStore
from backend.stacks import rebuild


def _build_fixture(folder: Path) -> dict[str, Path]:
    import insightface

    sample_dir = Path(insightface.__file__).resolve().parent / "data" / "images"
    files: dict[str, Path] = {}

    t1 = sample_dir / "t1.jpg"
    th = sample_dir / "Tom_Hanks_54745.png"
    m1 = sample_dir / "mask_black.jpg"

    if t1.is_file():
        dst = folder / "01_group.jpg"
        shutil.copy2(t1, dst)
        files["group"] = dst

        # Near-duplicate bright variant
        with Image.open(t1) as im:
            rgb = im.convert("RGB")
            bright = ImageEnhance.Brightness(rgb).enhance(1.06)
            dst_var = folder / "02_group_bright.jpg"
            bright.save(dst_var, format="JPEG", quality=92)
            files["group_bright"] = dst_var

    if th.is_file():
        # Pad Tom_Hanks slightly so SCRFD detects cleanly at default scale
        with Image.open(th) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            canvas = Image.new("RGB", (w * 2, h * 2), (28, 32, 40))
            canvas.paste(rgb, (w // 2, h // 2))
            dst_th = folder / "03_portrait.jpg"
            canvas.save(dst_th, format="JPEG", quality=92)
            files["portrait"] = dst_th

    if m1.is_file():
        dst_m = folder / "04_mask.jpg"
        shutil.copy2(m1, dst_m)
        files["mask"] = dst_m

    # Add 4 deterministic textured synthetic frames (representing outdoor/burst shots)
    for idx in range(4):
        im = Image.new("RGB", (480, 360), (20 + idx * 35, 70 + idx * 20, 120 - idx * 15))
        draw = ImageDraw.Draw(im)
        for j in range(28):
            x = (j * 41 + idx * 17) % 440
            y = (j * 29 + idx * 23) % 320
            draw.rectangle([x, y, x + 36, y + 28], fill=((j * 37) % 255, (j * 59 + idx * 40) % 255, (j * 83) % 255))
        exif = Image.Exif()
        exif[36867] = f"2025:06:15 10:00:{idx * 2:02d}"
        out_p = folder / f"0{5 + idx}_scene_{idx}.jpg"
        im.save(out_p, format="JPEG", exif=exif, quality=92)
        files[f"scene_{idx}"] = out_p

    return files


def _run_cycle(data_dir: Path, models_dir: Path, folder_path: Path, cfg: AppConfig) -> dict[str, object]:
    db = Database(data_dir / "gallery.db")
    try:
        folder_row = db.add_or_get_folder(str(folder_path.resolve()))
        t0 = time.perf_counter()
        ingest_summary = ingest_folder(db, folder_row, data_dir, cfg.ingestion)
        t_ingest = time.perf_counter() - t0

        grp_metrics: dict[str, int] = {}
        t1 = time.perf_counter()
        full_grouping = rebuild(db, data_dir, False, lambda _m: None, metrics_out=grp_metrics)
        t_group = time.perf_counter() - t1

        t2 = time.perf_counter()
        face_res = run_face_pipeline(db, data_dir, models_dir, cfg.faces, cfg.hardware)
        t_faces = time.perf_counter() - t2

        t3 = time.perf_counter()
        scene_res = run_scene_pipeline(db, data_dir, models_dir, cfg.scenes, cfg.hardware)
        t_scenes = time.perf_counter() - t3

        cache = PersistentCacheStore(data_dir)
        try:
            cache_stats = cache.get_stats()
        finally:
            cache.close()

        return {
            "total_sec": round(t_ingest + t_group + t_faces + t_scenes, 4),
            "ingest_sec": round(t_ingest, 4),
            "grouping_sec": round(t_group, 4),
            "faces_sec": round(t_faces, 4),
            "scenes_sec": round(t_scenes, 4),
            "new_photos": ingest_summary.new_photos,
            "skipped_photos": ingest_summary.skipped_photos,
            "removed_photos": ingest_summary.removed_photos,
            "full_grouping_models": bool(full_grouping),
            "grouping_metrics": grp_metrics,
            "face_metrics": face_res,
            "scene_metrics": scene_res,
            "cache_disk_bytes": cache_stats["disk_bytes"],
            "cache_entries": cache_stats["entries"],
        }
    finally:
        db.close()


def run_benchmark() -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("GALLERY_GROUPING_WEIGHTS", str(repo_root / "data" / "grouping" / "weights"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    models_dir = Path(os.environ.get("GALLERY_MODELS_DIR", repo_root / "data" / "models"))

    cfg = AppConfig()
    cfg.hardware.prefer_gpu = False
    cfg.ingestion.watcher_enabled = False

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        photos_dir = root / "fixture_photos"
        photos_dir.mkdir()
        data_dir = root / "catalog"
        files = _build_fixture(photos_dir)

        fixture_bytes = sum(p.stat().st_size for p in photos_dir.iterdir() if p.is_file())
        tracemalloc.start()

        cold = _run_cycle(data_dir, models_dir, photos_dir, cfg)
        warm = _run_cycle(data_dir, models_dir, photos_dir, cfg)

        # +1 new photo
        extra = Image.new("RGB", (480, 360), (190, 80, 50))
        d = ImageDraw.Draw(extra)
        d.ellipse([120, 80, 360, 280], fill=(40, 180, 210))
        extra_p = photos_dir / "09_added.jpg"
        extra.save(extra_p, format="JPEG", quality=92)
        add_one = _run_cycle(data_dir, models_dir, photos_dir, cfg)

        # Edit 1 photo in-place
        if "scene_0" in files:
            with Image.open(files["scene_0"]) as im:
                ImageEnhance.Brightness(im.convert("RGB")).enhance(1.25).save(
                    files["scene_0"], format="JPEG", quality=92
                )
        edit_one = _run_cycle(data_dir, models_dir, photos_dir, cfg)

        # Remove 1 photo
        extra_p.unlink()
        remove_one = _run_cycle(data_dir, models_dir, photos_dir, cfg)

        # Restart simulation (brand new Database + PersistentCacheStore connections on same data_dir)
        after_restart = _run_cycle(data_dir, models_dir, photos_dir, cfg)

        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return {
            "device": "CPU",
            "fixture_photo_count": len(files),
            "fixture_total_bytes": int(fixture_bytes),
            "peak_traced_memory_bytes": int(peak_mem),
            "stages": {
                "cold": cold,
                "warm_unchanged": warm,
                "add_1_photo": add_one,
                "edit_1_photo": edit_one,
                "remove_1_photo": remove_one,
                "after_restart": after_restart,
            },
        }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
