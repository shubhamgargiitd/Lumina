"""Generate and cache face crops independently of People edits and merging."""

import logging
import os
from pathlib import Path
import threading
from typing import Optional, Tuple

from PIL import Image, ImageOps

from backend.db import Database

logger = logging.getLogger(__name__)

AVATAR_SIZE_PX = 256
AVATAR_PADDING = 0.25
FACE_CROP_SIZE_PX = 160


def _crop_face_to_webp(
    photo_path: Path,
    bbox_norm: Tuple[float, float, float, float],
    dest_path: Path,
    avatar_size_px: int = AVATAR_SIZE_PX,
    padding: float = AVATAR_PADDING,
) -> bool:
    try:
        with Image.open(photo_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            w, h = img.size
            x1 = bbox_norm[0] * w
            y1 = bbox_norm[1] * h
            x2 = bbox_norm[2] * w
            y2 = bbox_norm[3] * h

            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            side = max(bw, bh) * (1.0 + 2.0 * padding)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            left = max(0, int(round(cx - side / 2.0)))
            top = max(0, int(round(cy - side / 2.0)))
            right = min(w, int(round(cx + side / 2.0)))
            bottom = min(h, int(round(cy + side / 2.0)))

            if right <= left or bottom <= top:
                return False

            cropped = img.crop((left, top, right, bottom))
            resized = cropped.resize((avatar_size_px, avatar_size_px), Image.Resampling.LANCZOS)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_path.with_name(f"{dest_path.stem}.{threading.get_ident()}.tmp.webp")
            resized.save(tmp_path, format="WEBP", quality=88, method=6)
            os.replace(tmp_path, dest_path)
            return True
    except Exception as exc:
        logger.warning("Failed to crop face avatar from %s: %s", photo_path, exc)
        return False


def get_or_create_face_crop(db: Database, data_dir: Path, face_id: int) -> Optional[Path]:
    """Return a cached WebP crop for a detected face, generating it on demand."""
    row = db.get_conn().execute(
        """
        SELECT f.id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
               p.file_path, p.thumbnail_path, fld.path AS folder_path
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        JOIN folders fld ON fld.id = p.folder_id
        WHERE f.id = ? AND p.ingest_status = 'indexed'
        """,
        (face_id,),
    ).fetchone()
    if row is None:
        return None

    crops_dir = data_dir / "face_crops"
    dest_path = crops_dir / f"face_{face_id}.webp"
    if dest_path.is_file():
        return dest_path

    bbox = (
        float(row["bbox_x1"]),
        float(row["bbox_y1"]),
        float(row["bbox_x2"]),
        float(row["bbox_y2"]),
    )

    src_candidate = Path(row["file_path"])
    folder_root = Path(row["folder_path"])
    try:
        resolved = src_candidate.resolve(strict=True)
        if resolved.is_relative_to(folder_root) and resolved.is_file():
            if _crop_face_to_webp(resolved, bbox, dest_path, avatar_size_px=FACE_CROP_SIZE_PX, padding=0.22):
                return dest_path
    except (OSError, RuntimeError, ValueError):
        pass

    if row["thumbnail_path"]:
        thumb_path = data_dir / "thumbnails" / row["thumbnail_path"]
        if thumb_path.is_file():
            if _crop_face_to_webp(thumb_path, bbox, dest_path, avatar_size_px=FACE_CROP_SIZE_PX, padding=0.22):
                return dest_path
    return None
