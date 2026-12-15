from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import IngestionConfig
from backend.db import Database

logger = logging.getLogger(__name__)

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


EXIF_IFD_TAG = 0x8769
GPS_IFD_TAG = 0x8825


@dataclass
class IngestSummary:
    total_files: int = 0
    new_photos: int = 0
    skipped_photos: int = 0
    removed_photos: int = 0
    errors: int = 0


class FolderOfflineError(FileNotFoundError):
    """Raised when an indexed folder path is temporarily unavailable or disconnected."""


def compute_sha256(file_path: Path, chunk_size: int = 1048576) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        if isinstance(val, tuple) and len(val) == 2:
            num, den = val
            if float(den) == 0.0:
                return None
            return float(num) / float(den)
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _parse_gps_coord(dms: Any, ref: Any) -> Optional[float]:
    if not dms or not isinstance(dms, (tuple, list)) or len(dms) != 3:
        return None
    deg = _to_float(dms[0])
    minutes = _to_float(dms[1])
    seconds = _to_float(dms[2])
    if deg is None or minutes is None or seconds is None:
        return None
    coord = deg + (minutes / 60.0) + (seconds / 3600.0)
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", errors="ignore")
    ref_str = str(ref or "").strip().upper()
    if ref_str in ("S", "W"):
        coord = -abs(coord)
    elif ref_str in ("N", "E"):
        coord = abs(coord)
    if not math.isfinite(coord):
        return None
    return coord


def _parse_exif_datetime(raw: Any) -> Optional[str]:
    if not raw:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    text = str(raw).replace("\x00", "").strip()
    if not text:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(text[:19], fmt)
            return dt.replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            continue
    return None


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    cleaned = str(val).replace("\x00", "").strip()
    return cleaned or None


def extract_exif_metadata(img: Image.Image) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "taken_at": None,
        "camera_make": None,
        "camera_model": None,
        "lens_model": None,
        "gps_lat": None,
        "gps_lon": None,
        "exif_details": {},
    }
    try:
        exif = img.getexif()
        if not exif:
            return result
    except Exception:
        return result

    result["camera_make"] = _clean_str(exif.get(271))
    result["camera_model"] = _clean_str(exif.get(272))

    exif_ifd: Dict[int, Any] = {}
    try:
        exif_ifd = dict(exif.get_ifd(EXIF_IFD_TAG))
    except Exception:
        exif_ifd = {}

    taken_raw = exif_ifd.get(36867) or exif_ifd.get(36868) or exif.get(306)
    result["taken_at"] = _parse_exif_datetime(taken_raw)
    result["lens_model"] = _clean_str(exif_ifd.get(42036))

    details: Dict[str, Any] = {}
    iso = exif_ifd.get(34855)
    if iso is not None:
        try:
            details["iso"] = int(iso[0] if isinstance(iso, (tuple, list)) else iso)
        except (TypeError, ValueError):
            pass

    f_num = _to_float(exif_ifd.get(33437))
    if f_num is not None:
        details["aperture"] = round(f_num, 2)

    exp = exif_ifd.get(33434)
    exp_float = _to_float(exp)
    if exp_float is not None and exp_float > 0:
        if exp_float < 1.0:
            details["exposure_time"] = f"1/{round(1.0 / exp_float)}"
        else:
            details["exposure_time"] = f"{round(exp_float, 2)}s"

    focal = _to_float(exif_ifd.get(37386))
    if focal is not None:
        details["focal_length_mm"] = round(focal, 1)

    flash = exif_ifd.get(37385)
    if flash is not None:
        try:
            details["flash_fired"] = bool(int(flash) & 1)
        except (TypeError, ValueError):
            pass

    result["exif_details"] = details

    try:
        gps_ifd = dict(exif.get_ifd(GPS_IFD_TAG))
    except Exception:
        gps_ifd = {}

    if gps_ifd:
        lat = _parse_gps_coord(gps_ifd.get(2), gps_ifd.get(1))
        lon = _parse_gps_coord(gps_ifd.get(4), gps_ifd.get(3))
        if lat is not None and lon is not None and (-90.0 <= lat <= 90.0) and (-180.0 <= lon <= 180.0):
            # Ignore placeholder 0,0 coordinates unless explicitly valid? Keep standard check.
            result["gps_lat"] = lat
            result["gps_lon"] = lon

    return result


def generate_webp_thumbnail(
    img: Image.Image,
    dest_path: Path,
    max_size: int = 300,
    quality: int = 82,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = img.copy()
    if thumb.mode not in ("RGB", "L"):
        thumb = thumb.convert("RGBA") if "A" in thumb.mode else thumb.convert("RGB")
        if thumb.mode == "RGBA":
            bg = Image.new("RGB", thumb.size, (18, 18, 22))
            bg.paste(thumb, mask=thumb.split()[3])
            thumb = bg
    elif thumb.mode == "L":
        thumb = thumb.convert("RGB")
    thumb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    tmp_path = dest_path.with_suffix(".tmp.webp")
    thumb.save(tmp_path, format="WEBP", quality=quality, method=4)
    os.replace(tmp_path, dest_path)


def collect_supported_files(folder_path: Path, extensions: List[str]) -> List[Path]:
    ext_set = {e.lower() for e in extensions}
    files: set[Path] = set()
    def on_walk_error(exc: OSError) -> None:
        raise exc

    for root, _, filenames in os.walk(folder_path, onerror=on_walk_error):
        for name in filenames:
            if Path(name).suffix.lower() in ext_set:
                candidate = Path(root) / name
                try:
                    resolved = candidate.resolve()
                    if resolved.is_relative_to(folder_path):
                        files.add(resolved)
                except (OSError, RuntimeError):
                    logger.warning("Ignoring unreadable path %s", candidate)
    return sorted(files)


def _process_image_for_ingest(
    path: Path,
    folder_id: int,
    thumbs_root: Path,
    cfg: IngestionConfig,
    existing_index: Dict[str, Dict[str, Any]],
) -> tuple[str, Dict[str, Any] | None, str]:
    """Hash, decode EXIF, and generate WebP thumbnail on a worker thread."""
    resolved_str = str(path.resolve())
    try:
        stat = path.stat()
        sha256 = compute_sha256(path, chunk_size=cfg.hash_chunk_bytes)
    except OSError as exc:
        logger.warning("Failed to read/hash %s: %s", path, exc)
        return ("read_error", None, path.name)

    existing = existing_index.get(resolved_str)
    if existing is not None and existing["sha256"] == sha256:
        thumb_rel = existing.get("thumbnail_path")
        if existing["ingest_status"] == "error":
            return ("skipped", None, path.name)
        if thumb_rel and (thumbs_root / thumb_rel).exists():
            return ("skipped", None, path.name)

    mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    try:
        with Image.open(path) as raw_img:
            raw_img.load()
            exif_meta = extract_exif_metadata(raw_img)
            oriented_img = ImageOps.exif_transpose(raw_img)
            oriented_img.load()
            width, height = oriented_img.size

            thumb_rel = f"{sha256[:2]}/{sha256}.webp"
            thumb_abs = thumbs_root / thumb_rel
            if not thumb_abs.exists():
                tmp_thumb = thumbs_root / f"{sha256[:2]}/{sha256}.{threading.get_ident()}.tmp.webp"
                generate_webp_thumbnail(
                    oriented_img,
                    tmp_thumb,
                    max_size=cfg.thumbnail_max_size,
                    quality=cfg.thumbnail_quality,
                )
                try:
                    tmp_thumb.replace(thumb_abs)
                except OSError:
                    if not thumb_abs.exists():
                        raise
                    tmp_thumb.unlink(missing_ok=True)

        effective_at = exif_meta["taken_at"] or mtime_iso
        return (
            "indexed",
            {
                "folder_id": folder_id,
                "file_path": resolved_str,
                "file_name": path.name,
                "file_size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": sha256,
                "width": int(width),
                "height": int(height),
                "taken_at": exif_meta["taken_at"],
                "effective_at": effective_at,
                "camera_make": exif_meta["camera_make"],
                "camera_model": exif_meta["camera_model"],
                "lens_model": exif_meta["lens_model"],
                "exif_json": json.dumps(exif_meta["exif_details"]),
                "gps_lat": exif_meta["gps_lat"],
                "gps_lon": exif_meta["gps_lon"],
                "thumbnail_path": thumb_rel,
                "clip_embedding": None,
                "faces_processed": 0,
                "clip_processed": 0,
                "ingest_status": "indexed",
                "error_message": None,
            },
            path.name,
        )
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError, ValueError, OverflowError) as exc:
        logger.warning("Ignoring corrupt/unsupported image %s: %s", path, exc)
        return (
            "image_error",
            {
                "folder_id": folder_id,
                "file_path": resolved_str,
                "file_name": path.name,
                "file_size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": sha256,
                "width": None,
                "height": None,
                "taken_at": None,
                "effective_at": mtime_iso,
                "camera_make": None,
                "camera_model": None,
                "lens_model": None,
                "exif_json": None,
                "gps_lat": None,
                "gps_lon": None,
                "thumbnail_path": None,
                "clip_embedding": None,
                "faces_processed": 1,
                "clip_processed": 1,
                "ingest_status": "error",
                "error_message": str(exc)[:300],
            },
            path.name,
        )


def ingest_folder(
    db: Database,
    folder: Dict[str, Any],
    data_dir: Path,
    cfg: IngestionConfig,
    progress_cb: Optional[Callable[[int, int, str, IngestSummary], None]] = None,
) -> IngestSummary:
    folder_id = int(folder["id"])
    folder_path = Path(folder["path"])
    thumbs_root = data_dir / "thumbnails"
    thumbs_root.mkdir(parents=True, exist_ok=True)

    summary = IngestSummary()
    if not folder_path.exists() or not folder_path.is_dir():
        db.set_folder_status(folder_id, "offline")
        raise FolderOfflineError(f"Folder offline or disconnected: {folder_path}")

    db.set_folder_status(folder_id, "scanning")
    try:
        files = collect_supported_files(folder_path, cfg.supported_extensions)
    except OSError:
        db.set_folder_status(folder_id, "error")
        raise
    summary.total_files = len(files)

    existing_index = db.get_folder_photo_index(folder_id)
    seen_paths: List[str] = [str(p.resolve()) for p in files]

    batch_size = 24
    pending_batch: List[Dict[str, Any]] = []
    in_batch_sha256: Dict[str, Dict[str, Any]] = {}

    def _flush_batch() -> None:
        if not pending_batch:
            return
        db.upsert_photos_batch(pending_batch)
        pending_batch.clear()
        in_batch_sha256.clear()

    max_workers = min(8, max(4, (os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _process_image_for_ingest,
                path,
                folder_id,
                thumbs_root,
                cfg,
                existing_index,
            )
            for path in files
        ]
        for idx, future in enumerate(as_completed(futures), start=1):
            status, payload, file_name = future.result()
            if status == "read_error":
                summary.errors += 1
                msg = f"Skipped unreadable file {file_name}"
            elif status == "skipped":
                summary.skipped_photos += 1
                msg = f"Skipped unchanged {file_name}"
            elif status == "image_error":
                assert payload is not None
                pending_batch.append(payload)
                summary.errors += 1
                msg = f"Ignored unsupported {file_name}"
            else:
                assert payload is not None
                sha = payload["sha256"]
                reusable = in_batch_sha256.get(sha)
                if reusable is None:
                    reusable = db.find_reusable_photo_by_sha256(sha)
                if (
                    reusable is not None
                    and reusable.get("thumbnail_path")
                    and (thumbs_root / reusable["thumbnail_path"]).exists()
                ):
                    payload.update(
                        {
                            "width": reusable["width"],
                            "height": reusable["height"],
                            "taken_at": reusable["taken_at"],
                            "effective_at": reusable["taken_at"] or payload["effective_at"],
                            "camera_make": reusable["camera_make"],
                            "camera_model": reusable["camera_model"],
                            "lens_model": reusable["lens_model"],
                            "exif_json": reusable["exif_json"],
                            "gps_lat": reusable["gps_lat"],
                            "gps_lon": reusable["gps_lon"],
                            "thumbnail_path": reusable["thumbnail_path"],
                            "clip_embedding": reusable["clip_embedding"],
                            "clip_processed": reusable["clip_processed"],
                        }
                    )
                else:
                    in_batch_sha256[sha] = payload
                pending_batch.append(payload)
                summary.new_photos += 1
                msg = f"Indexed {file_name}"

            if len(pending_batch) >= batch_size:
                _flush_batch()

            if progress_cb:
                progress_cb(idx, summary.total_files, msg, summary)

    _flush_batch()

    summary.removed_photos = db.remove_missing_photos_in_folder(folder_id, seen_paths)
    db.set_folder_status(
        folder_id,
        "idle",
        scanned_at=datetime.now(timezone.utc).isoformat(),
    )
    return summary
