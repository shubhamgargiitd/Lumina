from __future__ import annotations

import hashlib
import io
import logging
import mimetypes
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageOps

from backend.services.people_ops import get_or_create_face_crop

logger = logging.getLogger(__name__)

BROWSER_UNSUPPORTED_EXTS = {".heic", ".heif", ".tif", ".tiff"}
PREVIEW_CACHE_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB
PREVIEW_CACHE_MAX_FILES = 200
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

router = APIRouter(prefix="/api/media", tags=["media"])


def _immutable_cache_headers(v: Optional[str], expected: Optional[str]) -> Dict[str, str]:
    if v and expected and v == expected:
        return {"Cache-Control": "public, max-age=31536000, immutable"}
    return {"Cache-Control": "no-cache"}


def _stat_version_token(path: Path) -> Optional[str]:
    try:
        st = path.stat()
    except OSError:
        return None
    return f"{int(st.st_size):x}-{int(st.st_mtime_ns):x}"


def _prune_preview_cache(
    cache_dir: Path,
    max_bytes: int = PREVIEW_CACHE_MAX_BYTES,
    max_files: int = PREVIEW_CACHE_MAX_FILES,
    *,
    keep_path: Optional[Path] = None,
) -> None:
    entries: list[tuple[int, int, Path]] = []
    total_bytes = 0
    try:
        for entry in cache_dir.iterdir():
            if not entry.is_file() or entry.suffix.lower() != ".jpg":
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            sz = int(st.st_size)
            total_bytes += sz
            entries.append((int(st.st_mtime_ns), sz, entry))
    except OSError:
        return

    count = len(entries)
    if total_bytes <= max_bytes and count <= max_files:
        return

    entries.sort(key=lambda item: item[0])
    keep_resolved = keep_path.resolve() if keep_path is not None else None
    for _, sz, entry in entries:
        if total_bytes <= max_bytes and count <= max_files:
            break
        if keep_resolved is not None:
            try:
                if entry.resolve() == keep_resolved:
                    continue
            except OSError:
                pass
        try:
            entry.unlink(missing_ok=True)
            total_bytes = max(0, total_bytes - sz)
            count = max(0, count - 1)
        except OSError:
            continue


def _contained_file(root: Path, candidate: Path) -> Path | None:
    try:
        path = candidate.resolve(strict=True)
        if path.is_relative_to(root) and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    return None


@router.get("/thumb/{photo_id}")
def get_thumbnail(
    photo_id: int,
    request: Request,
    v: Optional[str] = Query(default=None),
) -> FileResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    media = db.get_photo_media_paths(photo_id)
    if media is None or not media.get("thumbnail_path"):
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    root = data_dir / "thumbnails"
    thumb_path = _contained_file(root, root / media["thumbnail_path"])
    if thumb_path is None:
        raise HTTPException(status_code=404, detail="Thumbnail file missing")
    sha = str(media.get("sha256") or "")
    expected_v = sha[:8] if len(sha) >= 8 else (sha or None)
    return FileResponse(
        thumb_path,
        media_type="image/webp",
        headers=_immutable_cache_headers(v, expected_v),
    )


@router.get("/avatar/{person_id}")
def get_avatar(
    person_id: int,
    request: Request,
    v: Optional[str] = Query(default=None),
) -> FileResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    avatar_rel = db.get_person_avatar_path(person_id)
    if not avatar_rel:
        raise HTTPException(status_code=404, detail="Avatar not found")
    root = data_dir / "avatars"
    avatar_path = _contained_file(root, root / avatar_rel)
    if avatar_path is None:
        raise HTTPException(status_code=404, detail="Avatar file missing")
    expected_v = _stat_version_token(avatar_path) if v else None
    return FileResponse(
        avatar_path,
        media_type="image/webp",
        headers=_immutable_cache_headers(v, expected_v),
    )


@router.get("/face/{face_id}")
def get_face_crop(
    face_id: int,
    request: Request,
    v: Optional[str] = Query(default=None),
) -> FileResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    crop_path = get_or_create_face_crop(db, data_dir, face_id)
    if crop_path is None:
        raise HTTPException(status_code=404, detail="Face crop not found")
    root = data_dir / "face_crops"
    contained = _contained_file(root, crop_path)
    if contained is None:
        raise HTTPException(status_code=404, detail="Face crop missing")
    expected_v = _stat_version_token(contained) if v else None
    return FileResponse(
        contained,
        media_type="image/webp",
        headers=_immutable_cache_headers(v, expected_v),
    )


@router.get("/full/{photo_id}")
def get_full_photo(photo_id: int, request: Request):
    db = request.app.state.db
    preview_cache_dir = Path(request.app.state.preview_cache_dir)
    preview_cache_lock = request.app.state.preview_cache_lock
    media = db.get_photo_media_paths(photo_id)
    if media is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    file_path = _contained_file(Path(media["folder_path"]), Path(media["file_path"]))
    if file_path is None:
        raise HTTPException(status_code=404, detail="Photo file missing on disk")

    if file_path.suffix.lower() in BROWSER_UNSUPPORTED_EXTS:
        try:
            st = file_path.stat()
        except OSError as exc:
            raise HTTPException(status_code=404, detail="Photo file missing on disk") from exc

        raw_sha = str(media.get("sha256") or "")
        safe_sha = (
            raw_sha.lower()
            if raw_sha and all(ch in _HEX_CHARS for ch in raw_sha)
            else hashlib.sha256(str(file_path).encode("utf-8")).hexdigest()
        )
        cache_name = f"{safe_sha}_{int(st.st_size)}_{int(st.st_mtime_ns)}.jpg"
        cache_path = preview_cache_dir / cache_name

        with preview_cache_lock:
            if cache_path.is_file():
                contained_preview = _contained_file(preview_cache_dir.resolve(), cache_path)
                if contained_preview is not None:
                    try:
                        os.utime(contained_preview, None)
                    except OSError:
                        pass
                    return FileResponse(
                        contained_preview,
                        media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache"},
                    )

        try:
            with Image.open(file_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=92)
                jpeg_bytes = buf.getvalue()
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Photo could not be decoded") from exc

        saved_preview: Optional[Path] = None
        with preview_cache_lock:
            temp_path: Optional[Path] = None
            try:
                preview_cache_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=preview_cache_dir, suffix=".tmp", delete=False
                ) as fh:
                    temp_path = Path(fh.name)
                    fh.write(jpeg_bytes)
                os.replace(temp_path, cache_path)
                temp_path = None
                for old_entry in preview_cache_dir.glob(f"{safe_sha}_*.jpg"):
                    if old_entry.name != cache_name:
                        try:
                            old_entry.unlink(missing_ok=True)
                        except OSError:
                            pass
                _prune_preview_cache(preview_cache_dir, keep_path=cache_path)
                saved_preview = cache_path
            except OSError as exc:
                logger.warning("Could not persist preview cache for %s: %s", safe_sha[:12], exc)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

        if saved_preview is not None and saved_preview.is_file():
            return FileResponse(
                saved_preview,
                media_type="image/jpeg",
                headers={"Cache-Control": "no-cache"},
            )
        return StreamingResponse(
            io.BytesIO(jpeg_bytes),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache"},
        )

    mime, _ = mimetypes.guess_type(str(file_path))
    return FileResponse(
        file_path,
        media_type=mime or "application/octet-stream",
        headers={"Cache-Control": "no-cache"},
    )
