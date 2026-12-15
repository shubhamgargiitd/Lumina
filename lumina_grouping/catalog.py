"""Read-only catalog. File identities bind a relative path to its original bytes."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from hashlib import file_digest, sha256
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".jfif",
    ".png",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
    ".avif",
    ".heic",
    ".heif",
}


@dataclass(frozen=True)
class Photo:
    id: str
    path: str
    sha256: str
    captured: datetime | None = None
    trip: str | None = None
    error: str | None = None


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _timestamp(image: Image.Image) -> datetime | None:
    """Only use capture metadata. Keep local civil date and any UTC offset."""
    exif = image.getexif()
    tags = exif.get_ifd(34665) if 34665 in exif else {}
    for date, fraction, zone in [(36867, 37521, 36881), (36868, 37522, 36882)]:

        def field(key: int) -> str:
            return str(tags.get(key, exif.get(key, ""))).strip(" \x00")

        raw = field(date)
        if not raw:
            continue
        try:
            result = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
            sub = field(fraction)
            if sub.isdigit():
                result = result.replace(microsecond=int(sub[:6].ljust(6, "0")))
            offset = field(zone)
            if offset:
                if not re.fullmatch(r"[+-]\d{2}:[0-5]\d", offset):
                    return None
                result = datetime.fromisoformat(result.isoformat() + offset)
            return result
        except ValueError:
            return None
    return None


def read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _fail(exc: OSError) -> None:
    raise exc


def scan(root: Path, trips: Mapping[str, str] | None = None) -> list[Photo]:
    """Fail on I/O errors. Undecodable files still participate in binary grouping."""
    trips = {} if trips is None else trips
    if not isinstance(trips, Mapping) or any(
        not isinstance(t, str) or not t.strip() for t in trips.values()
    ):
        raise ValueError("Trip labels must map relative paths to nonempty strings")
    if not root.is_dir():
        raise NotADirectoryError(root)
    photos = []
    heif_ready = False
    for directory, subdirs, files in os.walk(root, onerror=_fail, followlinks=False):
        folder = Path(directory)
        subdirs[:] = sorted(
            d for d in subdirs if not (folder / d).is_symlink() and not (folder / d).is_junction()
        )
        for name in sorted(files):
            path = folder / name
            if path.suffix.lower() not in EXTENSIONS or path.is_symlink() or not path.is_file():
                continue
            if not heif_ready and path.suffix.lower() in {".heif", ".heic"}:
                try:
                    import pillow_heif

                    pillow_heif.register_heif_opener()
                except ImportError:
                    pass
                heif_ready = True
            relative = path.relative_to(root).as_posix()
            signature = digest(path)
            photo_id = sha256(f"{relative}\0{signature}".encode()).hexdigest()
            taken = error = None
            try:
                with Image.open(path) as image:
                    image.load()
                    taken = _timestamp(image)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                error = type(exc).__name__
            photos.append(Photo(photo_id, relative, signature, taken, trips.get(relative), error))
    unknown = set(trips).difference(p.path for p in photos)
    if unknown:
        raise ValueError(f"Unknown trip paths: {sorted(unknown)}")
    return sorted(photos, key=lambda p: p.id)
