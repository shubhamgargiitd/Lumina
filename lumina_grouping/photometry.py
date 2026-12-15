"""Same-grid edit evidence. An excellent spatial fit can also be a stationary burst."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image, ImageChops, ImageOps, ImageStat, JpegImagePlugin


@dataclass(frozen=True)
class PixelFit:
    pixel_mae: float | None = None
    colour_delta: float | None = None
    colour_residual: float | None = None
    jpeg_residual: float | None = None


@dataclass(frozen=True)
class _Jpeg:
    tables: dict[int, list[int]]
    sampling: int
    orientation: int


def _read(path: Path) -> tuple[Image.Image, _Jpeg | None]:
    with Image.open(path) as image:
        jpeg = None
        if isinstance(image, JpegImagePlugin.JpegImageFile) and image.mode == "RGB":
            jpeg = _Jpeg(
                image.quantization, JpegImagePlugin.get_sampling(image), image.getexif().get(274, 1)
            )
        return ImageOps.exif_transpose(image).convert("RGB"), jpeg


def _error(a: Image.Image, b: Image.Image) -> float:
    return fmean(ImageStat.Stat(ImageChops.difference(a, b)).mean)


def _jpeg_error(src: Image.Image, dst: Image.Image, jpeg: _Jpeg | None) -> float | None:
    if jpeg is None or jpeg.sampling not in (0, 1, 2):
        return None
    # The codec works in stored pixel coordinates, before EXIF display rotation.
    inverse = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_90,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_270,
    }.get(jpeg.orientation)
    if inverse is not None:
        src, dst = src.transpose(inverse), dst.transpose(inverse)
    try:
        with BytesIO() as buf:
            src.save(buf, "JPEG", qtables=jpeg.tables, subsampling=jpeg.sampling)
            buf.seek(0)
            with Image.open(buf) as output:
                return _error(output, dst)
    except (OSError, ValueError):
        # A custom quantization table may be readable but unsupported for writing.
        return None


def _colour_error(a: np.ndarray, b: np.ndarray) -> float:
    # An affine RGB transform can explain a global change in white balance,
    # contrast or saturation. Require it to work in both directions.
    x = np.column_stack((a, np.ones(len(a))))
    weights = np.linalg.lstsq(x, b, rcond=None)[0]
    return float(np.mean(np.abs(np.clip(x @ weights, 0, 255) - b)))


def compare(left: Path, right: Path) -> PixelFit:
    a, props_a = _read(left)
    b, props_b = _read(right)
    if a.size != b.size:
        raise ValueError("Pixel verification requires the same image dimensions")
    error = _error(a, b)
    if error == 0:
        return PixelFit(pixel_mae=0, colour_delta=0)

    def samples(image):
        return np.asarray(image.resize((80, 60), Image.Resampling.BOX), np.float64).reshape(-1, 3)

    x, y = samples(a), samples(b)
    delta = float(np.mean(np.abs(x - y)))
    colour = max(_colour_error(x, y), _colour_error(y, x)) / delta if delta else None
    trials = (_jpeg_error(a, b, props_b), _jpeg_error(b, a, props_a))
    jpeg = min((value / error for value in trials if value is not None), default=None)
    return PixelFit(error, delta, colour, jpeg)
