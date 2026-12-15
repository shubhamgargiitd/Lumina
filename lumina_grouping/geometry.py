"""Conservative local verification of a common photographic exposure."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .catalog import read_rgb
from .photometry import PixelFit, compare


@dataclass(frozen=True)
class Local:
    grey: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None
    path: Path
    native_size: tuple[int, int]


@dataclass(frozen=True)
class Geometry:
    tentative: int = 0
    inliers: int = 0
    coverage: float = 0.0
    median_error: float | None = None
    detail_cosine: float | None = None
    changed_fraction: float | None = None
    grid_drift: float | None = None
    pixels: PixelFit = field(default_factory=PixelFit)


def describe(path: Path) -> Local:
    image = read_rgb(path).convert("L")
    native_size = image.size
    image.thumbnail((960, 960), Image.Resampling.LANCZOS)
    grey = np.asarray(image)
    if min(grey.shape) < 16:
        return Local(grey, np.empty((0, 2)), None, path, native_size)
    sift = cv.SIFT_create(nfeatures=1100, contrastThreshold=0.025)
    points, desc = sift.detectAndCompute(grey, None)
    return Local(grey, np.array([kp.pt for kp in points], dtype=np.float32), desc, path, native_size)


def _spread(points: np.ndarray, grey: np.ndarray) -> float:
    return cv.contourArea(cv.convexHull(points)) / grey.size


def _registered_detail(a: np.ndarray, b: np.ndarray, affine: np.ndarray) -> tuple[float, float]:
    # Work on the smaller projection. Ignore borders introduced by crop/rotation.
    if np.linalg.norm(affine[0, :2]) > 1:
        a, b, affine = b, a, cv.invertAffineTransform(affine)
    scale = np.linalg.norm(affine[0, :2])
    if scale < 0.1:
        return 0.0, 1.0
    if scale < 0.8:
        a = cv.GaussianBlur(a, (0, 0), 0.4 / scale)
    size = b.shape[::-1]
    aligned = cv.warpAffine(a, affine, size, flags=cv.INTER_LINEAR)
    support = cv.warpAffine(np.ones_like(a), affine, size, flags=cv.INTER_NEAREST)
    mask = cv.erode(support, np.ones((13, 13), np.uint8), borderValue=0).astype(bool)
    if mask.sum() < 256:
        return 0.0, 1.0

    def detail(plane):
        plane = plane.astype(np.float32)
        return (cv.GaussianBlur(plane, (5, 5), 0.85) - cv.GaussianBlur(plane, (13, 13), 2.1))[
            mask
        ].astype(np.float64)

    x, y = detail(aligned), detail(b)
    norm = np.sqrt(np.sum(x * x) * np.sum(y * y))
    corr = np.sum(x * y) / norm if norm > 0 else 0.0
    # Robust per-image contrast adjustment also tolerates mild colour filters.
    scale = np.clip(np.sum(x * y) / max(1e-9, np.sum(x * x)), 0.25, 4)
    changed = np.mean(np.abs(y - scale * x) > 6 + 0.25 * np.abs(y))
    return float(np.clip(corr, -1, 1)), float(changed)


def verify(a: Local, b: Local) -> Geometry:
    """SIFT ratio matches, RANSAC homography and an independently constrained edit fit."""
    if a.descriptors is None or b.descriptors is None or min(len(a.points), len(b.points)) < 4:
        return Geometry()
    matches = cv.BFMatcher(cv.NORM_L2).knnMatch(a.descriptors, b.descriptors, k=2)
    # One vote per feature in the destination, even on repeated textures.
    unique = {}
    for best, other in matches:
        if best.distance < 0.76 * other.distance:
            previous = unique.get(best.trainIdx)
            if previous is None or best.distance < previous.distance:
                unique[best.trainIdx] = best
    n = len(unique)
    if n < 4:
        return Geometry(n)
    src = a.points[[m.queryIdx for m in unique.values()]]
    dst = b.points[list(unique)]
    cv.setRNGSeed(0)
    homography, mask = cv.findHomography(src, dst, cv.RANSAC, 2.5, maxIters=2000, confidence=0.999)
    if homography is None or mask is None or not np.isfinite(homography).all():
        return Geometry(n)
    keep = mask.ravel() != 0
    src, dst = src[keep], dst[keep]
    if len(src) < 4:
        return Geometry(n)
    # A different view of the same building may fit a homography. An ordinary
    # crop, resize or rotation must also fit one scale + rotation + translation.
    affine, local_mask = cv.estimateAffinePartial2D(
        src, dst, method=cv.RANSAC, ransacReprojThreshold=2.0, confidence=0.999
    )
    if affine is None or local_mask is None or not np.isfinite(affine).all():
        return Geometry(n)
    keep = local_mask.ravel() != 0
    src, dst = src[keep], dst[keep]
    count = len(src)
    if count < 4:
        return Geometry(n, count)
    err = np.linalg.norm(src @ affine[:, :2].T + affine[:, 2] - dst, axis=1)
    coverage = max(_spread(src, a.grey), _spread(dst, b.grey))
    corr = changed = drift = None
    pixels = PixelFit()
    if count >= 8 and coverage >= 0.025:
        # SIFT's doubled base octave shifts keypoint coordinates by 1/4 pixel.
        # Undo that shift before measuring pixel agreement after rotations.
        affine[:, 2] += 0.25 * (affine[:, :2].sum(axis=1) - 1)
        if a.native_size == b.native_size and np.linalg.norm(affine[:, :2] - np.eye(2)) < 0.02:
            # Handheld bursts show small, non-integral motion, unlike a filter
            # or JPEG recompression retaining the same underlying pixel grid.
            h, w = a.grey.shape
            corners = np.array([[0, 0], [w, 0], [0, h], [w, h]])
            displacement = corners @ affine[:, :2].T + affine[:, 2] - corners
            drift = float(np.max(np.linalg.norm(displacement, axis=1)))
            if drift <= 2.0:  # maximum configurable grid tolerance
                pixels = compare(a.path, b.path)
        corr, changed = _registered_detail(a.grey, b.grey, affine)
    return Geometry(n, count, coverage, float(np.median(err)), corr, changed, drift, pixels)
