"""Local eye-state assessment using InsightFace 106-point eyelid landmarks (2d106det.onnx)
and optional compatible classifier adapter.

Five basic face landmarks cannot establish eyelid opening and are explicitly rejected.
Unsupported, small, occluded, or uncertain eyes are returned as 'unknown'.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Protocol, Tuple

import cv2 as cv
import numpy as np

# InsightFace 2d106det eyelid topology indices:
# Left eye: corners (35, 39), upper lid (41, 40, 42), lower lid (36, 33, 37)
# Right eye: corners (89, 93), upper lid (95, 94, 96), lower lid (90, 87, 91)
LEFT_EYE_CORNERS = (35, 39)
LEFT_EYE_UPPER = (41, 40, 42)
LEFT_EYE_LOWER = (36, 33, 37)

RIGHT_EYE_CORNERS = (89, 93)
RIGHT_EYE_UPPER = (95, 94, 96)
RIGHT_EYE_LOWER = (90, 87, 91)

MIN_FACE_EDGE_PX = 48.0
MIN_EYE_WIDTH_PX = 10.0
MIN_EYE_PATCH_STD = 6.0
MIN_EYE_PATCH_LUMA = 18.0
EAR_OPEN_THRESHOLD = 0.21
EAR_CLOSED_THRESHOLD = 0.15


@dataclass(frozen=True)
class EyeStateResult:
    state: str  # 'open' | 'closed' | 'unknown'
    openness: Optional[float]
    reason: str
    method: str


class EyeStateClassifierAdapter(Protocol):
    """Optional external eye-state classifier protocol when eyelid landmarks are absent."""

    def predict_eye_state(self, eye_crop_bgr: np.ndarray) -> Tuple[str, Optional[float]]:
        ...


def _eye_aspect_ratio(
    lmk: np.ndarray,
    corners: Tuple[int, int],
    upper: Tuple[int, int, int],
    lower: Tuple[int, int, int],
) -> Optional[Tuple[float, float, np.ndarray]]:
    c0, c1 = lmk[corners[0]], lmk[corners[1]]
    horiz = float(np.linalg.norm(c1 - c0))
    if not math.isfinite(horiz) or horiz < MIN_EYE_WIDTH_PX:
        return None
    verts = [float(np.linalg.norm(lmk[u] - lmk[l])) for u, l in zip(upper, lower)]
    if not all(math.isfinite(v) for v in verts):
        return None
    ear = float(sum(verts) / (len(verts) * horiz))
    pts = np.vstack([c0, c1, lmk[list(upper)], lmk[list(lower)]])
    return ear, horiz, pts


def _eye_patch_unoccluded(gray: np.ndarray, pts: np.ndarray) -> bool:
    h, w = gray.shape[:2]
    x1 = max(0, int(math.floor(float(np.min(pts[:, 0])) - 3)))
    y1 = max(0, int(math.floor(float(np.min(pts[:, 1])) - 4)))
    x2 = min(w, int(math.ceil(float(np.max(pts[:, 0])) + 3)))
    y2 = min(h, int(math.ceil(float(np.max(pts[:, 1])) + 4)))
    if x2 - x1 < 6 or y2 - y1 < 4:
        return False
    patch = gray[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    mean_luma = float(np.mean(patch))
    std_luma = float(np.std(patch))
    # Reject dark sunglasses / solid occlusion bars / clipped-out patches
    return mean_luma >= MIN_EYE_PATCH_LUMA and std_luma >= MIN_EYE_PATCH_STD


def assess_face_eye_state(
    bgr: np.ndarray,
    face_obj: Any,
    *,
    det_w: int,
    det_h: int,
    orig_w: int,
    orig_h: int,
    classifier_adapter: Optional[EyeStateClassifierAdapter] = None,
) -> EyeStateResult:
    """Assess eye state from validated 106-point eyelid landmarks (never 5-point kps)."""
    bbox = getattr(face_obj, "bbox", None)
    if bbox is None or len(bbox) < 4:
        return EyeStateResult("unknown", None, "missing_bbox", "none")

    scale_x = float(orig_w) / max(1, det_w)
    scale_y = float(orig_h) / max(1, det_h)
    orig_face_w = abs(float(bbox[2]) - float(bbox[0])) * scale_x
    orig_face_h = abs(float(bbox[3]) - float(bbox[1])) * scale_y
    if min(orig_face_w, orig_face_h) < MIN_FACE_EDGE_PX:
        return EyeStateResult("unknown", None, "face_too_small", "size_gate")

    lmk106 = getattr(face_obj, "landmark_2d_106", None)
    if lmk106 is None:
        if classifier_adapter is not None:
            x1 = max(0, int(round(float(bbox[0]))))
            y1 = max(0, int(round(float(bbox[1]))))
            x2 = min(det_w, int(round(float(bbox[2]))))
            y2 = min(det_h, int(round(float(bbox[3]))))
            if x2 > x1 and y2 > y1:
                state, conf = classifier_adapter.predict_eye_state(bgr[y1:y2, x1:x2])
                if state in ("open", "closed"):
                    return EyeStateResult(state, conf, "optional_classifier", "adapter")
        return EyeStateResult("unknown", None, "eyelid_landmarks_unavailable", "none")

    lmk = np.asarray(lmk106, dtype=np.float32)
    if lmk.shape != (106, 2) or not np.all(np.isfinite(lmk)):
        return EyeStateResult("unknown", None, "invalid_106_landmarks", "2d106det")

    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    left = _eye_aspect_ratio(lmk, LEFT_EYE_CORNERS, LEFT_EYE_UPPER, LEFT_EYE_LOWER)
    right = _eye_aspect_ratio(lmk, RIGHT_EYE_CORNERS, RIGHT_EYE_UPPER, RIGHT_EYE_LOWER)
    if left is None and right is None:
        return EyeStateResult("unknown", None, "eyes_too_small", "2d106det")

    ears = []
    for eye_res in (left, right):
        if eye_res is None:
            continue
        ear, _, pts = eye_res
        if _eye_patch_unoccluded(gray, pts):
            ears.append(ear)

    if not ears:
        return EyeStateResult("unknown", None, "eyes_occluded_or_dark", "2d106det")

    mean_ear = float(sum(ears) / len(ears))
    min_ear = float(min(ears))
    if min_ear <= EAR_CLOSED_THRESHOLD:
        return EyeStateResult("closed", round(mean_ear, 4), "eyelid_closed", "2d106det")
    if mean_ear >= EAR_OPEN_THRESHOLD and min_ear >= 0.17:
        return EyeStateResult("open", round(mean_ear, 4), "eyelid_open", "2d106det")
    return EyeStateResult("unknown", round(mean_ear, 4), "uncertain_opening", "2d106det")


def compute_face_sharpness(bgr: np.ndarray, bbox: Any) -> Optional[float]:
    """Compute normalized Laplacian variance on a 96x96 face crop."""
    try:
        h, w = bgr.shape[:2]
        x1 = max(0, int(round(float(bbox[0]))))
        y1 = max(0, int(round(float(bbox[1]))))
        x2 = min(w, int(round(float(bbox[2]))))
        y2 = min(h, int(round(float(bbox[3]))))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        crop = bgr[y1:y2, x1:x2]
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        norm_crop = cv.resize(gray, (96, 96), interpolation=cv.INTER_AREA)
        val = float(cv.Laplacian(norm_crop, cv.CV_64F).var())
        return round(val, 4) if math.isfinite(val) else None
    except Exception:
        return None
