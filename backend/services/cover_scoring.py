"""Deterministic, explainable within-stack cover quality ranking (V2.4).

Components are orthogonalized to avoid double-counting:
- sharpness (Laplacian energy at comparable 192px long-edge scale)
- noise_penalty (high-pass MAD noise estimate on smooth pixel differences)
- exposure_score (clipping penalty + dynamic contrast spread)
- resolution_score (bounded log2 megapixel scale)
- subject_detail & eye_bonus (only from reliable faces, aggregating multi-face groups)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from backend.db import Database, utc_now_iso

SCORER_VERSION = "v2.4_best_shot_1"
ANALYSIS_EDGE_PX = 192
RELIABLE_FACE_DET_MIN = 0.60
RELIABLE_FACE_AREA_MIN = 0.004


def _load_comparable_gray(row: Dict[str, Any], data_dir: Path) -> Optional[np.ndarray]:
    """Reuse cached thumbnail where available; fall back to original file."""
    candidates: List[Tuple[Path, bool]] = []
    if row.get("thumbnail_path"):
        candidates.append((data_dir / "thumbnails" / str(row["thumbnail_path"]), False))
    if row.get("file_path"):
        candidates.append((Path(str(row["file_path"])), True))

    for path, apply_exif in candidates:
        if not path.is_file():
            continue
        try:
            with Image.open(path) as raw_img:
                img = ImageOps.exif_transpose(raw_img) if apply_exif else raw_img
                gray = img.convert("L")
                w, h = gray.size
                if w <= 0 or h <= 0:
                    continue
                scale = ANALYSIS_EDGE_PX / float(max(w, h))
                nw = max(16, int(round(w * scale)))
                nh = max(16, int(round(h * scale)))
                resized = gray.resize((nw, nh), Image.Resampling.LANCZOS)
                return np.asarray(resized, dtype=np.uint8)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            continue
    return None


def _estimate_noise_mad(gray: np.ndarray) -> float:
    """Estimate sensor noise/grain via median absolute high-pass residual on lower-gradient regions."""
    blur = cv.GaussianBlur(gray, (3, 3), 0.8)
    resid = np.abs(gray.astype(np.float32) - blur.astype(np.float32))
    # Focus on truly flat 25% of pixels so crisp edges and textures aren't penalized as noise
    grad_x = np.abs(np.diff(gray.astype(np.float32), axis=1, prepend=gray[:, :1].astype(np.float32)))
    grad_y = np.abs(np.diff(gray.astype(np.float32), axis=0, prepend=gray[:1, :].astype(np.float32)))
    grad = grad_x + grad_y
    thresh = float(np.percentile(grad, 25))
    flat_resid = resid[grad <= thresh]
    if flat_resid.size == 0:
        return 0.0
    mad = float(np.median(flat_resid))
    # Normalize onto bounded [0, 1] scale
    return round(min(1.0, mad / 12.0), 4)


def score_photo_quality(
    row: Dict[str, Any],
    faces: Sequence[Dict[str, Any]],
    data_dir: Path,
) -> Dict[str, Any]:
    """Compute deterministic quality components and summary score for one photo."""
    width = int(row.get("width") or 0)
    height = int(row.get("height") or 0)
    resolution_score = round(min(1.0, math.log2(max(1, width * height)) / 24.0), 4)

    gray = _load_comparable_gray(row, data_dir)
    if gray is None:
        return {
            "total_score": round(0.15 * resolution_score, 6),
            "sharpness": 0.0,
            "subject_detail": None,
            "exposure_score": 0.0,
            "resolution_score": resolution_score,
            "noise_penalty": 0.0,
            "eye_bonus": 0.0,
            "face_count": 0,
            "eyes_open_count": 0,
            "eyes_closed_count": 0,
            "reasons": ["preview unavailable"],
        }

    lap_var = float(cv.Laplacian(gray, cv.CV_64F).var())
    sharpness = round(math.log1p(max(0.0, lap_var)), 4)
    noise_penalty = _estimate_noise_mad(gray)

    clipped = float(np.mean((gray < 6) | (gray > 249)))
    contrast_spread = min(1.0, float(np.std(gray)) / 52.0)
    exposure_score = round(0.35 * contrast_spread - 3.0 * clipped, 4)

    # Reliable face aggregation (multi-face group portraits supported)
    reliable_faces = []
    for f in faces:
        det = float(f.get("det_score") or 0.0)
        area = max(
            0.0,
            float(f.get("bbox_x2", 0.0) - f.get("bbox_x1", 0.0))
            * float(f.get("bbox_y2", 0.0) - f.get("bbox_y1", 0.0)),
        )
        if det >= RELIABLE_FACE_DET_MIN and area >= RELIABLE_FACE_AREA_MIN:
            reliable_faces.append((det, area, f))

    subject_detail: Optional[float] = None
    eye_bonus = 0.0
    eyes_open = 0
    eyes_closed = 0

    if reliable_faces:
        weighted_sum = 0.0
        weight_total = 0.0
        for det, area, f in reliable_faces:
            w = math.sqrt(area)
            f_sharp = f.get("face_sharpness")
            if f_sharp is not None and math.isfinite(float(f_sharp)):
                detail_term = min(1.0, math.log1p(max(0.0, float(f_sharp))) / 6.5) * det
            else:
                detail_term = 0.55 * det
            weighted_sum += w * detail_term
            weight_total += w
            state = str(f.get("eye_state") or "unknown")
            if state == "open":
                eyes_open += 1
            elif state == "closed":
                eyes_closed += 1

        if weight_total > 0:
            subject_detail = round(weighted_sum / weight_total, 4)

        known_eyes = eyes_open + eyes_closed
        if known_eyes > 0:
            if eyes_closed > 0:
                eye_bonus = round(-0.65 * (eyes_closed / float(known_eyes)), 4)
            else:
                eye_bonus = round(0.25 * (eyes_open / float(known_eyes)), 4)

    # Combine orthogonal signals cleanly (keep resolution secondary to focus/exposure)
    sharp_norm = sharpness / 7.5
    total = (
        0.52 * sharp_norm
        - 0.22 * noise_penalty
        + 0.22 * exposure_score
        + 0.08 * resolution_score
        + 0.30 * (subject_detail if subject_detail is not None else 0.0)
        + eye_bonus
    )

    reasons: List[str] = []
    if eyes_closed > 0:
        reasons.append("blink detected")
    elif eyes_open > 0:
        reasons.append("eyes open")
    if subject_detail is not None and subject_detail >= 0.65:
        reasons.append("crisp subject detail")
    elif sharpness >= 5.5:
        reasons.append("sharp focus")
    elif sharpness < 3.0:
        reasons.append("soft or blurred")
    if clipped > 0.08:
        reasons.append("clipped exposure")
    elif exposure_score >= 0.22:
        reasons.append("balanced exposure")
    if noise_penalty >= 0.50:
        reasons.append("elevated noise")
    if not reasons:
        reasons.append("balanced overall quality")

    return {
        "total_score": round(float(total), 6),
        "sharpness": sharpness,
        "subject_detail": subject_detail,
        "exposure_score": exposure_score,
        "resolution_score": resolution_score,
        "noise_penalty": noise_penalty,
        "eye_bonus": eye_bonus,
        "face_count": len(reliable_faces),
        "eyes_open_count": eyes_open,
        "eyes_closed_count": eyes_closed,
        "reasons": reasons,
    }


def legacy_heuristic_score(row: Dict[str, Any], data_dir: Path) -> float:
    """Original V1 thumbnail heuristic preserved strictly for blinded comparison."""
    resolution = math.log2(max(1, int(row.get("width") or 0) * int(row.get("height") or 0)))
    try:
        with Image.open(data_dir / "thumbnails" / str(row["thumbnail_path"])) as image:
            pixels = np.asarray(image.convert("L").resize((192, 192)))
        detail = math.log1p(cv.Laplacian(pixels, cv.CV_64F).var())
        clipped = float(np.mean((pixels < 6) | (pixels > 249)))
        return float(detail - 3 * clipped + 0.35 * resolution)
    except (OSError, TypeError):
        return 0.0


def _relative_stack_reasons(scored: List[Tuple[int, Dict[str, Any]]]) -> Dict[int, List[str]]:
    """Augment per-photo reasons with concise within-stack comparative explanations."""
    if len(scored) < 2:
        return {pid: list(data["reasons"]) for pid, data in scored}
    sharp_vals = [d["sharpness"] for _, d in scored]
    noise_vals = [d["noise_penalty"] for _, d in scored]
    exp_vals = [d["exposure_score"] for _, d in scored]
    res_vals = [d["resolution_score"] for _, d in scored]

    med_sharp = float(np.median(sharp_vals))
    med_noise = float(np.median(noise_vals))
    med_exp = float(np.median(exp_vals))
    med_res = float(np.median(res_vals))

    out: Dict[int, List[str]] = {}
    for pid, d in scored:
        rel: List[str] = []
        if d["eyes_closed_count"] > 0:
            rel.append("blink detected")
        elif d["eyes_open_count"] > 0:
            rel.append("eyes open")
        if d["subject_detail"] is not None and d["subject_detail"] >= 0.65:
            rel.append("sharper subject")
        elif d["sharpness"] - med_sharp >= 0.35:
            rel.append("sharper focus")
        if d["exposure_score"] - med_exp >= 0.05:
            rel.append("less clipping")
        if med_noise - d["noise_penalty"] >= 0.08:
            rel.append("lower noise")
        if d["resolution_score"] - med_res >= 0.06:
            rel.append("higher resolution")
        if not rel:
            rel = list(d["reasons"])
        out[pid] = rel[:4]
    return out


def recompute_stack_cover_scores(
    db: Database,
    data_dir: Path,
    *,
    photo_ids: Optional[Sequence[int]] = None,
) -> int:
    """Compute/persist V2.4 quality scores and update stack_members.score without altering membership or pins."""
    conn = db.get_conn()
    if photo_ids is not None:
        clean = [int(pid) for pid in photo_ids]
        if not clean:
            return 0
        ph = ",".join("?" for _ in clean)
        p_rows = conn.execute(
            f"""
            SELECT p.id, p.file_path, p.sha256, p.width, p.height, p.thumbnail_path
            FROM photos p
            WHERE p.ingest_status = 'indexed' AND p.id IN ({ph})
            ORDER BY p.id ASC
            """,
            clean,
        ).fetchall()
    else:
        p_rows = conn.execute(
            """
            SELECT p.id, p.file_path, p.sha256, p.width, p.height, p.thumbnail_path
            FROM photos p
            JOIN stack_members m ON m.photo_id = p.id
            WHERE p.ingest_status = 'indexed'
            ORDER BY p.id ASC
            """
        ).fetchall()

    if not p_rows:
        return 0

    pids = [int(r["id"]) for r in p_rows]
    ph = ",".join("?" for _ in pids)
    face_rows = conn.execute(
        f"""
        SELECT photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score,
               eye_state, eye_openness, face_sharpness
        FROM faces
        WHERE photo_id IN ({ph})
        ORDER BY id ASC
        """,
        pids,
    ).fetchall()
    faces_by_pid: Dict[int, List[Dict[str, Any]]] = {}
    for fr in face_rows:
        faces_by_pid.setdefault(int(fr["photo_id"]), []).append(dict(fr))

    stack_rows = conn.execute(
        f"SELECT photo_id, stack_id FROM stack_members WHERE photo_id IN ({ph})",
        pids,
    ).fetchall()
    sid_by_pid = {int(r["photo_id"]): str(r["stack_id"]) for r in stack_rows}
    by_stack: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    scored_by_pid: Dict[int, Dict[str, Any]] = {}

    for r in p_rows:
        pid = int(r["id"])
        row_dict = dict(r)
        q = score_photo_quality(row_dict, faces_by_pid.get(pid, []), data_dir)
        scored_by_pid[pid] = (row_dict, q)
        if pid in sid_by_pid:
            by_stack.setdefault(sid_by_pid[pid], []).append((pid, q))

    # Refine reasons relative to stack peers
    for sid, group_items in by_stack.items():
        rel = _relative_stack_reasons(group_items)
        for pid, rlist in rel.items():
            scored_by_pid[pid][1]["reasons"] = rlist

    now = utc_now_iso()
    with db.write_tx() as tx:
        tx.executemany(
            """
            INSERT INTO photo_quality_scores (
                photo_id, digest, scorer_version, total_score, sharpness,
                subject_detail, exposure_score, resolution_score, noise_penalty,
                eye_bonus, face_count, eyes_open_count, eyes_closed_count,
                reasons_json, computed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(photo_id) DO UPDATE SET
                digest = excluded.digest,
                scorer_version = excluded.scorer_version,
                total_score = excluded.total_score,
                sharpness = excluded.sharpness,
                subject_detail = excluded.subject_detail,
                exposure_score = excluded.exposure_score,
                resolution_score = excluded.resolution_score,
                noise_penalty = excluded.noise_penalty,
                eye_bonus = excluded.eye_bonus,
                face_count = excluded.face_count,
                eyes_open_count = excluded.eyes_open_count,
                eyes_closed_count = excluded.eyes_closed_count,
                reasons_json = excluded.reasons_json,
                computed_at = excluded.computed_at
            """,
            [
                (
                    pid,
                    str(row_dict["sha256"]),
                    SCORER_VERSION,
                    float(q["total_score"]),
                    float(q["sharpness"]),
                    q["subject_detail"],
                    float(q["exposure_score"]),
                    float(q["resolution_score"]),
                    float(q["noise_penalty"]),
                    float(q["eye_bonus"]),
                    int(q["face_count"]),
                    int(q["eyes_open_count"]),
                    int(q["eyes_closed_count"]),
                    json.dumps(q["reasons"]),
                    now,
                )
                for pid, (row_dict, q) in scored_by_pid.items()
            ],
        )
        tx.executemany(
            "UPDATE stack_members SET score = ? WHERE photo_id = ? AND digest = ?",
            [
                (float(q["total_score"]), pid, str(row_dict["sha256"]))
                for pid, (row_dict, q) in scored_by_pid.items()
            ],
        )
        refresh_covers = getattr(db, "refresh_stack_covers", None)
        if by_stack and callable(refresh_covers):
            refresh_covers(tx, stack_ids=list(by_stack))
    return len(scored_by_pid)


def compare_stack_covers(db: Database, data_dir: Path, stack_id: str) -> Dict[str, Any]:
    """Return within-stack cover candidates with persisted score breakdown and manual pin state."""
    conn = db.get_conn()
    rows = conn.execute(
        """
        SELECT m.photo_id, m.digest, m.score, m.reason AS stack_reason,
               p.file_name, p.width, p.height, p.thumbnail_path,
               s.cover,
               q.scorer_version, q.total_score, q.sharpness, q.subject_detail,
               q.exposure_score, q.resolution_score, q.noise_penalty, q.eye_bonus,
               q.face_count, q.eyes_open_count, q.eyes_closed_count, q.reasons_json
        FROM stack_members m
        JOIN photos p ON p.id = m.photo_id
        LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
        LEFT JOIN photo_quality_scores q ON q.photo_id = p.id AND q.digest = p.sha256
        WHERE m.stack_id = ? AND m.digest = p.sha256
        ORDER BY m.score DESC, p.id ASC
        """,
        (stack_id,),
    ).fetchall()
    if not rows:
        return {"stack_id": stack_id, "scorer_version": SCORER_VERSION, "has_manual_override": False, "items": []}

    # Compute missing quality rows lazily if needed
    missing = [int(r["photo_id"]) for r in rows if r["total_score"] is None]
    if missing:
        recompute_stack_cover_scores(db, data_dir, photo_ids=[int(r["photo_id"]) for r in rows])
        return compare_stack_covers(db, data_dir, stack_id)

    pinned_cover = rows[0]["cover"]
    recommended_pid = int(rows[0]["photo_id"])
    items = []
    for r in rows:
        pid = int(r["photo_id"])
        reasons = json.loads(r["reasons_json"]) if r["reasons_json"] else []
        items.append(
            {
                "photo_id": pid,
                "file_name": str(r["file_name"]),
                "thumbnail_url": f"/api/media/thumb/{pid}",
                "scorer_version": str(r["scorer_version"] or SCORER_VERSION),
                "total_score": float(r["total_score"]),
                "sharpness": float(r["sharpness"]),
                "subject_detail": float(r["subject_detail"]) if r["subject_detail"] is not None else None,
                "exposure_score": float(r["exposure_score"]),
                "resolution_score": float(r["resolution_score"]),
                "noise_penalty": float(r["noise_penalty"]),
                "eye_bonus": float(r["eye_bonus"]),
                "face_count": int(r["face_count"] or 0),
                "eyes_open_count": int(r["eyes_open_count"] or 0),
                "eyes_closed_count": int(r["eyes_closed_count"] or 0),
                "reasons": reasons,
                "is_recommended_cover": pid == recommended_pid,
                "is_pinned_cover": pinned_cover is not None and pid == int(pinned_cover),
            }
        )

    # Active display order puts pinned cover first, then recommended order
    items.sort(key=lambda it: (0 if it["is_pinned_cover"] else 1, -it["total_score"], it["photo_id"]))
    return {
        "stack_id": stack_id,
        "scorer_version": SCORER_VERSION,
        "has_manual_override": pinned_cover is not None,
        "recommended_photo_id": recommended_pid,
        "pinned_photo_id": int(pinned_cover) if pinned_cover is not None else None,
        "items": items,
    }
