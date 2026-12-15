"""Safe manual and ranked recovery of unassigned face detections into existing People profiles."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.db import Database, utc_now_iso
from backend.services.identity_suggestions import (
    DEFAULT_MODEL_NAME,
    MAX_EXEMPLARS_PER_PROFILE,
    SUPPORT_SIM_THRESHOLD,
    ProfileEntry,
    SuggestionCache,
    _DEFAULT_SUGGESTION_CACHE,
    parse_valid_embedding,
)
from backend.services.people_ops import (
    PeopleConflictError,
    PeopleNotFoundError,
    PeopleValidationError,
    _ensure_cluster_avatar,
    _ensure_identity_for_person,
    _ensure_not_clustering,
    _get_person_identity_id,
    _recompute_cluster_counts,
    _sample_faces_for_cluster,
    _snapshot_identity_state,
    _sync_person_anchors,
)

logger = logging.getLogger(__name__)

MAX_RANKED_PAGE_SIZE = 10
CENTROID_ABSTAIN_SIM = 0.36
MULTI_EXEMPLAR_ABSTAIN_PEAK = 0.38
MULTI_EXEMPLAR_RIVAL_REJECT_MARGIN = -0.05


def _score_unassigned_face(
    face_vec: np.ndarray,
    target: ProfileEntry,
    other_profiles: Sequence[ProfileEntry],
    *,
    scoring_mode: str,
) -> Dict[str, Any]:
    """Score one unassigned face vector against a target profile without mutating state."""
    centroid_sim = (
        float(np.dot(face_vec, target.centroid))
        if target.centroid is not None and int(face_vec.shape[0]) == target.dim
        else None
    )

    if target.exemplars.shape[0] == 0 or int(face_vec.shape[0]) != target.dim:
        return {
            "eligible": False,
            "score": None,
            "peak_similarity": None,
            "support_photos": 0,
            "competing_margin": None,
            "uncertainty_note": "Face or profile embedding is incompatible with the active model.",
            "reason": None,
        }

    sims = target.exemplars @ face_vec
    peak_sim = float(np.max(sims))
    top_k = min(3, int(sims.shape[0]))
    top_mean = float(np.mean(np.sort(sims)[-top_k:]))
    support_photos = int(np.sum(sims >= SUPPORT_SIM_THRESHOLD))

    strongest_rival_sim: Optional[float] = None
    strongest_rival_name: Optional[str] = None
    for other in other_profiles:
        if other.exemplars.shape[0] == 0 or other.dim != target.dim:
            continue
        o_sim = float(np.max(other.exemplars @ face_vec))
        if strongest_rival_sim is None or o_sim > strongest_rival_sim:
            strongest_rival_sim = o_sim
            strongest_rival_name = other.name

    margin = (
        round(peak_sim - strongest_rival_sim, 4)
        if strongest_rival_sim is not None
        else None
    )

    if scoring_mode == "multi_exemplar":
        # Bounded deterministic combination of top-k exemplar similarity, peak, distinct-photo support, and rival margin
        support_bonus = 0.03 * min(3, support_photos) if target.photo_count >= 2 else 0.0
        margin_adj = 0.0
        if margin is not None:
            margin_adj = max(-0.08, min(0.06, 0.35 * margin))
        score = float(0.60 * top_mean + 0.40 * peak_sim + support_bonus + margin_adj)
        abstain = peak_sim < MULTI_EXEMPLAR_ABSTAIN_PEAK or (
            margin is not None and margin < MULTI_EXEMPLAR_RIVAL_REJECT_MARGIN
        )
        if target.photo_count <= 1:
            uncertainty = "Target profile has only 1 photo; verify visually before confirming."
        elif margin is not None and margin < 0.05:
            uncertainty = (
                f"Close similarity to {strongest_rival_name or 'another profile'} "
                f"(margin {margin:+.2f}); check full photo."
            )
        elif support_photos <= 1:
            uncertainty = "Single-appearance match; verify lighting and angle in full photo."
        else:
            uncertainty = None

        reason = (
            f"Matches {support_photos} of {len(target.exemplar_metas)} diverse sample "
            f"{'photo' if len(target.exemplar_metas) == 1 else 'photos'} "
            f"(peak cosine {peak_sim:.2f}, score {score:.2f}"
            + (f", margin {margin:+.2f}" if margin is not None else "")
            + ")"
        )
        return {
            "eligible": not abstain,
            "score": round(score, 4),
            "peak_similarity": round(peak_sim, 4),
            "support_photos": support_photos,
            "competing_margin": margin,
            "uncertainty_note": uncertainty,
            "reason": reason,
        }

    # Baseline centroid cosine similarity
    if centroid_sim is None:
        return {
            "eligible": False,
            "score": None,
            "peak_similarity": None,
            "support_photos": 0,
            "competing_margin": margin,
            "uncertainty_note": "Profile centroid unavailable.",
            "reason": None,
        }
    abstain = centroid_sim < CENTROID_ABSTAIN_SIM
    uncertainty = None
    if target.photo_count <= 1:
        uncertainty = "Target profile has only 1 photo; verify visually before confirming."
    elif margin is not None and margin < 0.04:
        uncertainty = f"Another profile ({strongest_rival_name or 'competitor'}) also scores nearby."
    reason = f"Centroid cosine similarity {centroid_sim:.2f}" + (
        f" (peak exemplar {peak_sim:.2f})" if peak_sim is not None else ""
    )
    return {
        "eligible": not abstain,
        "score": round(centroid_sim, 4),
        "peak_similarity": round(peak_sim, 4),
        "support_photos": support_photos,
        "competing_margin": margin,
        "uncertainty_note": uncertainty,
        "reason": reason,
    }


def list_unassigned_faces(
    db: Database,
    *,
    target_person_id: Optional[int] = None,
    mode: str = "ranked",
    scoring_mode: str = "centroid",
    model_name: str = DEFAULT_MODEL_NAME,
    offset: int = 0,
    limit: int = 10,
    include_dismissed: bool = False,
    include_rejected: bool = False,
    include_removed: bool = False,
    cache: Optional[SuggestionCache] = None,
) -> Dict[str, Any]:
    """List unassigned faces either ranked for a target profile (top <= 10) or in manual Browse All mode."""
    started = time.perf_counter()
    norm_mode = "all" if mode == "all" else "ranked"
    norm_scoring = "multi_exemplar" if scoring_mode == "multi_exemplar" else "centroid"
    conn = db.get_conn()
    version = db.get_membership_version(conn)

    target_cache = cache or _DEFAULT_SUGGESTION_CACHE
    snapshot = target_cache.get_or_build_snapshot(db, model_name=model_name)

    target_entry: Optional[ProfileEntry] = None
    target_summary: Optional[Dict[str, Any]] = None
    target_photo_ids: Set[int] = set()
    target_identity_id: Optional[str] = None

    if target_person_id is not None:
        p_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?",
            (int(target_person_id),),
        ).fetchone()
        if p_row is None:
            raise PeopleNotFoundError("Target person profile not found.")
        target_entry = snapshot.profiles.get(int(target_person_id))
        target_identity_id = (
            target_entry.identity_id
            if target_entry and target_entry.identity_id
            else _get_person_identity_id(conn, int(target_person_id))
        )
        target_photo_ids = {
            int(r["photo_id"])
            for r in conn.execute(
                "SELECT DISTINCT photo_id FROM faces WHERE person_cluster_id = ?",
                (int(target_person_id),),
            ).fetchall()
        }
        target_summary = {
            "id": int(p_row["id"]),
            "name": str(p_row["name"]),
            "is_user_named": bool(p_row["is_user_named"]),
            "avatar_url": f"/api/media/avatar/{p_row['id']}" if p_row["avatar_path"] else None,
            "face_count": int(p_row["face_count"]),
            "photo_count": int(p_row["photo_count"]),
            "sample_faces": _sample_faces_for_cluster(conn, int(p_row["id"]), limit=6),
        }

    ranking_available = False
    ranking_unavailable_reason: Optional[str] = None
    if target_person_id is None:
        ranking_unavailable_reason = "Select a target person to rank likely matches."
    elif target_entry is None or target_entry.exemplars.shape[0] == 0 or target_entry.centroid is None:
        ranking_unavailable_reason = (
            "Usable face embeddings are unavailable for this profile; manual browsing remains active."
        )
    else:
        ranking_available = True

    if norm_mode == "ranked" and not ranking_available:
        # Safe fallback: still expose total counts and allow manual Browse All
        effective_ranked = False
    else:
        effective_ranked = norm_mode == "ranked"

    removed_face_ids = {
        int(r["face_id"])
        for r in conn.execute("SELECT face_id FROM face_overrides WHERE removed = 1").fetchall()
    }
    rejected_face_ids: Set[int] = set()
    dismissed_face_ids: Set[int] = set()
    if target_identity_id:
        rejected_face_ids = {
            int(r["face_id"])
            for r in conn.execute(
                "SELECT face_id FROM face_identity_rejections WHERE identity_id = ?",
                (target_identity_id,),
            ).fetchall()
        }
        dismissed_face_ids = {
            int(r["face_id"])
            for r in conn.execute(
                "SELECT face_id FROM face_recovery_dismissals WHERE identity_id = ?",
                (target_identity_id,),
            ).fetchall()
        }

    rows = conn.execute(
        """
        SELECT f.id AS face_id, f.photo_id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
               f.det_score, f.embedding, f.embedding_model,
               p.file_name, p.file_path, p.taken_at, p.effective_at, p.width, p.height,
               p.thumbnail_path
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        WHERE p.ingest_status = 'indexed'
          AND f.person_cluster_id IS NULL
        ORDER BY p.effective_at DESC, f.det_score DESC, f.id ASC
        """
    ).fetchall()

    other_profiles = [
        p
        for pid, p in snapshot.profiles.items()
        if target_person_id is None or pid != int(target_person_id)
    ]

    total_unassigned_non_removed = sum(1 for r in rows if int(r["face_id"]) not in removed_face_ids)
    rejected_count = sum(
        1 for r in rows if int(r["face_id"]) in rejected_face_ids and int(r["face_id"]) not in removed_face_ids
    )
    dismissed_count = sum(
        1
        for r in rows
        if int(r["face_id"]) in dismissed_face_ids
        and int(r["face_id"]) not in rejected_face_ids
        and int(r["face_id"]) not in removed_face_ids
    )

    candidates: List[Dict[str, Any]] = []
    abstained_count = 0

    for r in rows:
        fid = int(r["face_id"])
        pid = int(r["photo_id"])
        was_removed = fid in removed_face_ids
        is_rejected = fid in rejected_face_ids
        is_dismissed = fid in dismissed_face_ids
        same_photo = pid in target_photo_ids

        # Always keep explicit removals out of ranked suggestions; in Browse all exclude unless requested
        if was_removed and (effective_ranked or not include_removed):
            continue
        if is_rejected and (effective_ranked or not include_rejected):
            continue
        if is_dismissed and not include_dismissed and effective_ranked:
            continue
        if same_photo and effective_ranked:
            continue

        raw_model = r["embedding_model"]
        vec = parse_valid_embedding(r["embedding"])
        if vec is None:
            emb_status = "unavailable"
        elif raw_model is None:
            if target_entry is not None and int(vec.shape[0]) != target_entry.dim:
                emb_status = "incompatible"
            else:
                emb_status = "legacy_unverified"
        elif raw_model != model_name or (target_entry is not None and int(vec.shape[0]) != target_entry.dim):
            emb_status = "incompatible"
        else:
            emb_status = "verified"

        score_info: Dict[str, Any] = {
            "eligible": False,
            "score": None,
            "peak_similarity": None,
            "support_photos": 0,
            "competing_margin": None,
            "uncertainty_note": None,
            "reason": None,
        }

        if ranking_available and target_entry is not None:
            if emb_status in ("verified", "legacy_unverified") and vec is not None:
                score_info = _score_unassigned_face(
                    vec,
                    target_entry,
                    other_profiles,
                    scoring_mode=norm_scoring,
                )
                if emb_status == "legacy_unverified" and not score_info["uncertainty_note"]:
                    score_info["uncertainty_note"] = (
                        "Legacy embedding provenance unverified; confirm visually."
                    )
            elif emb_status == "unavailable":
                score_info["uncertainty_note"] = "Face embedding unavailable; manual review only."
            else:
                score_info["uncertainty_note"] = "Embedding model differs from target profile."

        if effective_ranked:
            if not score_info["eligible"]:
                abstained_count += 1
                continue

        disabled_reason: Optional[str] = None
        if same_photo:
            disabled_reason = f"{target_summary['name']} already appears in this photo." if target_summary else "Photo already contains target."
        elif was_removed:
            disabled_reason = "Previously removed from a profile."
        elif is_rejected:
            disabled_reason = "Previously marked as 'Not this person' for this profile."

        candidates.append(
            {
                "face_id": fid,
                "photo_id": pid,
                "file_name": str(r["file_name"]),
                "taken_at": r["taken_at"],
                "effective_at": str(r["effective_at"]),
                "width": r["width"],
                "height": r["height"],
                "bbox_x1": float(r["bbox_x1"]),
                "bbox_y1": float(r["bbox_y1"]),
                "bbox_x2": float(r["bbox_x2"]),
                "bbox_y2": float(r["bbox_y2"]),
                "det_score": float(r["det_score"]),
                "face_url": f"/api/media/face/{fid}",
                "thumbnail_url": f"/api/media/thumb/{pid}" if r["thumbnail_path"] else None,
                "full_url": f"/api/media/full/{pid}",
                "was_explicitly_removed": was_removed,
                "same_photo_as_target": same_photo,
                "is_rejected": is_rejected,
                "is_dismissed": is_dismissed,
                "disabled_reason": disabled_reason,
                "similarity": score_info["score"],
                "peak_similarity": score_info["peak_similarity"],
                "support_photos": int(score_info["support_photos"]),
                "competing_margin": score_info["competing_margin"],
                "uncertainty_note": score_info["uncertainty_note"],
                "reason": score_info["reason"],
                "embedding_status": emb_status,
            }
        )

    if effective_ranked:
        candidates.sort(
            key=lambda item: (
                -(item["similarity"] if item["similarity"] is not None else -1.0),
                -(item["peak_similarity"] if item["peak_similarity"] is not None else -1.0),
                -item["det_score"],
                item["face_id"],
            )
        )
        capped_limit = max(1, min(MAX_RANKED_PAGE_SIZE, int(limit)))
        total_matching = len(candidates)
        paged = candidates[:capped_limit]
        effective_offset = 0
        effective_limit = capped_limit
    else:
        effective_offset = max(0, int(offset))
        effective_limit = max(1, min(100, int(limit)))
        total_matching = len(candidates)
        paged = candidates[effective_offset : effective_offset + effective_limit]

    latest_row = conn.execute(
        "SELECT id, snapshot_json, created_at FROM face_assignment_history WHERE undone_at IS NULL ORDER BY id DESC LIMIT 1"
    ).fetchone()
    latest_assignment = None
    if latest_row:
        try:
            snap = json.loads(latest_row["snapshot_json"])
            latest_assignment = {
                "assignment_id": int(latest_row["id"]),
                "target_name": str(snap["target_name"]),
                "assigned_count": len(snap.get("assigned_faces", [])),
                "created_at": str(latest_row["created_at"]),
            }
        except Exception:
            latest_assignment = None

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "membership_version": version,
        "target": target_summary,
        "mode": norm_mode,
        "scoring_mode": norm_scoring,
        "model_name": model_name,
        "ranking_available": ranking_available,
        "ranking_unavailable_reason": ranking_unavailable_reason,
        "total": total_matching,
        "total_unassigned": total_unassigned_non_removed,
        "offset": effective_offset,
        "limit": effective_limit,
        "abstained_count": abstained_count,
        "rejected_count": rejected_count,
        "dismissed_count": dismissed_count,
        "can_undo_assignment": latest_assignment is not None,
        "latest_assignment": latest_assignment,
        "latency_ms": round(elapsed_ms, 3),
        "items": paged,
    }


def _validate_assignment_selection(
    conn: Any,
    target_id: int,
    face_ids: Sequence[int],
    *,
    allow_removed_restore: bool = False,
) -> Tuple[Any, List[Any]]:
    if not face_ids:
        raise PeopleValidationError("Select at least one unassigned face to assign.")
    clean_fids: List[int] = []
    seen_fids: Set[int] = set()
    for raw in face_ids:
        fid = int(raw)
        if fid in seen_fids:
            raise PeopleValidationError(f"Duplicate face ID {fid} in selection.")
        seen_fids.add(fid)
        clean_fids.append(fid)

    target_row = conn.execute(
        "SELECT * FROM person_clusters WHERE id = ?", (int(target_id),)
    ).fetchone()
    if target_row is None:
        raise PeopleNotFoundError("Target person profile no longer exists. Refresh and try again.")

    ph = ",".join("?" for _ in clean_fids)
    face_rows = conn.execute(
        f"""
        SELECT f.id, f.photo_id, f.person_cluster_id, f.det_score,
               f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
               p.file_name, p.file_path, p.sha256, p.thumbnail_path
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        WHERE f.id IN ({ph}) AND p.ingest_status = 'indexed'
        """,
        clean_fids,
    ).fetchall()
    by_fid = {int(r["id"]): r for r in face_rows}
    missing = [fid for fid in clean_fids if fid not in by_fid]
    if missing:
        raise PeopleNotFoundError(
            f"Selected face(s) no longer exist: {missing}. Refresh the list.",
            code="missing_face",
        )

    ordered_faces = [by_fid[fid] for fid in clean_fids]
    already_assigned = [
        int(r["id"]) for r in ordered_faces if r["person_cluster_id"] is not None
    ]
    if already_assigned:
        raise PeopleConflictError(
            f"Face(s) {already_assigned} are already assigned to a profile. Refresh and try again.",
            code="already_assigned",
        )

    selected_photo_ids: Dict[int, int] = {}
    for r in ordered_faces:
        pid = int(r["photo_id"])
        fid = int(r["id"])
        if pid in selected_photo_ids:
            raise PeopleConflictError(
                f"Cannot assign two faces from the same photo ({r['file_name']}) to {target_row['name']}.",
                code="same_photo_selection_conflict",
            )
        selected_photo_ids[pid] = fid

    target_photo_rows = conn.execute(
        "SELECT DISTINCT photo_id FROM faces WHERE person_cluster_id = ?",
        (int(target_id),),
    ).fetchall()
    target_photo_ids = {int(r["photo_id"]) for r in target_photo_rows}
    conflicting_photos = [
        str(r["file_name"]) for r in ordered_faces if int(r["photo_id"]) in target_photo_ids
    ]
    if conflicting_photos:
        raise PeopleConflictError(
            f"{target_row['name']} already appears in photo(s): {', '.join(conflicting_photos[:3])}.",
            code="same_photo_target_conflict",
        )

    if not allow_removed_restore:
        rem_rows = conn.execute(
            f"SELECT face_id FROM face_overrides WHERE removed = 1 AND face_id IN ({ph})",
            clean_fids,
        ).fetchall()
        if rem_rows:
            raise PeopleConflictError(
                "Selection includes a face that was explicitly removed from a profile.",
                code="removed_face_conflict",
            )

    ident_id = _get_person_identity_id(conn, int(target_id))
    if ident_id:
        rej_rows = conn.execute(
            f"""
            SELECT face_id FROM face_identity_rejections
            WHERE identity_id = ? AND face_id IN ({ph})
            """,
            [ident_id, *clean_fids],
        ).fetchall()
        if rej_rows:
            raise PeopleConflictError(
                "Selection includes a face previously marked 'Not this person'. Restore it from rejected items first.",
                code="rejected_face_conflict",
            )

    return target_row, ordered_faces


def preview_face_assignment(
    db: Database,
    target_id: int,
    face_ids: Sequence[int],
    expected_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate and preview distinct-photo counts before confirming an assignment."""
    _ensure_not_clustering(db)
    conn = db.get_conn()
    current_version = db.get_membership_version(conn)
    if expected_version is not None and int(expected_version) != current_version:
        raise PeopleConflictError(
            "People memberships changed while selecting faces. Please refresh and try again.",
            code="stale_version",
            details={"current_version": current_version, "expected_version": expected_version},
        )

    target_row, ordered_faces = _validate_assignment_selection(
        conn, int(target_id), face_ids
    )
    target_photo_ids = {
        int(r["photo_id"])
        for r in conn.execute(
            "SELECT DISTINCT photo_id FROM faces WHERE person_cluster_id = ?",
            (int(target_id),),
        ).fetchall()
    }
    added_photo_ids = {int(r["photo_id"]) for r in ordered_faces}
    union_photo_ids = target_photo_ids | added_photo_ids

    return {
        "target": {
            "id": int(target_row["id"]),
            "name": str(target_row["name"]),
            "is_user_named": bool(target_row["is_user_named"]),
            "avatar_url": f"/api/media/avatar/{target_row['id']}" if target_row["avatar_path"] else None,
            "face_count": int(target_row["face_count"]),
            "photo_count": int(target_row["photo_count"]),
            "sample_faces": _sample_faces_for_cluster(conn, int(target_row["id"]), limit=6),
        },
        "selected_faces": [
            {
                "face_id": int(r["id"]),
                "photo_id": int(r["photo_id"]),
                "file_name": str(r["file_name"]),
                "face_url": f"/api/media/face/{r['id']}",
                "thumbnail_url": f"/api/media/thumb/{r['photo_id']}" if r["thumbnail_path"] else None,
            }
            for r in ordered_faces
        ],
        "current_photo_count": len(target_photo_ids),
        "new_distinct_photo_count": len(union_photo_ids),
        "added_photo_count": len(union_photo_ids) - len(target_photo_ids),
        "selected_face_count": len(ordered_faces),
        "membership_version": current_version,
    }


def assign_unassigned_faces(
    db: Database,
    data_dir: Path,
    target_id: int,
    face_ids: Sequence[int],
    *,
    expected_version: Optional[int] = None,
    allow_removed_restore: bool = False,
    cache: Optional[SuggestionCache] = None,
    _mid_tx_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """Atomically assign selected unassigned faces to target_id with persistent undo."""
    _ensure_not_clustering(db)
    now = utc_now_iso()

    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        version_before = db.get_membership_version(conn)
        if expected_version is not None and int(expected_version) != version_before:
            raise PeopleConflictError(
                "People memberships changed while selecting faces. Please refresh and try again.",
                code="stale_version",
                details={"current_version": version_before, "expected_version": expected_version},
            )

        target_row, ordered_faces = _validate_assignment_selection(
            conn,
            int(target_id),
            face_ids,
            allow_removed_restore=allow_removed_restore,
        )
        clean_fids = [int(r["id"]) for r in ordered_faces]
        prior_target_state = _snapshot_identity_state(conn, int(target_id))
        seq_before = (
            int(prior_target_state["identity"]["manual_edit_seq"])
            if prior_target_state
            else 0
        )
        reason_before = (
            prior_target_state["identity"].get("last_manual_edit_reason")
            if prior_target_state
            else None
        )

        # Snapshot per-face prior state before mutating
        ph = ",".join("?" for _ in clean_fids)
        prior_overrides = {
            int(r["face_id"]): dict(r)
            for r in conn.execute(
                f"SELECT face_id, assigned_person_id, removed, updated_at FROM face_overrides WHERE face_id IN ({ph})",
                clean_fids,
            ).fetchall()
        }
        prior_anchors = {
            int(r["face_id"]): dict(r)
            for r in conn.execute(
                f"SELECT face_id, identity_id, is_primary, updated_at FROM identity_anchors WHERE face_id IN ({ph})",
                clean_fids,
            ).fetchall()
        }

        target_ident_id = _ensure_identity_for_person(
            conn, target_row, now, bump_manual_reason="faces assigned"
        )
        conn.execute(
            f"UPDATE faces SET person_cluster_id = ? WHERE id IN ({ph})",
            [int(target_id), *clean_fids],
        )
        conn.executemany(
            """
            INSERT INTO face_overrides (face_id, assigned_person_id, removed, updated_at)
            VALUES (?, ?, 0, ?)
            ON CONFLICT(face_id) DO UPDATE SET
                assigned_person_id = excluded.assigned_person_id,
                removed = 0,
                updated_at = excluded.updated_at
            """,
            [(fid, int(target_id), now) for fid in clean_fids],
        )

        rep_fid = (
            int(target_row["representative_face_id"])
            if target_row["representative_face_id"] is not None
            else clean_fids[0]
        )
        _sync_person_anchors(conn, target_ident_id, clean_fids, rep_fid, now)
        conn.execute(
            f"DELETE FROM face_recovery_dismissals WHERE identity_id = ? AND face_id IN ({ph})",
            [target_ident_id, *clean_fids],
        )

        if _mid_tx_hook is not None:
            _mid_tx_hook(conn)

        _recompute_cluster_counts(conn, int(target_id))
        updated_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (int(target_id),)
        ).fetchone()
        if updated_row and not updated_row["avatar_path"] and updated_row["representative_face_id"]:
            av = _ensure_cluster_avatar(
                conn, data_dir, int(target_id), int(updated_row["representative_face_id"]), custom_avatar=False
            )
            if av:
                conn.execute(
                    "UPDATE person_clusters SET avatar_path = ? WHERE id = ?",
                    (av, int(target_id)),
                )

        seq_after_row = conn.execute(
            "SELECT manual_edit_seq FROM identity_groups WHERE id = ?",
            (target_ident_id,),
        ).fetchone()
        seq_after = int(seq_after_row["manual_edit_seq"]) if seq_after_row else 1

        version_after = db.bump_membership_version(conn)
        snapshot = {
            "target_name": str(target_row["name"]),
            "target_manual_edit_seq_before": seq_before,
            "target_last_manual_edit_reason_before": reason_before,
            "target_manual_edit_seq_after": seq_after,
            "target_had_identity_before": prior_target_state is not None,
            "assigned_faces": [
                {
                    "face_id": int(r["id"]),
                    "photo_id": int(r["photo_id"]),
                    "sha256": str(r["sha256"]),
                    "file_path": str(r["file_path"]),
                    "prior_override": prior_overrides.get(int(r["id"])),
                    "prior_anchor": prior_anchors.get(int(r["id"])),
                }
                for r in ordered_faces
            ],
        }
        cur = conn.execute(
            """
            INSERT INTO face_assignment_history (
                target_identity_id, target_person_id,
                membership_version_before, membership_version_after,
                snapshot_json, created_at, undone_at
            ) VALUES (?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                target_ident_id,
                int(target_id),
                version_before,
                version_after,
                json.dumps(snapshot),
                now,
            ),
        )
        assignment_id = int(cur.lastrowid)
        final_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (int(target_id),)
        ).fetchone()

    (cache or _DEFAULT_SUGGESTION_CACHE).invalidate()
    res = dict(final_row)
    res["membership_version"] = version_after
    res["assignment_id"] = assignment_id
    res["assigned_count"] = len(clean_fids)
    return res


def undo_last_face_assignment(
    db: Database,
    data_dir: Path,
    *,
    expected_version: Optional[int] = None,
    cache: Optional[SuggestionCache] = None,
) -> Dict[str, Any]:
    """Persistently undo the latest unassigned-face assignment batch without overwriting unrelated edits."""
    _ensure_not_clustering(db)
    now = utc_now_iso()

    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        version_before = db.get_membership_version(conn)
        if expected_version is not None and int(expected_version) != version_before:
            raise PeopleConflictError(
                "People memberships changed. Please refresh before undoing.",
                code="stale_version",
                details={"current_version": version_before, "expected_version": expected_version},
            )

        hist = conn.execute(
            """
            SELECT id, target_identity_id, target_person_id, snapshot_json, created_at
            FROM face_assignment_history
            WHERE undone_at IS NULL
            ORDER BY id DESC LIMIT 1
            """
        ).fetchone()
        if hist is None:
            raise PeopleNotFoundError(
                "No face assignment available to undo.", code="no_assignment_to_undo"
            )

        snapshot = json.loads(hist["snapshot_json"])
        target_ident_id = str(hist["target_identity_id"])
        assigned_faces = snapshot.get("assigned_faces", [])
        assigned_fids = [int(item["face_id"]) for item in assigned_faces]
        if not assigned_fids:
            raise PeopleConflictError(
                "Cannot undo assignment safely: no face records exist in the snapshot.",
                code="undo_conflict",
            )

        ident_row = conn.execute(
            "SELECT * FROM identity_groups WHERE id = ?", (target_ident_id,)
        ).fetchone()
        if ident_row is None:
            raise PeopleConflictError(
                "Cannot undo face assignment safely: the target profile was merged or replaced.",
                code="undo_conflict",
            )

        expected_seq = int(snapshot.get("target_manual_edit_seq_after", 0))
        if int(ident_row["manual_edit_seq"]) != expected_seq:
            reason = ident_row["last_manual_edit_reason"] or "edited"
            raise PeopleConflictError(
                f"Cannot undo face assignment safely: the profile was modified afterwards ({reason}).",
                code="undo_conflict",
            )

        ph = ",".join("?" for _ in assigned_fids)
        current_rows = conn.execute(
            f"""
            SELECT f.id, f.photo_id, f.person_cluster_id, p.sha256, p.file_path
            FROM faces f
            JOIN photos p ON p.id = f.photo_id
            WHERE f.id IN ({ph})
            """,
            assigned_fids,
        ).fetchall()
        current_by_fid = {int(r["id"]): r for r in current_rows}
        if len(current_by_fid) != len(assigned_fids):
            raise PeopleConflictError(
                "Cannot undo face assignment safely: one or more assigned photos were deleted or re-indexed.",
                code="undo_conflict",
            )

        for item in assigned_faces:
            fid = int(item["face_id"])
            cur_r = current_by_fid[fid]
            if str(cur_r["sha256"]) != str(item["sha256"]):
                raise PeopleConflictError(
                    "Cannot undo face assignment safely: photo content changed at that path.",
                    code="undo_conflict",
                )

        rem_rows = conn.execute(
            f"SELECT face_id FROM face_overrides WHERE removed = 1 AND face_id IN ({ph})",
            assigned_fids,
        ).fetchall()
        if rem_rows:
            raise PeopleConflictError(
                "Cannot undo face assignment safely: one or more of those faces were subsequently removed.",
                code="undo_conflict",
            )

        assigned_clusters = {
            int(r["person_cluster_id"])
            for r in current_rows
            if r["person_cluster_id"] is not None
        }
        if len(assigned_clusters) != 1:
            raise PeopleConflictError(
                "Cannot undo face assignment safely: assigned faces no longer belong to a single profile.",
                code="undo_conflict",
            )
        target_pid = next(iter(assigned_clusters))

        other_idents = conn.execute(
            """
            SELECT DISTINCT ia.identity_id
            FROM identity_anchors ia
            JOIN faces f ON f.id = ia.face_id
            WHERE f.person_cluster_id = ? AND ia.identity_id != ?
            """,
            (target_pid, target_ident_id),
        ).fetchall()
        if other_idents:
            raise PeopleConflictError(
                "Cannot undo face assignment safely: this profile now shares anchors with another identity.",
                code="undo_conflict",
            )

        # Unassign the faces and restore prior face_overrides / identity_anchors
        conn.execute(
            f"UPDATE faces SET person_cluster_id = NULL WHERE id IN ({ph})",
            assigned_fids,
        )
        conn.execute(
            f"DELETE FROM identity_anchors WHERE face_id IN ({ph}) AND identity_id = ?",
            [*assigned_fids, target_ident_id],
        )

        for item in assigned_faces:
            fid = int(item["face_id"])
            prior_ov = item.get("prior_override")
            if prior_ov is None:
                conn.execute("DELETE FROM face_overrides WHERE face_id = ?", (fid,))
            else:
                conn.execute(
                    """
                    INSERT INTO face_overrides (face_id, assigned_person_id, removed, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(face_id) DO UPDATE SET
                        assigned_person_id = excluded.assigned_person_id,
                        removed = excluded.removed,
                        updated_at = excluded.updated_at
                    """,
                    (
                        fid,
                        prior_ov.get("assigned_person_id"),
                        int(prior_ov.get("removed") or 0),
                        prior_ov.get("updated_at") or now,
                    ),
                )
            prior_anc = item.get("prior_anchor")
            if prior_anc is not None:
                conn.execute(
                    """
                    INSERT INTO identity_anchors (face_id, identity_id, is_primary, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(face_id) DO UPDATE SET
                        identity_id = excluded.identity_id,
                        is_primary = excluded.is_primary,
                        updated_at = excluded.updated_at
                    """,
                    (
                        fid,
                        prior_anc["identity_id"],
                        int(prior_anc.get("is_primary") or 0),
                        prior_anc.get("updated_at") or now,
                    ),
                )

        remaining_anchors = conn.execute(
            "SELECT COUNT(*) FROM identity_anchors WHERE identity_id = ?",
            (target_ident_id,),
        ).fetchone()[0]
        if not snapshot.get("target_had_identity_before", True) and int(remaining_anchors) == 0:
            # Cleanly remove identity_groups row created solely for this assignment if no rejections reference it
            has_rejs = conn.execute(
                "SELECT 1 FROM face_identity_rejections WHERE identity_id = ? LIMIT 1",
                (target_ident_id,),
            ).fetchone()
            if not has_rejs:
                conn.execute("DELETE FROM identity_groups WHERE id = ?", (target_ident_id,))
            else:
                conn.execute(
                    """
                    UPDATE identity_groups
                    SET manual_edit_seq = ?, last_manual_edit_reason = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        int(snapshot.get("target_manual_edit_seq_before", 0)),
                        snapshot.get("target_last_manual_edit_reason_before"),
                        now,
                        target_ident_id,
                    ),
                )
        else:
            conn.execute(
                """
                UPDATE identity_groups
                SET manual_edit_seq = ?, last_manual_edit_reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    int(snapshot.get("target_manual_edit_seq_before", 0)),
                    snapshot.get("target_last_manual_edit_reason_before"),
                    now,
                    target_ident_id,
                ),
            )

        _recompute_cluster_counts(conn, target_pid)
        conn.execute(
            "DELETE FROM person_clusters WHERE id = ? AND face_count = 0",
            (target_pid,),
        )
        restored_target = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (target_pid,)
        ).fetchone()

        conn.execute(
            "UPDATE face_assignment_history SET undone_at = ? WHERE id = ?",
            (now, int(hist["id"])),
        )
        version_after = db.bump_membership_version(conn)
        next_undo = conn.execute(
            "SELECT 1 FROM face_assignment_history WHERE undone_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()

    (cache or _DEFAULT_SUGGESTION_CACHE).invalidate()
    return {
        "status": "undone",
        "undone_assignment_id": int(hist["id"]),
        "unassigned_count": len(assigned_fids),
        "target_person": dict(restored_target) if restored_target else None,
        "membership_version": version_after,
        "can_undo_assignment": next_undo is not None,
    }


def reject_unassigned_face(
    db: Database,
    person_id: int,
    face_id: int,
    *,
    expected_version: Optional[int] = None,
    reason: Optional[str] = None,
    cache: Optional[SuggestionCache] = None,
) -> Dict[str, Any]:
    """Durably mark an unassigned face as 'Not this person' for a target profile."""
    _ensure_not_clustering(db)
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        current_version = db.get_membership_version(conn)
        if expected_version is not None and int(expected_version) != current_version:
            raise PeopleConflictError(
                "People list changed. Please refresh and try again.",
                code="stale_version",
                details={"current_version": current_version, "expected_version": expected_version},
            )
        person_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (int(person_id),)
        ).fetchone()
        if not person_row:
            raise PeopleNotFoundError("Target person profile not found.")
        face_row = conn.execute(
            "SELECT id, person_cluster_id FROM faces WHERE id = ?", (int(face_id),)
        ).fetchone()
        if not face_row:
            raise PeopleNotFoundError("Face detection not found.")
        if face_row["person_cluster_id"] is not None:
            raise PeopleConflictError("Face is already assigned to a profile.")

        ident_id = _ensure_identity_for_person(conn, person_row, now, bump_manual_reason=None)
        conn.execute(
            """
            INSERT INTO face_identity_rejections (face_id, identity_id, reason, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(face_id, identity_id) DO UPDATE SET
                reason = COALESCE(excluded.reason, face_identity_rejections.reason),
                created_at = excluded.created_at
            """,
            (int(face_id), ident_id, reason, now),
        )
        rej_row = conn.execute(
            "SELECT id FROM face_identity_rejections WHERE face_id = ? AND identity_id = ?",
            (int(face_id), ident_id),
        ).fetchone()
        conn.execute(
            "DELETE FROM face_recovery_dismissals WHERE face_id = ? AND identity_id = ?",
            (int(face_id), ident_id),
        )
        new_version = db.bump_membership_version(conn)

    (cache or _DEFAULT_SUGGESTION_CACHE).invalidate()
    return {
        "status": "rejected",
        "rejection_id": int(rej_row["id"]),
        "person_id": int(person_id),
        "face_id": int(face_id),
        "membership_version": new_version,
    }


def dismiss_unassigned_face(
    db: Database,
    person_id: int,
    face_id: int,
    *,
    expected_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Temporarily hide an unassigned face from ranked matches for a target profile ('Later')."""
    _ensure_not_clustering(db)
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        current_version = db.get_membership_version(conn)
        if expected_version is not None and int(expected_version) != current_version:
            raise PeopleConflictError(
                "People list changed. Please refresh and try again.",
                code="stale_version",
                details={"current_version": current_version, "expected_version": expected_version},
            )
        person_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (int(person_id),)
        ).fetchone()
        if not person_row:
            raise PeopleNotFoundError("Target person profile not found.")
        face_row = conn.execute(
            "SELECT id FROM faces WHERE id = ?", (int(face_id),)
        ).fetchone()
        if not face_row:
            raise PeopleNotFoundError("Face detection not found.")
        ident_id = _ensure_identity_for_person(conn, person_row, now, bump_manual_reason=None)
        conn.execute(
            """
            INSERT INTO face_recovery_dismissals (face_id, identity_id, membership_version, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(face_id, identity_id) DO UPDATE SET
                membership_version = excluded.membership_version,
                created_at = excluded.created_at
            """,
            (int(face_id), ident_id, current_version, now),
        )
        return {
            "status": "dismissed",
            "person_id": int(person_id),
            "face_id": int(face_id),
            "membership_version": current_version,
        }


def restore_dismissed_unassigned_faces(db: Database, person_id: int) -> Dict[str, Any]:
    """Clear temporary 'Later' dismissals for unassigned faces on person_id."""
    with db.write_tx() as conn:
        row = conn.execute(
            "SELECT id FROM person_clusters WHERE id = ?", (int(person_id),)
        ).fetchone()
        if not row:
            raise PeopleNotFoundError("Target person profile not found.")
        ident_id = _get_person_identity_id(conn, int(person_id))
        if not ident_id:
            return {"status": "restored", "person_id": int(person_id), "restored_count": 0}
        cur = conn.execute(
            "DELETE FROM face_recovery_dismissals WHERE identity_id = ?",
            (ident_id,),
        )
        return {
            "status": "restored",
            "person_id": int(person_id),
            "restored_count": int(cur.rowcount),
        }


def list_face_rejections(db: Database, person_id: int) -> List[Dict[str, Any]]:
    """List durable 'Not this person' face rejections for person_id."""
    conn = db.get_conn()
    row = conn.execute(
        "SELECT id FROM person_clusters WHERE id = ?", (int(person_id),)
    ).fetchone()
    if not row:
        raise PeopleNotFoundError("Target person profile not found.")
    ident_id = _get_person_identity_id(conn, int(person_id))
    if not ident_id:
        return []
    rows = conn.execute(
        """
        SELECT r.id, r.face_id, r.reason, r.created_at,
               f.photo_id, f.det_score, p.file_name, p.thumbnail_path
        FROM face_identity_rejections r
        JOIN faces f ON f.id = r.face_id
        JOIN photos p ON p.id = f.photo_id
        WHERE r.identity_id = ? AND p.ingest_status = 'indexed'
        ORDER BY r.id DESC
        """,
        (ident_id,),
    ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "face_id": int(r["face_id"]),
            "photo_id": int(r["photo_id"]),
            "file_name": str(r["file_name"]),
            "face_url": f"/api/media/face/{r['face_id']}",
            "thumbnail_url": f"/api/media/thumb/{r['photo_id']}" if r["thumbnail_path"] else None,
            "reason": r["reason"],
            "created_at": str(r["created_at"]),
        }
        for r in rows
    ]


def delete_face_rejection(
    db: Database,
    person_id: int,
    rejection_id: int,
    *,
    cache: Optional[SuggestionCache] = None,
) -> Dict[str, Any]:
    """Restore a rejected unassigned face back to eligibility for person_id."""
    _ensure_not_clustering(db)
    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        row = conn.execute(
            "SELECT id FROM person_clusters WHERE id = ?", (int(person_id),)
        ).fetchone()
        if not row:
            raise PeopleNotFoundError("Target person profile not found.")
        ident_id = _get_person_identity_id(conn, int(person_id))
        if not ident_id:
            raise PeopleNotFoundError("Face rejection not found.")
        cur = conn.execute(
            "DELETE FROM face_identity_rejections WHERE id = ? AND identity_id = ?",
            (int(rejection_id), ident_id),
        )
        if cur.rowcount == 0:
            raise PeopleNotFoundError("Face rejection not found.")
        new_version = db.bump_membership_version(conn)

    (cache or _DEFAULT_SUGGESTION_CACHE).invalidate()
    return {
        "status": "deleted",
        "rejection_id": int(rejection_id),
        "person_id": int(person_id),
        "membership_version": new_version,
    }
