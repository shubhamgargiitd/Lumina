from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import math
import os
from pathlib import Path
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import uuid

import numpy as np
from PIL import Image, ImageOps

from backend.db import Database, blob_to_vector, utc_now_iso, vector_to_blob

logger = logging.getLogger(__name__)

AVATAR_SIZE_PX = 256
AVATAR_PADDING = 0.25
FACE_CROP_SIZE_PX = 160


class PeopleError(Exception):
    def __init__(
        self,
        detail: str,
        *,
        status_code: int = 400,
        code: str = "people_error",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.code = code
        self.details = details or {}


class PeopleValidationError(PeopleError):
    def __init__(self, detail: str, *, code: str = "validation_error", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(detail, status_code=400, code=code, details=details)


class PeopleNotFoundError(PeopleError):
    def __init__(self, detail: str, *, code: str = "not_found", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(detail, status_code=404, code=code, details=details)


class PeopleConflictError(PeopleError):
    def __init__(self, detail: str, *, code: str = "conflict", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(detail, status_code=409, code=code, details=details)


def _ensure_not_clustering(db: Database) -> None:
    if db.is_clustering_active():
        raise PeopleConflictError(
            "Face clustering is currently updating profiles. Please wait a moment and refresh.",
            code="clustering_active",
        )


def _table_exists(conn: Any, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _pick_best_face(face_rows: Sequence[Any]) -> Optional[Any]:
    if not face_rows:
        return None
    return max(
        face_rows,
        key=lambda f: float(f["det_score"])
        * math.sqrt(max(1e-6, float(f["bbox_x2"] - f["bbox_x1"]) * float(f["bbox_y2"] - f["bbox_y1"]))),
    )


def _compute_centroid(face_rows: Sequence[Any]) -> Optional[bytes]:
    vecs: List[np.ndarray] = []
    expected_dim: Optional[int] = None
    for row in face_rows:
        blob = row["embedding"]
        if not blob:
            continue
        vec = blob_to_vector(blob)
        if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
            continue
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0:
            continue
        if expected_dim is None:
            expected_dim = int(vec.shape[0])
        elif int(vec.shape[0]) != expected_dim:
            continue
        vecs.append(vec / norm)
    if not vecs:
        return None
    centroid = np.mean(np.vstack(vecs), axis=0)
    c_norm = float(np.linalg.norm(centroid))
    if c_norm <= 0.0 or not np.all(np.isfinite(centroid)):
        return None
    return vector_to_blob(centroid / c_norm)


def _recompute_cluster_counts(conn: Any, person_id: int) -> None:
    row = conn.execute(
        """
        SELECT COUNT(*) AS face_count, COUNT(DISTINCT photo_id) AS photo_count
        FROM faces
        WHERE person_cluster_id = ?
        """,
        (person_id,),
    ).fetchone()
    face_count = int(row["face_count"]) if row else 0
    photo_count = int(row["photo_count"]) if row else 0

    cluster_row = conn.execute(
        "SELECT representative_face_id FROM person_clusters WHERE id = ?",
        (person_id,),
    ).fetchone()
    rep_face_id = cluster_row["representative_face_id"] if cluster_row else None

    face_rows = conn.execute(
        """
        SELECT id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding
        FROM faces
        WHERE person_cluster_id = ?
        ORDER BY det_score DESC, id ASC
        """,
        (person_id,),
    ).fetchall()
    member_ids = {int(f["id"]) for f in face_rows}
    if rep_face_id is None or int(rep_face_id) not in member_ids:
        best = _pick_best_face(face_rows)
        rep_face_id = int(best["id"]) if best else None
    centroid_blob = _compute_centroid(face_rows)

    conn.execute(
        """
        UPDATE person_clusters
        SET face_count = ?, photo_count = ?, representative_face_id = ?,
            centroid_embedding = COALESCE(?, centroid_embedding), updated_at = ?
        WHERE id = ?
        """,
        (face_count, photo_count, rep_face_id, centroid_blob, utc_now_iso(), person_id),
    )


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


def _get_person_identity_id(conn: Any, person_id: int) -> Optional[str]:
    rows = conn.execute(
        """
        SELECT ia.identity_id, COUNT(*) AS cnt
        FROM identity_anchors ia
        JOIN faces f ON f.id = ia.face_id
        WHERE f.person_cluster_id = ?
        GROUP BY ia.identity_id
        ORDER BY cnt DESC, ia.identity_id ASC
        """,
        (person_id,),
    ).fetchall()
    if rows:
        return str(rows[0]["identity_id"])
    row = conn.execute(
        """
        SELECT id FROM identity_groups
        WHERE last_resolved_pid = ? AND needs_review = 0
        ORDER BY updated_at DESC, id ASC LIMIT 1
        """,
        (person_id,),
    ).fetchone()
    return str(row["id"]) if row else None


def _sync_person_anchors(
    conn: Any,
    identity_id: str,
    face_ids: Iterable[int],
    primary_face_id: Optional[int],
    now: str,
) -> None:
    fids = [int(fid) for fid in face_ids]
    if not fids:
        return
    conn.executemany(
        """
        INSERT INTO identity_anchors (face_id, identity_id, is_primary, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(face_id) DO UPDATE SET
            identity_id = excluded.identity_id,
            is_primary = excluded.is_primary,
            updated_at = excluded.updated_at
        """,
        [
            (fid, identity_id, 1 if primary_face_id is not None and fid == int(primary_face_id) else 0, now)
            for fid in fids
        ],
    )


def _ensure_identity_for_person(
    conn: Any,
    person_row: Any,
    now: str,
    *,
    bump_manual_reason: Optional[str] = None,
) -> str:
    person_id = int(person_row["id"])
    ident_id = _get_person_identity_id(conn, person_id)
    face_rows = conn.execute(
        "SELECT id FROM faces WHERE person_cluster_id = ? ORDER BY det_score DESC, id ASC",
        (person_id,),
    ).fetchall()
    face_ids = [int(r["id"]) for r in face_rows]
    rep_face_id = person_row["representative_face_id"] or (face_ids[0] if face_ids else None)

    if ident_id is None:
        ident_id = f"ident_{uuid.uuid4().hex[:16]}"
        manual_seq = 1 if bump_manual_reason else 0
        conn.execute(
            """
            INSERT INTO identity_groups (
                id, custom_name, preferred_name, custom_avatar_face_id,
                preferred_avatar_face_id, custom_avatar_path, needs_review,
                review_reason, last_resolved_pid, manual_edit_seq,
                last_manual_edit_reason, created_at, updated_at
            ) VALUES (?, ?, ?, NULL, ?, NULL, 0, NULL, ?, ?, ?, ?, ?)
            """,
            (
                ident_id,
                person_row["name"] if person_row["is_user_named"] else None,
                person_row["name"],
                rep_face_id,
                person_id,
                manual_seq,
                bump_manual_reason,
                now,
                now,
            ),
        )
    else:
        if bump_manual_reason:
            conn.execute(
                """
                UPDATE identity_groups
                SET last_resolved_pid = ?,
                    manual_edit_seq = manual_edit_seq + 1,
                    last_manual_edit_reason = ?,
                    needs_review = 0,
                    review_reason = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (person_id, bump_manual_reason, now, ident_id),
            )
        else:
            conn.execute(
                """
                UPDATE identity_groups
                SET last_resolved_pid = ?, needs_review = 0, review_reason = NULL, updated_at = ?
                WHERE id = ?
                """,
                (person_id, now, ident_id),
            )

    _sync_person_anchors(conn, ident_id, face_ids, rep_face_id, now)
    return ident_id


def _snapshot_identity_state(conn: Any, person_id: int) -> Optional[Dict[str, Any]]:
    ident_id = _get_person_identity_id(conn, person_id)
    if ident_id is None:
        return None
    row = conn.execute("SELECT * FROM identity_groups WHERE id = ?", (ident_id,)).fetchone()
    if row is None:
        return None
    anchors = conn.execute(
        "SELECT face_id, is_primary FROM identity_anchors WHERE identity_id = ? ORDER BY is_primary DESC, face_id ASC",
        (ident_id,),
    ).fetchall()
    return {
        "identity": dict(row),
        "anchors": [{"face_id": int(a["face_id"]), "is_primary": int(a["is_primary"])} for a in anchors],
    }


def _restore_identity_state(
    conn: Any,
    data_dir: Path,
    restored_pid: int,
    surviving_fids: List[int],
    prior_state: Optional[Dict[str, Any]],
    now: str,
) -> None:
    if not prior_state:
        return
    ident = prior_state["identity"]
    ident_id = ident["id"]
    surviving_set = set(surviving_fids)
    custom_avatar_fid = ident.get("custom_avatar_face_id")
    if custom_avatar_fid is not None and int(custom_avatar_fid) not in surviving_set:
        custom_avatar_fid = None
    preferred_avatar_fid = ident.get("preferred_avatar_face_id")
    if preferred_avatar_fid is not None and int(preferred_avatar_fid) not in surviving_set:
        preferred_avatar_fid = surviving_fids[0] if surviving_fids else None

    custom_avatar_path = None
    if custom_avatar_fid is not None:
        custom_avatar_path = f"person_{restored_pid}.webp"
        face_row = conn.execute(
            """
            SELECT f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2, p.file_path
            FROM faces f JOIN photos p ON p.id = f.photo_id
            WHERE f.id = ?
            """,
            (int(custom_avatar_fid),),
        ).fetchone()
        if face_row:
            _crop_face_to_webp(
                Path(face_row["file_path"]),
                (
                    float(face_row["bbox_x1"]),
                    float(face_row["bbox_y1"]),
                    float(face_row["bbox_x2"]),
                    float(face_row["bbox_y2"]),
                ),
                data_dir / "avatars" / custom_avatar_path,
            )

    conn.execute(
        """
        INSERT INTO identity_groups (
            id, custom_name, preferred_name, custom_avatar_face_id,
            preferred_avatar_face_id, custom_avatar_path, needs_review,
            review_reason, last_resolved_pid, manual_edit_seq,
            last_manual_edit_reason, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            custom_name = excluded.custom_name,
            preferred_name = excluded.preferred_name,
            custom_avatar_face_id = excluded.custom_avatar_face_id,
            preferred_avatar_face_id = excluded.preferred_avatar_face_id,
            custom_avatar_path = excluded.custom_avatar_path,
            needs_review = 0,
            review_reason = NULL,
            last_resolved_pid = excluded.last_resolved_pid,
            manual_edit_seq = excluded.manual_edit_seq,
            last_manual_edit_reason = excluded.last_manual_edit_reason,
            updated_at = excluded.updated_at
        """,
        (
            ident_id,
            ident.get("custom_name"),
            ident.get("preferred_name"),
            custom_avatar_fid,
            preferred_avatar_fid,
            custom_avatar_path,
            restored_pid,
            int(ident.get("manual_edit_seq") or 0),
            ident.get("last_manual_edit_reason"),
            ident.get("created_at") or now,
            now,
        ),
    )

    anchor_items = [
        (a["face_id"], a["is_primary"])
        for a in prior_state.get("anchors", [])
        if int(a["face_id"]) in surviving_set
    ]
    if not anchor_items and surviving_fids:
        anchor_items = [(fid, 1 if idx == 0 else 0) for idx, fid in enumerate(surviving_fids)]
    conn.executemany(
        """
        INSERT INTO identity_anchors (face_id, identity_id, is_primary, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(face_id) DO UPDATE SET
            identity_id = excluded.identity_id,
            is_primary = excluded.is_primary,
            updated_at = excluded.updated_at
        """,
        [(fid, ident_id, prim, now) for fid, prim in anchor_items],
    )


def _sample_faces_for_cluster(conn: Any, person_id: int, limit: int = 6) -> List[Dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT f.id, f.photo_id, f.det_score, p.thumbnail_path
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        WHERE f.person_cluster_id = ?
        ORDER BY f.det_score DESC, f.id ASC
        """,
        (person_id,),
    ).fetchall()
    picked: List[Dict[str, Any]] = []
    seen_photos: Set[int] = set()
    # Prefer distinct photos first so sample faces show varied appearances
    for r in rows:
        pid = int(r["photo_id"])
        if pid in seen_photos:
            continue
        seen_photos.add(pid)
        picked.append(
            {
                "id": int(r["id"]),
                "photo_id": pid,
                "det_score": float(r["det_score"]),
                "face_url": f"/api/media/face/{r['id']}",
                "thumbnail_url": f"/api/media/thumb/{pid}" if r["thumbnail_path"] else None,
            }
        )
        if len(picked) >= limit:
            return picked
    for r in rows:
        fid = int(r["id"])
        if any(item["id"] == fid for item in picked):
            continue
        pid = int(r["photo_id"])
        picked.append(
            {
                "id": fid,
                "photo_id": pid,
                "det_score": float(r["det_score"]),
                "face_url": f"/api/media/face/{fid}",
                "thumbnail_url": f"/api/media/thumb/{pid}" if r["thumbnail_path"] else None,
            }
        )
        if len(picked) >= limit:
            break
    return picked


def get_people_overview(db: Database) -> Dict[str, Any]:
    rows, unassigned = db.list_people()
    conn = db.get_conn()
    version = db.get_membership_version(conn)

    latest_row = conn.execute(
        "SELECT id, snapshot_json, created_at FROM merge_history WHERE undone_at IS NULL ORDER BY id DESC LIMIT 1"
    ).fetchone()
    latest_merge = None
    if latest_row:
        try:
            snap = json.loads(latest_row["snapshot_json"])
            latest_merge = {
                "merge_id": int(latest_row["id"]),
                "target_name": str(snap["target"]["name"]),
                "source_count": len(snap.get("sources", [])),
                "created_at": str(latest_row["created_at"]),
            }
        except Exception:
            latest_merge = None

    unresolved_row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM identity_groups WHERE needs_review = 1"
    ).fetchone()
    unresolved_decisions = int(unresolved_row["cnt"]) if unresolved_row else 0

    latest_assign_row = None
    if _table_exists(conn, "face_assignment_history"):
        latest_assign_row = conn.execute(
            "SELECT id, snapshot_json, created_at FROM face_assignment_history WHERE undone_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
    latest_assignment = None
    if latest_assign_row:
        try:
            a_snap = json.loads(latest_assign_row["snapshot_json"])
            latest_assignment = {
                "assignment_id": int(latest_assign_row["id"]),
                "target_name": str(a_snap["target_name"]),
                "assigned_count": len(a_snap.get("assigned_faces", [])),
                "created_at": str(latest_assign_row["created_at"]),
            }
        except Exception:
            latest_assignment = None

    rep_rows = conn.execute(
        """
        WITH per_photo AS (
            SELECT f.person_cluster_id,
                   f.id AS face_id,
                   f.photo_id,
                   f.det_score,
                   ROW_NUMBER() OVER (
                       PARTITION BY f.person_cluster_id, f.photo_id
                       ORDER BY f.det_score DESC, f.id ASC
                   ) AS photo_rn
            FROM faces f
            WHERE f.person_cluster_id IS NOT NULL
        ),
        ranked AS (
            SELECT person_cluster_id,
                   face_id,
                   ROW_NUMBER() OVER (
                       PARTITION BY person_cluster_id
                       ORDER BY det_score DESC, face_id ASC
                   ) AS person_rn
            FROM per_photo
            WHERE photo_rn = 1
        )
        SELECT person_cluster_id, face_id
        FROM ranked
        WHERE person_rn <= 4
        ORDER BY person_cluster_id ASC, person_rn ASC
        """
    ).fetchall()
    samples_by_person: Dict[int, List[str]] = defaultdict(list)
    for r in rep_rows:
        samples_by_person[int(r["person_cluster_id"])].append(f"/api/media/face/{r['face_id']}")

    items = []
    for r in rows:
        item = dict(r)
        item["sample_face_urls"] = samples_by_person.get(int(r["id"]), [])
        items.append(item)

    return {
        "items": items,
        "unassigned_faces": unassigned,
        "membership_version": version,
        "can_undo_merge": latest_merge is not None,
        "latest_merge": latest_merge,
        "can_undo_assignment": latest_assignment is not None,
        "latest_assignment": latest_assignment,
        "unresolved_decisions": unresolved_decisions,
    }


def rename_person(db: Database, person_id: int, name: str) -> Optional[Dict[str, Any]]:
    """Rename a person cluster and persist the rename override independently of cluster ID."""
    _ensure_not_clustering(db)
    clean_name = name.strip()
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        existing = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (person_id,)
        ).fetchone()
        if not existing:
            return None

        conn.execute(
            """
            UPDATE person_clusters
            SET name = ?, is_user_named = 1, updated_at = ?
            WHERE id = ?
            """,
            (clean_name, now, person_id),
        )
        updated_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (person_id,)
        ).fetchone()
        ident_id = _ensure_identity_for_person(
            conn, updated_row, now, bump_manual_reason="renamed"
        )
        conn.execute(
            """
            UPDATE identity_groups
            SET custom_name = ?, preferred_name = ?, updated_at = ?
            WHERE id = ?
            """,
            (clean_name, clean_name, now, ident_id),
        )

        anchor_row = conn.execute(
            "SELECT id FROM faces WHERE person_cluster_id = ? ORDER BY det_score DESC, id ASC LIMIT 1",
            (person_id,),
        ).fetchone()
        anchor_face_id = int(anchor_row["id"]) if anchor_row else None
        conn.execute(
            """
            INSERT INTO person_overrides (
                person_id, anchor_face_id, custom_name, migrated_to_identity_id, updated_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(person_id) DO UPDATE SET
                anchor_face_id = COALESCE(person_overrides.anchor_face_id, excluded.anchor_face_id),
                custom_name = excluded.custom_name,
                migrated_to_identity_id = excluded.migrated_to_identity_id,
                updated_at = excluded.updated_at
            """,
            (person_id, anchor_face_id, clean_name, ident_id, now),
        )
        db.bump_membership_version(conn)
        row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (person_id,)
        ).fetchone()
        return dict(row) if row else None


def _validate_merge_selection(target_id: int, source_ids: Sequence[int]) -> List[int]:
    if not source_ids:
        raise PeopleValidationError("Select at least one source person to merge.")
    seen: Set[int] = set()
    clean_sources: List[int] = []
    for raw_sid in source_ids:
        sid = int(raw_sid)
        if sid == int(target_id):
            raise PeopleValidationError("Target person cannot also be selected as a source.")
        if sid in seen:
            raise PeopleValidationError(f"Duplicate source person ID {sid} in selection.")
        seen.add(sid)
        clean_sources.append(sid)
    return clean_sources


def _detect_merge_conflicts(
    conn: Any, selected_ids: Sequence[int]
) -> Dict[str, Any]:
    placeholders = ",".join("?" for _ in selected_ids)
    co_rows = conn.execute(
        f"""
        SELECT f.photo_id, p.file_name,
               COUNT(DISTINCT f.person_cluster_id) AS profile_count,
               GROUP_CONCAT(DISTINCT pc.name) AS profile_names
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        JOIN person_clusters pc ON pc.id = f.person_cluster_id
        WHERE f.person_cluster_id IN ({placeholders})
        GROUP BY f.photo_id
        HAVING COUNT(DISTINCT f.person_cluster_id) > 1
        ORDER BY f.photo_id ASC
        """,
        list(selected_ids),
    ).fetchall()
    co_photos = [
        {
            "photo_id": int(r["photo_id"]),
            "file_name": str(r["file_name"]),
            "profile_names": str(r["profile_names"] or "").split(","),
        }
        for r in co_rows
    ]

    rejected_pairs: List[Dict[str, Any]] = []
    if _table_exists(conn, "person_pair_rejections"):
        ident_by_pid: Dict[int, str] = {}
        for pid in selected_ids:
            ident = _get_person_identity_id(conn, int(pid))
            if ident:
                ident_by_pid[int(pid)] = ident
        if len(ident_by_pid) >= 2:
            ident_list = sorted(set(ident_by_pid.values()))
            i_ph = ",".join("?" for _ in ident_list)
            rej_rows = conn.execute(
                f"""
                SELECT id, identity_a, identity_b, reason, created_at
                FROM person_pair_rejections
                WHERE identity_a IN ({i_ph}) AND identity_b IN ({i_ph})
                """,
                [*ident_list, *ident_list],
            ).fetchall()
            for r in rej_rows:
                rejected_pairs.append(dict(r))

    return {
        "co_occurring_photo_count": len(co_photos),
        "co_occurring_photos": co_photos[:12],
        "rejected_pair_count": len(rejected_pairs),
        "rejected_pairs": rejected_pairs,
    }


def preview_batch_merge(
    db: Database,
    target_id: int,
    source_ids: Sequence[int],
    expected_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute distinct photo union, sample faces, and conflicts for a planned merge."""
    _ensure_not_clustering(db)
    clean_sources = _validate_merge_selection(target_id, source_ids)
    conn = db.get_conn()
    current_version = db.get_membership_version(conn)
    if expected_version is not None and expected_version != current_version:
        raise PeopleConflictError(
            "People list changed while selecting profiles. Please refresh and try again.",
            code="stale_version",
            details={"current_version": current_version, "expected_version": expected_version},
        )

    all_ids = [int(target_id), *clean_sources]
    placeholders = ",".join("?" for _ in all_ids)
    rows = conn.execute(
        f"SELECT * FROM person_clusters WHERE id IN ({placeholders})",
        all_ids,
    ).fetchall()
    by_id = {int(r["id"]): dict(r) for r in rows}
    missing = [pid for pid in all_ids if pid not in by_id]
    if missing:
        raise PeopleNotFoundError(
            f"Selected profile(s) no longer exist: {missing}. Refresh the People view.",
            code="missing_profile",
        )

    union_row = conn.execute(
        f"""
        SELECT COUNT(DISTINCT photo_id) AS distinct_photos,
               COUNT(*) AS total_faces
        FROM faces
        WHERE person_cluster_id IN ({placeholders})
        """,
        all_ids,
    ).fetchone()
    distinct_photo_count = int(union_row["distinct_photos"]) if union_row else 0
    total_face_count = int(union_row["total_faces"]) if union_row else 0

    conflicts = _detect_merge_conflicts(conn, all_ids)

    def _profile_summary(pid: int) -> Dict[str, Any]:
        c = by_id[pid]
        return {
            "id": pid,
            "name": c["name"],
            "is_user_named": bool(c["is_user_named"]),
            "avatar_url": f"/api/media/avatar/{pid}" if c.get("avatar_path") else None,
            "face_count": int(c["face_count"]),
            "photo_count": int(c["photo_count"]),
            "sample_faces": _sample_faces_for_cluster(conn, pid, limit=6),
        }

    return {
        "target": _profile_summary(int(target_id)),
        "sources": [_profile_summary(sid) for sid in clean_sources],
        "distinct_photo_count": distinct_photo_count,
        "total_face_count": total_face_count,
        "membership_version": current_version,
        "co_occurring_photo_count": conflicts["co_occurring_photo_count"],
        "co_occurring_photos": conflicts["co_occurring_photos"],
        "rejected_pair_count": conflicts["rejected_pair_count"],
        "requires_extra_confirmation": bool(
            conflicts["co_occurring_photo_count"] > 0 or conflicts["rejected_pair_count"] > 0
        ),
    }


def _record_merge_history(
    conn: Any,
    target_identity_id: str,
    target_person_id: int,
    version_before: int,
    version_after: int,
    snapshot: Dict[str, Any],
    now: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO merge_history (
            target_identity_id, target_person_id,
            membership_version_before, membership_version_after,
            snapshot_json, created_at, undone_at
        ) VALUES (?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            target_identity_id,
            target_person_id,
            version_before,
            version_after,
            json.dumps(snapshot),
            now,
        ),
    )
    return int(cur.lastrowid)


def batch_merge_people(
    db: Database,
    target_id: int,
    source_ids: Sequence[int],
    *,
    expected_version: Optional[int] = None,
    confirm_cooccurrence: bool = False,
    confirm_rejected: bool = False,
) -> Dict[str, Any]:
    """Atomically merge multiple source profiles into one target profile."""
    _ensure_not_clustering(db)
    clean_sources = _validate_merge_selection(target_id, source_ids)
    target_id = int(target_id)
    now = utc_now_iso()

    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        version_before = db.get_membership_version(conn)
        if expected_version is not None and expected_version != version_before:
            raise PeopleConflictError(
                "People list changed while selecting profiles. Please refresh and try again.",
                code="stale_version",
                details={"current_version": version_before, "expected_version": expected_version},
            )

        all_ids = [target_id, *clean_sources]
        placeholders = ",".join("?" for _ in all_ids)
        rows = conn.execute(
            f"SELECT * FROM person_clusters WHERE id IN ({placeholders})",
            all_ids,
        ).fetchall()
        by_id = {int(r["id"]): r for r in rows}
        missing = [pid for pid in all_ids if pid not in by_id]
        if missing:
            raise PeopleNotFoundError(
                f"Selected profile(s) no longer exist: {missing}. Refresh the People view.",
                code="missing_profile",
            )

        conflicts = _detect_merge_conflicts(conn, all_ids)
        if conflicts["co_occurring_photo_count"] > 0 and not confirm_cooccurrence:
            raise PeopleConflictError(
                f"{conflicts['co_occurring_photo_count']} photo(s) contain faces from more than one selected profile. Confirm co-occurring faces to proceed.",
                code="cooccurrence_conflict",
                details=conflicts,
            )
        if conflicts["rejected_pair_count"] > 0 and not confirm_rejected:
            raise PeopleConflictError(
                "Selection includes a pair previously marked as 'Different people'. Extra confirmation is required.",
                code="rejected_pair_conflict",
                details=conflicts,
            )

        faces_by_cluster: Dict[int, List[int]] = {pid: [] for pid in all_ids}
        face_rows = conn.execute(
            f"""
            SELECT id, person_cluster_id
            FROM faces
            WHERE person_cluster_id IN ({placeholders})
            ORDER BY det_score DESC, id ASC
            """,
            all_ids,
        ).fetchall()
        for fr in face_rows:
            faces_by_cluster[int(fr["person_cluster_id"])].append(int(fr["id"]))

        target_row = by_id[target_id]
        target_prior_ident = _snapshot_identity_state(conn, target_id)
        sources_snapshot: List[Dict[str, Any]] = []
        source_ident_ids_to_prune: Set[str] = set()
        for sid in clean_sources:
            s_row = by_id[sid]
            s_prior = _snapshot_identity_state(conn, sid)
            if s_prior is not None:
                source_ident_ids_to_prune.add(str(s_prior["identity"]["id"]))
            sources_snapshot.append(
                {
                    "original_person_id": sid,
                    "name": str(s_row["name"]),
                    "is_user_named": bool(s_row["is_user_named"]),
                    "representative_face_id": (
                        int(s_row["representative_face_id"])
                        if s_row["representative_face_id"] is not None
                        else None
                    ),
                    "avatar_path": s_row["avatar_path"],
                    "face_ids": faces_by_cluster[sid],
                    "prior_identity_state": s_prior,
                }
            )

        # Clear any conflicting rejections that were explicitly confirmed
        cleared_rejections = conflicts["rejected_pairs"]
        if cleared_rejections and _table_exists(conn, "person_pair_rejections"):
            rej_ids = [(int(r["id"]),) for r in cleared_rejections]
            conn.executemany("DELETE FROM person_pair_rejections WHERE id = ?", rej_ids)

        # Ensure/update stable identity for target
        target_ident_id = _ensure_identity_for_person(
            conn, target_row, now, bump_manual_reason="merged"
        )
        source_ident_ids_to_prune.discard(target_ident_id)

        all_merged_fids = [fid for pid in all_ids for fid in faces_by_cluster[pid]]
        rep_fid = (
            int(target_row["representative_face_id"])
            if target_row["representative_face_id"] is not None
            else (faces_by_cluster[target_id][0] if faces_by_cluster[target_id] else None)
        )
        _sync_person_anchors(conn, target_ident_id, all_merged_fids, rep_fid, now)

        if source_ident_ids_to_prune:
            s_ph = ",".join("?" for _ in source_ident_ids_to_prune)
            conn.execute(
                f"""
                DELETE FROM identity_groups
                WHERE id IN ({s_ph})
                  AND id NOT IN (SELECT DISTINCT identity_id FROM identity_anchors)
                """,
                list(source_ident_ids_to_prune),
            )

        # Move all source faces onto target_id (preserving target's name, is_user_named, avatar_path, representative_face_id)
        src_ph = ",".join("?" for _ in clean_sources)
        conn.execute(
            f"UPDATE faces SET person_cluster_id = ? WHERE person_cluster_id IN ({src_ph})",
            [target_id, *clean_sources],
        )
        # Ensure none of the moved faces remain marked removed
        moved_fids = [fid for sid in clean_sources for fid in faces_by_cluster[sid]]
        if moved_fids:
            conn.executemany(
                """
                INSERT INTO face_overrides (face_id, assigned_person_id, removed, updated_at)
                VALUES (?, ?, 0, ?)
                ON CONFLICT(face_id) DO UPDATE SET
                    assigned_person_id = excluded.assigned_person_id,
                    removed = 0,
                    updated_at = excluded.updated_at
                """,
                [(fid, target_id, now) for fid in moved_fids],
            )

        conn.execute(
            f"DELETE FROM person_clusters WHERE id IN ({src_ph})",
            clean_sources,
        )
        _recompute_cluster_counts(conn, target_id)

        # Preserve target name & preferred avatar on identity_groups
        conn.execute(
            """
            UPDATE identity_groups
            SET preferred_name = COALESCE(custom_name, ?),
                preferred_avatar_face_id = COALESCE(custom_avatar_face_id, preferred_avatar_face_id, ?),
                last_resolved_pid = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (str(target_row["name"]), rep_fid, target_id, now, target_ident_id),
        )

        # Also clean up legacy person_overrides pointing to deleted source_ids so old rows stay marked migrated
        if source_ident_ids_to_prune:
            conn.execute(
                f"UPDATE person_overrides SET migrated_to_identity_id = ? WHERE person_id IN ({src_ph})",
                [target_ident_id, *clean_sources],
            )
        conn.execute(
            """
            INSERT INTO person_overrides (
                person_id, anchor_face_id, migrated_to_identity_id, updated_at
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(person_id) DO UPDATE SET
                anchor_face_id = COALESCE(person_overrides.anchor_face_id, excluded.anchor_face_id),
                migrated_to_identity_id = excluded.migrated_to_identity_id,
                updated_at = excluded.updated_at
            """,
            (target_id, rep_fid, target_ident_id, now),
        )

        after_seq_row = conn.execute(
            "SELECT manual_edit_seq FROM identity_groups WHERE id = ?",
            (target_ident_id,),
        ).fetchone()
        seq_after = int(after_seq_row["manual_edit_seq"]) if after_seq_row else 0

        version_after = db.bump_membership_version(conn)
        snapshot = {
            "target": {
                "original_person_id": target_id,
                "name": str(target_row["name"]),
                "is_user_named": bool(target_row["is_user_named"]),
                "representative_face_id": (
                    int(target_row["representative_face_id"])
                    if target_row["representative_face_id"] is not None
                    else None
                ),
                "avatar_path": target_row["avatar_path"],
                "face_ids": faces_by_cluster[target_id],
                "prior_identity_state": target_prior_ident,
            },
            "sources": sources_snapshot,
            "merged_face_ids": all_merged_fids,
            "cleared_rejections": cleared_rejections,
            "target_manual_edit_seq_after": seq_after,
        }
        merge_id = _record_merge_history(
            conn,
            target_ident_id,
            target_id,
            version_before,
            version_after,
            snapshot,
            now,
        )

        updated_target = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (target_id,)
        ).fetchone()
        res = dict(updated_target)
        res["membership_version"] = version_after
        res["merge_id"] = merge_id
        res["merged_sources_count"] = len(clean_sources)
        return res


def merge_people(db: Database, source_id: int, target_id: int) -> Optional[Dict[str, Any]]:
    """Merge source_id person cluster into target_id and persist the merge override."""
    if source_id == target_id:
        row = db.get_conn().execute(
            "SELECT * FROM person_clusters WHERE id = ?", (target_id,)
        ).fetchone()
        return dict(row) if row else None
    try:
        return batch_merge_people(
            db,
            target_id,
            [source_id],
            expected_version=None,
            confirm_cooccurrence=True,
            confirm_rejected=True,
        )
    except PeopleNotFoundError:
        return None


def _ensure_cluster_avatar(
    conn: Any,
    data_dir: Path,
    person_id: int,
    rep_face_id: Optional[int],
    custom_avatar: bool = False,
) -> Optional[str]:
    if rep_face_id is None:
        return None
    avatars_dir = data_dir / "avatars"
    filename = f"person_{person_id}.webp" if custom_avatar else f"face_{rep_face_id}.webp"
    dest = avatars_dir / filename
    if not dest.is_file():
        face = conn.execute(
            """
            SELECT f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2, p.file_path
            FROM faces f JOIN photos p ON p.id = f.photo_id
            WHERE f.id = ?
            """,
            (int(rep_face_id),),
        ).fetchone()
        if face:
            ok = _crop_face_to_webp(
                Path(face["file_path"]),
                (
                    float(face["bbox_x1"]),
                    float(face["bbox_y1"]),
                    float(face["bbox_x2"]),
                    float(face["bbox_y2"]),
                ),
                dest,
                avatar_size_px=AVATAR_SIZE_PX if custom_avatar else 192,
            )
            if not ok:
                return None
    return filename


def undo_last_merge(
    db: Database,
    data_dir: Path,
    *,
    expected_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Undo the latest merge persistently, including after restarts and reclusters."""
    _ensure_not_clustering(db)
    now = utc_now_iso()

    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        version_before = db.get_membership_version(conn)
        if expected_version is not None and expected_version != version_before:
            raise PeopleConflictError(
                "People list changed. Please refresh before undoing.",
                code="stale_version",
                details={"current_version": version_before, "expected_version": expected_version},
            )

        hist = conn.execute(
            """
            SELECT id, target_identity_id, target_person_id, snapshot_json, created_at
            FROM merge_history
            WHERE undone_at IS NULL
            ORDER BY id DESC LIMIT 1
            """
        ).fetchone()
        if hist is None:
            raise PeopleNotFoundError("No merge available to undo.", code="no_merge_to_undo")

        snapshot = json.loads(hist["snapshot_json"])
        target_snap = snapshot["target"]
        sources_snap = snapshot["sources"]
        target_ident_id = str(hist["target_identity_id"])
        merged_face_ids = [int(fid) for fid in snapshot.get("merged_face_ids", [])]

        ident_row = conn.execute(
            "SELECT * FROM identity_groups WHERE id = ?", (target_ident_id,)
        ).fetchone()
        if ident_row is None:
            raise PeopleConflictError(
                "Cannot undo merge safely: the merged profile was superseded by another edit.",
                code="undo_conflict",
            )

        expected_seq = int(snapshot.get("target_manual_edit_seq_after", 0))
        if int(ident_row["manual_edit_seq"]) != expected_seq:
            reason = ident_row["last_manual_edit_reason"] or "edited"
            raise PeopleConflictError(
                f"Cannot undo merge safely: the merged profile was modified after the merge ({reason}).",
                code="undo_conflict",
            )

        # Check surviving faces among merged_face_ids
        if not merged_face_ids:
            raise PeopleConflictError(
                "Cannot undo merge safely: no face records exist in the merge snapshot.",
                code="undo_conflict",
            )
        m_ph = ",".join("?" for _ in merged_face_ids)
        face_rows = conn.execute(
            f"SELECT id, person_cluster_id FROM faces WHERE id IN ({m_ph})",
            merged_face_ids,
        ).fetchall()
        current_cluster_by_face = {int(r["id"]): r["person_cluster_id"] for r in face_rows}

        if not current_cluster_by_face:
            raise PeopleConflictError(
                "Cannot undo merge safely: all photos from the merged profiles are no longer in the catalog.",
                code="undo_conflict",
            )

        # Check if any surviving face was subsequently removed or reassigned to a different cluster
        rem_rows = conn.execute(
            f"SELECT face_id FROM face_overrides WHERE removed = 1 AND face_id IN ({m_ph})",
            merged_face_ids,
        ).fetchall()
        if rem_rows:
            raise PeopleConflictError(
                "Cannot undo merge safely: one or more faces from the merged profile were manually removed after the merge.",
                code="undo_conflict",
            )

        assigned_clusters = {
            int(pid) for pid in current_cluster_by_face.values() if pid is not None
        }
        if len(assigned_clusters) > 1:
            raise PeopleConflictError(
                "Cannot undo merge safely: faces from the merged profile now belong to multiple different profiles.",
                code="undo_conflict",
            )

        current_target_pid: Optional[int] = (
            next(iter(assigned_clusters))
            if assigned_clusters
            else (
                int(ident_row["last_resolved_pid"])
                if ident_row["last_resolved_pid"] is not None
                and conn.execute(
                    "SELECT 1 FROM person_clusters WHERE id = ?",
                    (ident_row["last_resolved_pid"],),
                ).fetchone()
                else None
            )
        )
        if current_target_pid is None:
            raise PeopleConflictError(
                "Cannot undo merge safely: merged profile could not be resolved.",
                code="undo_conflict",
            )

        # Verify current_target_pid is not tangled with another unrelated identity group
        other_idents = conn.execute(
            """
            SELECT DISTINCT ia.identity_id
            FROM identity_anchors ia
            JOIN faces f ON f.id = ia.face_id
            WHERE f.person_cluster_id = ? AND ia.identity_id != ?
            """,
            (current_target_pid, target_ident_id),
        ).fetchall()
        if other_idents:
            raise PeopleConflictError(
                "Cannot undo merge safely: this profile now shares anchors with another saved identity.",
                code="undo_conflict",
            )

        active_fids = set(current_cluster_by_face.keys())
        surviving_target_fids = [int(fid) for fid in target_snap["face_ids"] if int(fid) in active_fids]
        if not surviving_target_fids:
            raise PeopleConflictError(
                "Cannot undo merge safely: all faces of the original target profile were deleted.",
                code="undo_conflict",
            )

        # Clear current merge identity anchors before restoring prior states
        conn.execute("DELETE FROM identity_anchors WHERE identity_id = ?", (target_ident_id,))
        conn.execute("DELETE FROM identity_groups WHERE id = ?", (target_ident_id,))

        # Restore target cluster on current_target_pid
        tgt_rep = target_snap.get("representative_face_id")
        if tgt_rep is None or int(tgt_rep) not in set(surviving_target_fids):
            tgt_rep_rows = conn.execute(
                f"SELECT id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score FROM faces WHERE id IN ({','.join('?' for _ in surviving_target_fids)})",
                surviving_target_fids,
            ).fetchall()
            best_t = _pick_best_face(tgt_rep_rows)
            tgt_rep = int(best_t["id"]) if best_t else None

        tgt_prior = target_snap.get("prior_identity_state")
        tgt_is_custom_av = bool(tgt_prior and tgt_prior["identity"].get("custom_avatar_face_id"))
        tgt_avatar_path = _ensure_cluster_avatar(
            conn, data_dir, current_target_pid, tgt_rep, custom_avatar=tgt_is_custom_av
        )

        # Note: any extra faces currently in current_target_pid (e.g. from newly scanned photos) remain in current_target_pid
        conn.execute(
            f"UPDATE faces SET person_cluster_id = ? WHERE id IN ({','.join('?' for _ in surviving_target_fids)})",
            [current_target_pid, *surviving_target_fids],
        )
        conn.execute(
            """
            UPDATE person_clusters
            SET name = ?, is_user_named = ?, representative_face_id = ?, avatar_path = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                target_snap["name"],
                1 if target_snap.get("is_user_named") else 0,
                tgt_rep,
                tgt_avatar_path,
                now,
                current_target_pid,
            ),
        )
        _restore_identity_state(
            conn, data_dir, current_target_pid, surviving_target_fids, tgt_prior, now
        )

        restored_profiles: List[Dict[str, Any]] = []

        # Restore each source cluster (reusing original_person_id ONLY if free, never overwriting an existing cluster!)
        for s_snap in sources_snap:
            surviving_src_fids = [int(fid) for fid in s_snap["face_ids"] if int(fid) in active_fids]
            if not surviving_src_fids:
                continue

            src_rep = s_snap.get("representative_face_id")
            if src_rep is None or int(src_rep) not in set(surviving_src_fids):
                s_rep_rows = conn.execute(
                    f"SELECT id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score FROM faces WHERE id IN ({','.join('?' for _ in surviving_src_fids)})",
                    surviving_src_fids,
                ).fetchall()
                best_s = _pick_best_face(s_rep_rows)
                src_rep = int(best_s["id"]) if best_s else None

            orig_id = s_snap.get("original_person_id")
            can_reuse_orig_id = (
                orig_id is not None
                and conn.execute("SELECT 1 FROM person_clusters WHERE id = ?", (int(orig_id),)).fetchone() is None
            )
            if can_reuse_orig_id:
                conn.execute(
                    """
                    INSERT INTO person_clusters (
                        id, name, is_user_named, avatar_path, representative_face_id,
                        face_count, photo_count, created_at, updated_at
                    ) VALUES (?, ?, ?, NULL, ?, 0, 0, ?, ?)
                    """,
                    (
                        int(orig_id),
                        s_snap["name"],
                        1 if s_snap.get("is_user_named") else 0,
                        src_rep,
                        now,
                        now,
                    ),
                )
                restored_pid = int(orig_id)
            else:
                cur = conn.execute(
                    """
                    INSERT INTO person_clusters (
                        name, is_user_named, avatar_path, representative_face_id,
                        face_count, photo_count, created_at, updated_at
                    ) VALUES (?, ?, NULL, ?, 0, 0, ?, ?)
                    """,
                    (
                        s_snap["name"],
                        1 if s_snap.get("is_user_named") else 0,
                        src_rep,
                        now,
                        now,
                    ),
                )
                restored_pid = int(cur.lastrowid)

            src_prior = s_snap.get("prior_identity_state")
            src_is_custom_av = bool(src_prior and src_prior["identity"].get("custom_avatar_face_id"))
            src_avatar_path = _ensure_cluster_avatar(
                conn, data_dir, restored_pid, src_rep, custom_avatar=src_is_custom_av
            )
            conn.execute(
                "UPDATE person_clusters SET avatar_path = ? WHERE id = ?",
                (src_avatar_path, restored_pid),
            )
            conn.execute(
                f"UPDATE faces SET person_cluster_id = ? WHERE id IN ({','.join('?' for _ in surviving_src_fids)})",
                [restored_pid, *surviving_src_fids],
            )
            _recompute_cluster_counts(conn, restored_pid)
            _restore_identity_state(
                conn, data_dir, restored_pid, surviving_src_fids, src_prior, now
            )

            # Clear any face_overrides assigned_person_id left from the undone merge for these faces
            conn.execute(
                f"DELETE FROM face_overrides WHERE removed = 0 AND face_id IN ({','.join('?' for _ in surviving_src_fids)})",
                surviving_src_fids,
            )

            r_row = conn.execute(
                "SELECT * FROM person_clusters WHERE id = ?", (restored_pid,)
            ).fetchone()
            if r_row:
                restored_profiles.append(dict(r_row))

        # Recompute target counts after all source faces have moved out
        _recompute_cluster_counts(conn, current_target_pid)
        restored_t = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (current_target_pid,)
        ).fetchone()
        if restored_t:
            restored_profiles.insert(0, dict(restored_t))

        # Restore any cleared pair rejections if the table exists
        cleared_rejections = snapshot.get("cleared_rejections") or []
        if cleared_rejections and _table_exists(conn, "person_pair_rejections"):
            for rej in cleared_rejections:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO person_pair_rejections (
                        identity_a, identity_b, anchor_face_a, anchor_face_b, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rej["identity_a"],
                        rej["identity_b"],
                        rej.get("anchor_face_a"),
                        rej.get("anchor_face_b"),
                        rej.get("reason"),
                        rej.get("created_at") or now,
                    ),
                )

        conn.execute(
            "UPDATE merge_history SET undone_at = ? WHERE id = ?",
            (now, int(hist["id"])),
        )
        version_after = db.bump_membership_version(conn)
        next_undo = conn.execute(
            "SELECT 1 FROM merge_history WHERE undone_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return {
            "status": "undone",
            "undone_merge_id": int(hist["id"]),
            "restored_count": len(restored_profiles),
            "restored_profiles": restored_profiles,
            "membership_version": version_after,
            "can_undo_merge": next_undo is not None,
        }


def remove_face_from_person(db: Database, person_id: int, face_id: int) -> bool:
    """Unassign a misclassified face from a person cluster and record removal override."""
    _ensure_not_clustering(db)
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        row = conn.execute(
            "SELECT id, person_cluster_id FROM faces WHERE id = ?", (face_id,)
        ).fetchone()
        if not row or row["person_cluster_id"] != person_id:
            return False

        ident_id = _get_person_identity_id(conn, person_id)
        conn.execute(
            "UPDATE faces SET person_cluster_id = NULL WHERE id = ?", (face_id,)
        )
        conn.execute(
            """
            INSERT INTO face_overrides (face_id, assigned_person_id, removed, updated_at)
            VALUES (?, -1, 1, ?)
            ON CONFLICT(face_id) DO UPDATE SET
                assigned_person_id = -1,
                removed = 1,
                updated_at = excluded.updated_at
            """,
            (face_id, now),
        )
        conn.execute("DELETE FROM identity_anchors WHERE face_id = ?", (face_id,))
        if ident_id is not None:
            conn.execute(
                """
                UPDATE identity_groups
                SET custom_avatar_face_id = CASE WHEN custom_avatar_face_id = ? THEN NULL ELSE custom_avatar_face_id END,
                    custom_avatar_path = CASE WHEN custom_avatar_face_id = ? THEN NULL ELSE custom_avatar_path END,
                    preferred_avatar_face_id = CASE WHEN preferred_avatar_face_id = ? THEN NULL ELSE preferred_avatar_face_id END,
                    manual_edit_seq = manual_edit_seq + 1,
                    last_manual_edit_reason = 'face removed',
                    updated_at = ?
                WHERE id = ?
                """,
                (face_id, face_id, face_id, now, ident_id),
            )
            remaining_anchors = conn.execute(
                "SELECT COUNT(*) FROM identity_anchors WHERE identity_id = ?", (ident_id,)
            ).fetchone()[0]
            if remaining_anchors == 0:
                conn.execute("DELETE FROM identity_groups WHERE id = ?", (ident_id,))

        replacement = conn.execute(
            "SELECT id FROM faces WHERE person_cluster_id=? ORDER BY det_score DESC, id LIMIT 1",
            (person_id,),
        ).fetchone()
        anchor = replacement["id"] if replacement else None
        for column in ("anchor_face_id", "merged_into_anchor_face_id"):
            conn.execute(f"UPDATE person_overrides SET {column}=? WHERE {column}=?", (anchor, face_id))
        conn.execute(
            "UPDATE person_overrides SET custom_avatar_face_id=NULL, custom_avatar_path=NULL WHERE custom_avatar_face_id=?",
            (face_id,),
        )
        _recompute_cluster_counts(conn, person_id)
        conn.execute("DELETE FROM person_clusters WHERE id=? AND face_count=0", (person_id,))
        db.bump_membership_version(conn)
        return True


def set_person_avatar(
    db: Database,
    data_dir: Path,
    person_id: int,
    face_id: int,
) -> Optional[Dict[str, Any]]:
    """Crop a WebP avatar from face_id and persist it as the custom cover avatar."""
    _ensure_not_clustering(db)
    conn = db.get_conn()
    person = conn.execute(
        "SELECT id FROM person_clusters WHERE id = ?", (person_id,)
    ).fetchone()
    if not person:
        return None
    face = conn.execute(
        """
        SELECT f.id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2, p.file_path
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        WHERE f.id = ? AND f.person_cluster_id = ?
        """,
        (face_id, person_id),
    ).fetchone()
    if not face:
        return None

    avatar_filename = f"person_{person_id}.webp"
    avatar_abs = data_dir / "avatars" / avatar_filename
    ok = _crop_face_to_webp(
        Path(face["file_path"]),
        (
            float(face["bbox_x1"]),
            float(face["bbox_y1"]),
            float(face["bbox_x2"]),
            float(face["bbox_y2"]),
        ),
        avatar_abs,
    )
    if not ok:
        raise ValueError("Failed to crop avatar from face image")

    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        person_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (person_id,)
        ).fetchone()
        if not person_row:
            return None
        conn.execute(
            """
            UPDATE person_clusters
            SET avatar_path = ?, representative_face_id = ?, updated_at = ?
            WHERE id = ?
            """,
            (avatar_filename, face_id, now, person_id),
        )
        updated_row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (person_id,)
        ).fetchone()
        ident_id = _ensure_identity_for_person(
            conn, updated_row, now, bump_manual_reason="avatar changed"
        )
        conn.execute(
            """
            UPDATE identity_groups
            SET custom_avatar_face_id = ?,
                preferred_avatar_face_id = ?,
                custom_avatar_path = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (face_id, face_id, avatar_filename, now, ident_id),
        )
        conn.execute(
            """
            INSERT INTO person_overrides (
                person_id, anchor_face_id, custom_avatar_face_id, custom_avatar_path,
                migrated_to_identity_id, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(person_id) DO UPDATE SET
                anchor_face_id = COALESCE(person_overrides.anchor_face_id, excluded.anchor_face_id),
                custom_avatar_face_id = excluded.custom_avatar_face_id,
                custom_avatar_path = excluded.custom_avatar_path,
                migrated_to_identity_id = excluded.migrated_to_identity_id,
                updated_at = excluded.updated_at
            """,
            (person_id, face_id, face_id, avatar_filename, ident_id, now),
        )
        db.bump_membership_version(conn)
        row = conn.execute(
            "SELECT * FROM person_clusters WHERE id = ?", (person_id,)
        ).fetchone()
        return dict(row) if row else None


def list_person_faces(db: Database, person_id: int) -> Optional[List[Dict[str, Any]]]:
    """Return all faces currently assigned to person_id."""
    conn = db.get_conn()
    person = conn.execute(
        "SELECT id FROM person_clusters WHERE id = ?", (person_id,)
    ).fetchone()
    if not person:
        return None
    rows = conn.execute(
        """
        SELECT f.id, f.photo_id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
               f.det_score, p.thumbnail_path
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        WHERE f.person_cluster_id = ?
        ORDER BY f.det_score DESC, f.id ASC
        """,
        (person_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def _migrate_legacy_overrides(conn: Any, now: str) -> None:
    legacy_rows = conn.execute(
        """
        SELECT person_id, anchor_face_id, custom_name,
               merged_into_person_id, merged_into_anchor_face_id,
               custom_avatar_face_id, custom_avatar_path, updated_at
        FROM person_overrides
        WHERE migrated_to_identity_id IS NULL
        ORDER BY updated_at ASC, person_id ASC
        """
    ).fetchall()
    if not legacy_rows:
        return

    by_pid = {int(r["person_id"]): r for r in legacy_rows}

    def _find_root(pid: int) -> int:
        seen: Set[int] = set()
        cur = pid
        while cur in by_pid and cur not in seen:
            seen.add(cur)
            nxt = by_pid[cur]["merged_into_person_id"]
            if nxt is None:
                break
            cur = int(nxt)
        return cur

    groups: Dict[int, List[Any]] = defaultdict(list)
    for row in legacy_rows:
        root = _find_root(int(row["person_id"]))
        groups[root].append(row)

    existing_face_ids = {
        int(r["id"]) for r in conn.execute("SELECT id FROM faces").fetchall()
    }
    removed_face_ids = {
        int(r["face_id"])
        for r in conn.execute("SELECT face_id FROM face_overrides WHERE removed = 1").fetchall()
    }

    for root_pid, members in groups.items():
        root_row = by_pid.get(root_pid)
        candidate_fids: List[int] = []
        member_pids = [int(m["person_id"]) for m in members] + [root_pid]
        for m in members:
            for col in ("anchor_face_id", "merged_into_anchor_face_id", "custom_avatar_face_id"):
                val = m[col]
                if val is not None:
                    fid = int(val)
                    if fid in existing_face_ids and fid not in removed_face_ids:
                        candidate_fids.append(fid)

        ph = ",".join("?" for _ in set(member_pids))
        fov_rows = conn.execute(
            f"SELECT face_id FROM face_overrides WHERE removed = 0 AND assigned_person_id IN ({ph})",
            list(set(member_pids)),
        ).fetchall()
        for r in fov_rows:
            fid = int(r["face_id"])
            if fid in existing_face_ids and fid not in removed_face_ids:
                candidate_fids.append(fid)

        unique_fids = list(dict.fromkeys(candidate_fids))
        ident_id = f"ident_{uuid.uuid4().hex[:16]}"
        custom_name = root_row["custom_name"] if root_row else None
        custom_av_fid = (
            int(root_row["custom_avatar_face_id"])
            if root_row and root_row["custom_avatar_face_id"] is not None
            and int(root_row["custom_avatar_face_id"]) in existing_face_ids
            and int(root_row["custom_avatar_face_id"]) not in removed_face_ids
            else None
        )

        if not unique_fids:
            # Missing anchor faces: preserve decision for review, never attach to recycled ID!
            conn.execute(
                """
                INSERT INTO identity_groups (
                    id, custom_name, preferred_name, custom_avatar_face_id,
                    needs_review, review_reason, last_resolved_pid,
                    manual_edit_seq, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 1, 'Original anchor faces are no longer present', NULL, 0, ?, ?)
                """,
                (ident_id, custom_name, custom_name, custom_av_fid, now, now),
            )
        else:
            conn.execute(
                """
                INSERT INTO identity_groups (
                    id, custom_name, preferred_name, custom_avatar_face_id,
                    preferred_avatar_face_id, needs_review, review_reason,
                    last_resolved_pid, manual_edit_seq, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, NULL, NULL, 0, ?, ?)
                """,
                (
                    ident_id,
                    custom_name,
                    custom_name,
                    custom_av_fid,
                    custom_av_fid or unique_fids[0],
                    now,
                    now,
                ),
            )
            _sync_person_anchors(conn, ident_id, unique_fids, custom_av_fid or unique_fids[0], now)

        for m in members:
            conn.execute(
                "UPDATE person_overrides SET migrated_to_identity_id = ? WHERE person_id = ?",
                (ident_id, int(m["person_id"])),
            )


def _unique_auto_person_name(conn: Any, preferred: Optional[str]) -> str:
    used = {
        str(r["name"]) for r in conn.execute("SELECT name FROM person_clusters").fetchall()
    }
    if preferred and preferred not in used:
        return preferred
    idx = 1
    while f"Person {idx}" in used:
        idx += 1
    return f"Person {idx}"


def apply_face_overrides(db: Database, data_dir: Path) -> None:
    """Re-apply manual person and face overrides independently of transient cluster IDs."""
    now = utc_now_iso()
    with db.write_tx() as conn:
        # 1. Always enforce removed face exclusions first
        conn.execute(
            """
            UPDATE faces SET person_cluster_id = NULL
            WHERE id IN (SELECT face_id FROM face_overrides WHERE removed = 1)
            """
        )
        conn.execute(
            """
            DELETE FROM identity_anchors
            WHERE face_id IN (SELECT face_id FROM face_overrides WHERE removed = 1)
            """
        )

        # 2. Migrate any unmigrated legacy person_overrides rows without using recycled IDs
        _migrate_legacy_overrides(conn, now)

        # 3. Resolve each stable identity_groups entry against the current DBSCAN clusters
        ident_rows = conn.execute(
            """
            SELECT * FROM identity_groups
            ORDER BY updated_at ASC, id ASC
            """
        ).fetchall()

        # Precompute which cluster IDs contain anchors of each identity to avoid cross-identity steals
        anchors_by_ident: Dict[str, List[Any]] = {}
        for ident in ident_rows:
            iid = str(ident["id"])
            a_rows = conn.execute(
                """
                SELECT f.id AS face_id, f.person_cluster_id, f.det_score,
                       f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2, f.embedding
                FROM identity_anchors ia
                JOIN faces f ON f.id = ia.face_id
                WHERE ia.identity_id = ?
                  AND NOT EXISTS (SELECT 1 FROM face_overrides fo WHERE fo.face_id = f.id AND fo.removed = 1)
                ORDER BY ia.is_primary DESC, f.det_score DESC, f.id ASC
                """,
                (iid,),
            ).fetchall()
            anchors_by_ident[iid] = a_rows

        claimed_pids: Set[int] = set()
        modified_pids: Set[int] = set()
        newly_created_pids: Set[int] = set()

        for ident in ident_rows:
            iid = str(ident["id"])
            surviving = anchors_by_ident[iid]
            if not surviving:
                conn.execute(
                    """
                    UPDATE identity_groups
                    SET needs_review = 1,
                        review_reason = 'Original anchor faces are no longer present',
                        last_resolved_pid = NULL
                    WHERE id = ?
                    """,
                    (iid,),
                )
                continue

            surviving_fids = [int(r["face_id"]) for r in surviving]
            surviving_set = set(surviving_fids)

            cluster_counts: Counter[int] = Counter()
            for r in surviving:
                if r["person_cluster_id"] is not None:
                    cluster_counts[int(r["person_cluster_id"])] += 1

            unclaimed = {pid: cnt for pid, cnt in cluster_counts.items() if pid not in claimed_pids}
            target_pid: Optional[int] = None

            if unclaimed:
                custom_av_fid = ident["custom_avatar_face_id"] or ident["preferred_avatar_face_id"]
                custom_av_pid: Optional[int] = None
                if custom_av_fid is not None:
                    for r in surviving:
                        if int(r["face_id"]) == int(custom_av_fid) and r["person_cluster_id"] is not None:
                            custom_av_pid = int(r["person_cluster_id"])
                            break
                target_pid = max(
                    unclaimed.keys(),
                    key=lambda pid: (
                        unclaimed[pid],
                        1 if custom_av_pid == pid else 0,
                        -pid,
                    ),
                )
            else:
                # Either all anchors are DBSCAN noise (NULL) or all clusters holding our anchors
                # were already claimed by another saved identity (collision).
                # Split only this identity's un-claimed/anchor faces into a dedicated cluster.
                # First check if all surviving anchors were already taken by an earlier claimed cluster with zero disjoint faces:
                available_fids = surviving_fids
                # Create a clean cluster for this saved identity's surviving faces
                best = _pick_best_face(surviving)
                rep_id = int(best["face_id"]) if best else surviving_fids[0]
                if ident["custom_avatar_face_id"] and int(ident["custom_avatar_face_id"]) in surviving_set:
                    rep_id = int(ident["custom_avatar_face_id"])
                elif ident["preferred_avatar_face_id"] and int(ident["preferred_avatar_face_id"]) in surviving_set:
                    rep_id = int(ident["preferred_avatar_face_id"])
                init_name = ident["custom_name"] or _unique_auto_person_name(conn, ident["preferred_name"])
                cur = conn.execute(
                    """
                    INSERT INTO person_clusters (
                        name, is_user_named, avatar_path, representative_face_id,
                        centroid_embedding, face_count, photo_count, created_at, updated_at
                    ) VALUES (?, ?, NULL, ?, ?, 0, 0, ?, ?)
                    """,
                    (
                        init_name,
                        1 if ident["custom_name"] is not None else 0,
                        rep_id,
                        _compute_centroid(surviving),
                        now,
                        now,
                    ),
                )
                target_pid = int(cur.lastrowid)
                newly_created_pids.add(target_pid)
                conn.execute(
                    f"UPDATE faces SET person_cluster_id = ? WHERE id IN ({','.join('?' for _ in available_fids)})",
                    [target_pid, *available_fids],
                )
                modified_pids.add(target_pid)
                for pid in cluster_counts:
                    modified_pids.add(pid)

            claimed_pids.add(target_pid)

            # Reunite noise anchors and any split cluster fragments belonging to this identity
            if target_pid not in newly_created_pids:
                # 1) Pull DBSCAN noise anchors (NULL) into target_pid
                noise_fids = [int(r["face_id"]) for r in surviving if r["person_cluster_id"] is None]
                if noise_fids:
                    conn.execute(
                        f"UPDATE faces SET person_cluster_id = ? WHERE id IN ({','.join('?' for _ in noise_fids)})",
                        [target_pid, *noise_fids],
                    )
                    modified_pids.add(target_pid)

                # 2) Handle secondary clusters holding some anchors of this identity
                other_pids = [pid for pid in cluster_counts if pid != target_pid]
                for sec_pid in other_pids:
                    sec_faces_rows = conn.execute(
                        "SELECT id FROM faces WHERE person_cluster_id = ?", (sec_pid,)
                    ).fetchall()
                    sec_total = len(sec_faces_rows)
                    sec_anchor_fids = [
                        int(r["face_id"]) for r in surviving if r["person_cluster_id"] == sec_pid
                    ]
                    other_ident_claims = conn.execute(
                        """
                        SELECT 1 FROM identity_anchors ia
                        JOIN faces f ON f.id = ia.face_id
                        WHERE f.person_cluster_id = ? AND ia.identity_id != ?
                        LIMIT 1
                        """,
                        (sec_pid, iid),
                    ).fetchone()
                    can_absorb_whole = (
                        sec_pid not in claimed_pids
                        and other_ident_claims is None
                        and sec_total > 0
                        and (len(sec_anchor_fids) * 2 > sec_total)
                    )
                    if can_absorb_whole:
                        conn.execute(
                            "UPDATE faces SET person_cluster_id = ? WHERE person_cluster_id = ?",
                            (target_pid, sec_pid),
                        )
                        conn.execute("DELETE FROM person_clusters WHERE id = ?", (sec_pid,))
                    elif sec_anchor_fids:
                        conn.execute(
                            f"UPDATE faces SET person_cluster_id = ? WHERE id IN ({','.join('?' for _ in sec_anchor_fids)})",
                            [target_pid, *sec_anchor_fids],
                        )
                        modified_pids.add(sec_pid)
                    modified_pids.add(target_pid)

            # Apply name & avatar metadata onto target_pid
            if ident["custom_name"] is not None:
                conn.execute(
                    "UPDATE person_clusters SET name = ?, is_user_named = 1, updated_at = ? WHERE id = ?",
                    (ident["custom_name"], now, target_pid),
                )
            elif ident["preferred_name"] is not None and target_pid not in newly_created_pids:
                # Preserve unnamed target's label across reclusters if no other cluster claims it
                collision = conn.execute(
                    "SELECT 1 FROM person_clusters WHERE name = ? AND id != ?",
                    (ident["preferred_name"], target_pid),
                ).fetchone()
                if not collision:
                    conn.execute(
                        "UPDATE person_clusters SET name = ?, is_user_named = 0, updated_at = ? WHERE id = ?",
                        (ident["preferred_name"], now, target_pid),
                    )

            target_member_fids = {
                int(r["id"])
                for r in conn.execute(
                    "SELECT id FROM faces WHERE person_cluster_id = ?", (target_pid,)
                ).fetchall()
            }
            custom_av_fid = ident["custom_avatar_face_id"]
            pref_av_fid = ident["preferred_avatar_face_id"]
            if custom_av_fid is not None and int(custom_av_fid) in target_member_fids:
                av_name = _ensure_cluster_avatar(
                    conn, data_dir, target_pid, int(custom_av_fid), custom_avatar=True
                )
                conn.execute(
                    "UPDATE person_clusters SET avatar_path = ?, representative_face_id = ?, updated_at = ? WHERE id = ?",
                    (av_name, int(custom_av_fid), now, target_pid),
                )
            elif pref_av_fid is not None and int(pref_av_fid) in target_member_fids:
                av_name = _ensure_cluster_avatar(
                    conn, data_dir, target_pid, int(pref_av_fid), custom_avatar=False
                )
                conn.execute(
                    "UPDATE person_clusters SET avatar_path = COALESCE(?, avatar_path), representative_face_id = ?, updated_at = ? WHERE id = ?",
                    (av_name, int(pref_av_fid), now, target_pid),
                )
            elif target_pid in newly_created_pids:
                cluster_row = conn.execute(
                    "SELECT representative_face_id FROM person_clusters WHERE id = ?", (target_pid,)
                ).fetchone()
                rep_id = int(cluster_row["representative_face_id"]) if cluster_row and cluster_row["representative_face_id"] else None
                av_name = _ensure_cluster_avatar(
                    conn, data_dir, target_pid, rep_id, custom_avatar=False
                )
                if av_name:
                    conn.execute(
                        "UPDATE person_clusters SET avatar_path = ? WHERE id = ?",
                        (av_name, target_pid),
                    )

            conn.execute(
                """
                UPDATE identity_groups
                SET last_resolved_pid = ?, needs_review = 0, review_reason = NULL
                WHERE id = ?
                """,
                (target_pid, iid),
            )

        # 4. Recompute face_count, photo_count, centroid, representative face and prune empty clusters
        clusters = conn.execute("SELECT id, avatar_path, representative_face_id FROM person_clusters").fetchall()
        for c in clusters:
            cid = int(c["id"])
            _recompute_cluster_counts(conn, cid)
            refreshed = conn.execute(
                "SELECT face_count, avatar_path, representative_face_id FROM person_clusters WHERE id = ?",
                (cid,),
            ).fetchone()
            if refreshed and int(refreshed["face_count"]) > 0 and not refreshed["avatar_path"] and refreshed["representative_face_id"]:
                av_name = _ensure_cluster_avatar(
                    conn, data_dir, cid, int(refreshed["representative_face_id"]), custom_avatar=False
                )
                if av_name:
                    conn.execute(
                        "UPDATE person_clusters SET avatar_path = ? WHERE id = ?",
                        (av_name, cid),
                    )
        conn.execute("DELETE FROM person_clusters WHERE face_count = 0")


def reject_person_pair(
    db: Database,
    person_id: int,
    candidate_id: int,
    *,
    expected_version: Optional[int] = None,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Durably mark two profiles as 'Different people' independently of transient cluster IDs."""
    _ensure_not_clustering(db)
    pid_a, pid_b = int(person_id), int(candidate_id)
    if pid_a == pid_b:
        raise PeopleValidationError("Cannot mark a profile as different from itself.")
    now = utc_now_iso()

    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        current_version = db.get_membership_version(conn)
        if expected_version is not None and expected_version != current_version:
            raise PeopleConflictError(
                "People list changed. Please refresh and try again.",
                code="stale_version",
                details={"current_version": current_version, "expected_version": expected_version},
            )

        row_a = conn.execute("SELECT * FROM person_clusters WHERE id = ?", (pid_a,)).fetchone()
        row_b = conn.execute("SELECT * FROM person_clusters WHERE id = ?", (pid_b,)).fetchone()
        if not row_a or not row_b:
            raise PeopleNotFoundError("One or both person profiles no longer exist.")

        ident_a = _ensure_identity_for_person(conn, row_a, now, bump_manual_reason=None)
        ident_b = _ensure_identity_for_person(conn, row_b, now, bump_manual_reason=None)
        if ident_a == ident_b:
            raise PeopleConflictError("Both profiles share the same saved identity.")

        if ident_a <= ident_b:
            id_lo, id_hi = ident_a, ident_b
            anc_lo, anc_hi = row_a["representative_face_id"], row_b["representative_face_id"]
        else:
            id_lo, id_hi = ident_b, ident_a
            anc_lo, anc_hi = row_b["representative_face_id"], row_a["representative_face_id"]

        conn.execute(
            """
            INSERT INTO person_pair_rejections (
                identity_a, identity_b, anchor_face_a, anchor_face_b, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(identity_a, identity_b) DO UPDATE SET
                reason = COALESCE(excluded.reason, person_pair_rejections.reason),
                created_at = excluded.created_at
            """,
            (id_lo, id_hi, anc_lo, anc_hi, reason, now),
        )
        rej_row = conn.execute(
            "SELECT id FROM person_pair_rejections WHERE identity_a = ? AND identity_b = ?",
            (id_lo, id_hi),
        ).fetchone()
        conn.execute(
            """
            DELETE FROM person_suggestion_dismissals
            WHERE (source_person_id = ? AND candidate_person_id = ?)
               OR (source_person_id = ? AND candidate_person_id = ?)
            """,
            (pid_a, pid_b, pid_b, pid_a),
        )
        new_version = db.bump_membership_version(conn)
        return {
            "status": "rejected",
            "rejection_id": int(rej_row["id"]),
            "person_id": pid_a,
            "candidate_id": pid_b,
            "membership_version": new_version,
        }


def dismiss_person_suggestion(
    db: Database,
    person_id: int,
    candidate_id: int,
    *,
    expected_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Temporarily hide a suggested candidate ('Later') without creating a durable rejection."""
    _ensure_not_clustering(db)
    pid_a, pid_b = int(person_id), int(candidate_id)
    if pid_a == pid_b:
        raise PeopleValidationError("Cannot dismiss the same profile.")
    now = utc_now_iso()

    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        current_version = db.get_membership_version(conn)
        if expected_version is not None and expected_version != current_version:
            raise PeopleConflictError(
                "People list changed. Please refresh and try again.",
                code="stale_version",
                details={"current_version": current_version, "expected_version": expected_version},
            )
        row_a = conn.execute("SELECT id FROM person_clusters WHERE id = ?", (pid_a,)).fetchone()
        row_b = conn.execute("SELECT id FROM person_clusters WHERE id = ?", (pid_b,)).fetchone()
        if not row_a or not row_b:
            raise PeopleNotFoundError("One or both person profiles no longer exist.")
        conn.execute(
            """
            INSERT INTO person_suggestion_dismissals (
                source_person_id, candidate_person_id, membership_version, created_at
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(source_person_id, candidate_person_id) DO UPDATE SET
                membership_version = excluded.membership_version,
                created_at = excluded.created_at
            """,
            (pid_a, pid_b, current_version, now),
        )
        return {
            "status": "dismissed",
            "person_id": pid_a,
            "candidate_id": pid_b,
            "membership_version": current_version,
        }


def restore_dismissed_suggestions(db: Database, person_id: int) -> Dict[str, Any]:
    """Clear temporary 'Later' dismissals for a person so dismissed suggestions reappear."""
    with db.write_tx() as conn:
        row = conn.execute("SELECT id FROM person_clusters WHERE id = ?", (int(person_id),)).fetchone()
        if not row:
            raise PeopleNotFoundError("Person cluster not found")
        cur = conn.execute(
            "DELETE FROM person_suggestion_dismissals WHERE source_person_id = ?",
            (int(person_id),),
        )
        return {
            "status": "restored",
            "person_id": int(person_id),
            "restored_count": int(cur.rowcount),
        }


def list_pair_rejections(db: Database) -> List[Dict[str, Any]]:
    """Return active durable 'Different people' decisions with resolved profile info."""
    conn = db.get_conn()
    rows = conn.execute(
        """
        SELECT r.id, r.identity_a, r.identity_b, r.reason, r.created_at,
               ga.last_resolved_pid AS pid_a, ga.custom_name AS cname_a, ga.preferred_name AS pname_a,
               gb.last_resolved_pid AS pid_b, gb.custom_name AS cname_b, gb.preferred_name AS pname_b
        FROM person_pair_rejections r
        LEFT JOIN identity_groups ga ON ga.id = r.identity_a
        LEFT JOIN identity_groups gb ON gb.id = r.identity_b
        ORDER BY r.id DESC
        """
    ).fetchall()

    clusters = {
        int(c["id"]): dict(c)
        for c in conn.execute("SELECT id, name, avatar_path, photo_count FROM person_clusters").fetchall()
    }
    out: List[Dict[str, Any]] = []
    for r in rows:
        pid_a = r["pid_a"]
        pid_b = r["pid_b"]
        ca = clusters.get(int(pid_a)) if pid_a is not None else None
        cb = clusters.get(int(pid_b)) if pid_b is not None else None
        out.append(
            {
                "id": int(r["id"]),
                "person_a_id": int(ca["id"]) if ca else None,
                "person_a_name": ca["name"] if ca else (r["cname_a"] or r["pname_a"] or "Unknown"),
                "person_a_avatar_url": f"/api/media/avatar/{ca['id']}" if ca and ca.get("avatar_path") else None,
                "person_b_id": int(cb["id"]) if cb else None,
                "person_b_name": cb["name"] if cb else (r["cname_b"] or r["pname_b"] or "Unknown"),
                "person_b_avatar_url": f"/api/media/avatar/{cb['id']}" if cb and cb.get("avatar_path") else None,
                "reason": r["reason"],
                "created_at": str(r["created_at"]),
            }
        )
    return out


def delete_pair_rejection(db: Database, rejection_id: int) -> Dict[str, Any]:
    """Reverse a durable 'Different people' decision and invalidate suggestion cache."""
    _ensure_not_clustering(db)
    with db.write_tx() as conn:
        _ensure_not_clustering(db)
        cur = conn.execute(
            "DELETE FROM person_pair_rejections WHERE id = ?",
            (int(rejection_id),),
        )
        if cur.rowcount == 0:
            raise PeopleNotFoundError("Rejection decision not found.")
        new_version = db.bump_membership_version(conn)
        return {
            "status": "deleted",
            "rejection_id": int(rejection_id),
            "membership_version": new_version,
        }
