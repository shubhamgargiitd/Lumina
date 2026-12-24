"""Review, correction, and persistent undo operations for automatic photo stacks (V2.3)."""

from __future__ import annotations

from contextlib import nullcontext
from itertools import combinations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from backend.db import Database, utc_now_iso
from backend.stacks import EvidenceCacheMissError, photo_key, rebuild


class StackOpsError(Exception):
    def __init__(self, detail: str, *, status_code: int = 400, code: str = "stack_error") -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.code = code


def _ensure_not_grouping(db: Database) -> None:
    is_active = getattr(db, "is_grouping_active", None)
    if callable(is_active) and is_active():
        raise StackOpsError(
            "Photo grouping is currently running. Try again once it finishes.",
            status_code=409,
            code="grouping_active",
        )


def _rebuild_or_queue(
    db: Database,
    data_dir: Path,
    prefer_gpu: bool,
    *,
    cached_evidence_only: bool,
    worker: Optional[Any],
    cache_store: Optional[Any],
) -> Optional[str]:
    is_active = getattr(db, "is_grouping_active", None)
    if callable(is_active) and is_active():
        if worker is not None and callable(getattr(worker, "enqueue_scan", None)):
            return str(worker.enqueue_scan(recluster_only=True))
        raise StackOpsError(
            "Photo grouping is currently running. Try again once it finishes.",
            status_code=409,
            code="grouping_active",
        )
    grouping_section = getattr(db, "grouping_section", None)
    grouping_ctx = grouping_section() if callable(grouping_section) else nullcontext()
    try:
        with grouping_ctx:
            rebuild(
                db,
                data_dir,
                prefer_gpu,
                lambda _msg: None,
                force_recluster_from_cache=True,
                cached_evidence_only=cached_evidence_only,
                cache_store=cache_store,
            )
        return None
    except EvidenceCacheMissError as exc:
        if worker is not None and callable(getattr(worker, "enqueue_scan", None)):
            return str(worker.enqueue_scan(recluster_only=True))
        raise StackOpsError(
            str(exc),
            status_code=409,
            code="evidence_cache_miss",
        ) from exc


def _next_sequence(conn: Any) -> int:
    row = conn.execute("SELECT COALESCE(MAX(sequence), 0) AS m FROM stack_overrides").fetchone()
    return int(row["m"]) + 1


def _can_undo_correction(conn: Any) -> bool:
    row = conn.execute(
        "SELECT 1 FROM stack_overrides WHERE undone_at IS NULL LIMIT 1"
    ).fetchone()
    return row is not None


def get_stack_details(db: Database, stack_id: str) -> Dict[str, Any]:
    conn = db.get_conn()
    rows = conn.execute(
        """
        SELECT m.photo_id, m.digest, m.stack_id, m.kind, m.score, m.reason,
               p.file_name, p.file_path, p.effective_at, p.thumbnail_path,
               s.cover, s.expanded
        FROM stack_members m
        JOIN photos p ON p.id = m.photo_id
        LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
        WHERE m.stack_id = ? AND m.digest = p.sha256
        ORDER BY (p.id IS s.cover) DESC, m.score DESC, p.id ASC
        """,
        (stack_id,),
    ).fetchall()
    if not rows:
        raise StackOpsError("Stack not found or changed. Refresh the gallery.", status_code=404)

    return {
        "stack_id": stack_id,
        "kind": str(rows[0]["kind"]),
        "reason": rows[0]["reason"] or "Verified photo stack",
        "cover_photo_id": int(rows[0]["cover"]) if rows[0]["cover"] is not None else int(rows[0]["photo_id"]),
        "expanded": bool(rows[0]["expanded"] or 0),
        "can_undo_correction": _can_undo_correction(conn),
        "members": [
            {
                "photo_id": int(r["photo_id"]),
                "file_name": str(r["file_name"]),
                "effective_at": str(r["effective_at"]),
                "score": float(r["score"]),
                "thumbnail_url": f"/api/media/thumb/{r['photo_id']}",
                "is_cover": (
                    int(r["photo_id"]) == int(r["cover"])
                    if r["cover"] is not None
                    else idx == 0
                ),
            }
            for idx, r in enumerate(rows)
        ],
    }


def remove_stack_outlier(
    db: Database,
    data_dir: Path,
    stack_id: str,
    photo_id: int,
    *,
    prefer_gpu: bool = False,
    cached_evidence_only: bool = False,
    worker: Optional[Any] = None,
    cache_store: Optional[Any] = None,
) -> Dict[str, Any]:
    """Remove one outlier photo from a stack via a stable-key override and rebuild stacks."""
    _ensure_not_grouping(db)
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_grouping(db)
        rows = conn.execute(
            """
            SELECT m.photo_id, p.file_path, p.sha256
            FROM stack_members m
            JOIN photos p ON p.id = m.photo_id
            WHERE m.stack_id = ? AND m.digest = p.sha256
            ORDER BY m.photo_id ASC
            """,
            (stack_id,),
        ).fetchall()
        if len(rows) < 2:
            raise StackOpsError("Stack no longer has multiple photos.", status_code=409)
        by_pid = {int(r["photo_id"]): photo_key(str(r["file_path"]), str(r["sha256"])) for r in rows}
        if int(photo_id) not in by_pid:
            raise StackOpsError("Selected photo is not a member of this stack.", status_code=404)

        outlier_key = by_pid[int(photo_id)]
        other_pids = [pid for pid in by_pid if pid != int(photo_id)]
        other_keys = [by_pid[pid] for pid in other_pids]
        seq = _next_sequence(conn)
        conn.execute(
            """
            INSERT INTO stack_overrides (
                sequence, action, member_keys_json, member_ids_json,
                group_type, cover_photo_key, reason, created_at, undone_at
            ) VALUES (?, 'remove_outlier', ?, ?, NULL, NULL, ?, ?, NULL)
            """,
            (
                seq,
                json.dumps([outlier_key, *other_keys]),
                json.dumps([int(photo_id), *other_pids]),
                f"Removed outlier photo {photo_id} from stack",
                now,
            ),
        )
        # If the removed outlier was pinned as cover, clear that stale cover pin
        pref = conn.execute(
            "SELECT cover FROM stack_preferences WHERE stack_id = ?", (stack_id,)
        ).fetchone()
        if pref and pref["cover"] is not None and int(pref["cover"]) == int(photo_id):
            conn.execute(
                "UPDATE stack_preferences SET cover = NULL, cover_photo_key = NULL WHERE stack_id = ?",
                (stack_id,),
            )

    job_id = _rebuild_or_queue(
        db,
        data_dir,
        prefer_gpu,
        cached_evidence_only=cached_evidence_only,
        worker=worker,
        cache_store=cache_store,
    )
    queued = job_id is not None
    return {
        "status": "queued" if queued else "outlier_removed",
        "removed_photo_id": int(photo_id),
        "can_undo_correction": _can_undo_correction(db.get_conn()),
        "queued": queued,
        "job_id": job_id,
    }


def split_wrong_stack(
    db: Database,
    data_dir: Path,
    stack_id: str,
    *,
    prefer_gpu: bool = False,
    cached_evidence_only: bool = False,
    worker: Optional[Any] = None,
    cache_store: Optional[Any] = None,
) -> Dict[str, Any]:
    """Split all photos in a wrong stack so they no longer group together."""
    _ensure_not_grouping(db)
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_grouping(db)
        rows = conn.execute(
            """
            SELECT m.photo_id, p.file_path, p.sha256
            FROM stack_members m
            JOIN photos p ON p.id = m.photo_id
            WHERE m.stack_id = ? AND m.digest = p.sha256
            ORDER BY m.photo_id ASC
            """,
            (stack_id,),
        ).fetchall()
        if len(rows) < 2:
            raise StackOpsError("Stack not found or already split.", status_code=404)

        items = [(int(r["photo_id"]), photo_key(str(r["file_path"]), str(r["sha256"]))) for r in rows]
        seq = _next_sequence(conn)
        for (pid_a, key_a), (pid_b, key_b) in combinations(items, 2):
            conn.execute(
                """
                INSERT INTO stack_overrides (
                    sequence, action, member_keys_json, member_ids_json,
                    group_type, cover_photo_key, reason, created_at, undone_at
                ) VALUES (?, 'split_pair', ?, ?, NULL, NULL, ?, ?, NULL)
                """,
                (
                    seq,
                    json.dumps(sorted([key_a, key_b])),
                    json.dumps([pid_a, pid_b]),
                    f"Split wrong stack {stack_id[:8]}",
                    now,
                ),
            )

    job_id = _rebuild_or_queue(
        db,
        data_dir,
        prefer_gpu,
        cached_evidence_only=cached_evidence_only,
        worker=worker,
        cache_store=cache_store,
    )
    queued = job_id is not None
    return {
        "status": "queued" if queued else "stack_split",
        "split_stack_id": stack_id,
        "can_undo_correction": _can_undo_correction(db.get_conn()),
        "queued": queued,
        "job_id": job_id,
    }


def merge_photos_into_stack(
    db: Database,
    data_dir: Path,
    photo_ids: Sequence[int],
    *,
    group_type: str = "similar_stack",
    cover_photo_id: Optional[int] = None,
    prefer_gpu: bool = False,
    cached_evidence_only: bool = False,
    worker: Optional[Any] = None,
    cache_store: Optional[Any] = None,
) -> Dict[str, Any]:
    """Manually combine missed matches (or existing stacks containing them) into one stack."""
    if group_type not in ("near_duplicate", "similar_stack"):
        raise StackOpsError("Allowed manual stack types are 'near_duplicate' and 'similar_stack'.")
    clean_pids = list(dict.fromkeys(int(pid) for pid in photo_ids))
    if len(clean_pids) < 2:
        raise StackOpsError("Select at least two distinct photos to combine into a stack.")
    if cover_photo_id is not None and int(cover_photo_id) not in clean_pids:
        raise StackOpsError("Cover photo must belong to the selected photos.")

    _ensure_not_grouping(db)
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_grouping(db)
        ph = ",".join("?" for _ in clean_pids)
        rows = conn.execute(
            f"""
            SELECT id, file_path, sha256
            FROM photos
            WHERE id IN ({ph}) AND ingest_status = 'indexed'
            """,
            clean_pids,
        ).fetchall()
        if len(rows) != len(clean_pids):
            raise StackOpsError("One or more selected photos are unavailable.", status_code=404)

        # Expand if any selected photo currently belongs to an existing stack so we don't drop stack mates silently
        existing_stack_ids = {
            r["stack_id"]
            for r in conn.execute(
                f"SELECT DISTINCT stack_id FROM stack_members WHERE photo_id IN ({ph})",
                clean_pids,
            ).fetchall()
        }
        all_pids = set(clean_pids)
        if existing_stack_ids:
            s_ph = ",".join("?" for _ in existing_stack_ids)
            mate_rows = conn.execute(
                f"SELECT photo_id FROM stack_members WHERE stack_id IN ({s_ph})",
                list(existing_stack_ids),
            ).fetchall()
            for mr in mate_rows:
                all_pids.add(int(mr["photo_id"]))

        all_ph = ",".join("?" for _ in all_pids)
        all_rows = conn.execute(
            f"SELECT id, file_path, sha256 FROM photos WHERE id IN ({all_ph}) AND ingest_status = 'indexed' ORDER BY id ASC",
            list(all_pids),
        ).fetchall()
        keys = [photo_key(str(r["file_path"]), str(r["sha256"])) for r in all_rows]
        pids = [int(r["id"]) for r in all_rows]
        cover_key = None
        if cover_photo_id is not None:
            for r in all_rows:
                if int(r["id"]) == int(cover_photo_id):
                    cover_key = photo_key(str(r["file_path"]), str(r["sha256"]))
                    break

        seq = _next_sequence(conn)
        conn.execute(
            """
            INSERT INTO stack_overrides (
                sequence, action, member_keys_json, member_ids_json,
                group_type, cover_photo_key, reason, created_at, undone_at
            ) VALUES (?, 'merge_groups', ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                seq,
                json.dumps(sorted(keys)),
                json.dumps(pids),
                group_type,
                cover_key,
                "Manually combined missed matches",
                now,
            ),
        )

    job_id = _rebuild_or_queue(
        db,
        data_dir,
        prefer_gpu,
        cached_evidence_only=cached_evidence_only,
        worker=worker,
        cache_store=cache_store,
    )
    if job_id is not None:
        return {
            "status": "queued",
            "stack_id": None,
            "member_count": len(pids),
            "can_undo_correction": _can_undo_correction(db.get_conn()),
            "queued": True,
            "job_id": job_id,
        }

    conn = db.get_conn()
    new_row = conn.execute(
        "SELECT stack_id FROM stack_members WHERE photo_id = ?",
        (pids[0],),
    ).fetchone()
    new_stack_id = str(new_row["stack_id"]) if new_row else None

    if cover_photo_id is not None and new_stack_id is not None:
        with db.write_tx() as tx:
            tx.execute(
                """
                INSERT INTO stack_preferences(stack_id, cover, expanded, cover_photo_key, member_keys_json)
                VALUES (?, ?, 0, ?, ?)
                ON CONFLICT(stack_id) DO UPDATE SET
                    cover = excluded.cover,
                    cover_photo_key = excluded.cover_photo_key,
                    expanded = 0
                """,
                (new_stack_id, int(cover_photo_id), cover_key, json.dumps(sorted(keys))),
            )
            refresh_covers = getattr(db, "refresh_stack_covers", None)
            if callable(refresh_covers):
                refresh_covers(tx, stack_ids=[new_stack_id])

    return {
        "status": "merged",
        "stack_id": new_stack_id,
        "member_count": len(pids),
        "can_undo_correction": _can_undo_correction(db.get_conn()),
        "queued": False,
        "job_id": None,
    }


def undo_last_stack_correction(
    db: Database,
    data_dir: Path,
    *,
    prefer_gpu: bool = False,
    cached_evidence_only: bool = False,
    worker: Optional[Any] = None,
    cache_store: Optional[Any] = None,
) -> Dict[str, Any]:
    """Undo the latest stack correction sequence persistently."""
    _ensure_not_grouping(db)
    now = utc_now_iso()
    with db.write_tx() as conn:
        _ensure_not_grouping(db)
        row = conn.execute(
            "SELECT MAX(sequence) AS max_seq FROM stack_overrides WHERE undone_at IS NULL"
        ).fetchone()
        if not row or row["max_seq"] is None:
            raise StackOpsError("No stack correction available to undo.", status_code=404)
        seq = int(row["max_seq"])
        conn.execute(
            "UPDATE stack_overrides SET undone_at = ? WHERE sequence = ? AND undone_at IS NULL",
            (now, seq),
        )

    job_id = _rebuild_or_queue(
        db,
        data_dir,
        prefer_gpu,
        cached_evidence_only=cached_evidence_only,
        worker=worker,
        cache_store=cache_store,
    )
    queued = job_id is not None
    return {
        "status": "queued" if queued else "undone",
        "undone_sequence": seq,
        "can_undo_correction": _can_undo_correction(db.get_conn()),
        "queued": queued,
        "job_id": job_id,
    }


def list_stack_review_suggestions(db: Database) -> Dict[str, Any]:
    """Return uncertain pair suggestions kept outside collapsed groups."""
    conn = db.get_conn()
    rows = conn.execute(
        """
        SELECT s.id, s.left_photo_id, s.right_photo_id, s.group_type, s.confidence, s.reason, s.status,
               lp.file_name AS left_name, rp.file_name AS right_name
        FROM stack_review_suggestions s
        JOIN photos lp ON lp.id = s.left_photo_id
        JOIN photos rp ON rp.id = s.right_photo_id
        WHERE s.status = 'pending'
          AND lp.ingest_status = 'indexed'
          AND rp.ingest_status = 'indexed'
        ORDER BY s.confidence DESC, s.id ASC
        """
    ).fetchall()
    return {
        "can_undo_correction": _can_undo_correction(conn),
        "items": [
            {
                "id": int(r["id"]),
                "left_photo_id": int(r["left_photo_id"]),
                "right_photo_id": int(r["right_photo_id"]),
                "left_file_name": str(r["left_name"]),
                "right_file_name": str(r["right_name"]),
                "left_thumbnail_url": f"/api/media/thumb/{r['left_photo_id']}",
                "right_thumbnail_url": f"/api/media/thumb/{r['right_photo_id']}",
                "group_type": str(r["group_type"]),
                "confidence": float(r["confidence"]),
                "reason": str(r["reason"]),
            }
            for r in rows
        ],
    }


def resolve_stack_review_suggestion(
    db: Database,
    data_dir: Path,
    suggestion_id: int,
    action: str,
    *,
    prefer_gpu: bool = False,
    cached_evidence_only: bool = False,
    worker: Optional[Any] = None,
    cache_store: Optional[Any] = None,
) -> Dict[str, Any]:
    if action not in ("accept", "dismiss", "reject"):
        raise StackOpsError("Action must be 'accept', 'dismiss', or 'reject'.")
    if action in ("accept", "reject"):
        _ensure_not_grouping(db)
    conn = db.get_conn()
    row = conn.execute(
        "SELECT * FROM stack_review_suggestions WHERE id = ?",
        (int(suggestion_id),),
    ).fetchone()
    if row is None:
        raise StackOpsError("Review suggestion not found.", status_code=404)

    if action == "accept":
        gtype = str(row["group_type"]) if row["group_type"] in ("near_duplicate", "similar_stack") else "similar_stack"
        res = merge_photos_into_stack(
            db,
            data_dir,
            [int(row["left_photo_id"]), int(row["right_photo_id"])],
            group_type=gtype,
            prefer_gpu=prefer_gpu,
            cached_evidence_only=cached_evidence_only,
            worker=worker,
            cache_store=cache_store,
        )
        with db.write_tx() as tx:
            tx.execute(
                "UPDATE stack_review_suggestions SET status = 'accepted' WHERE id = ?",
                (int(suggestion_id),),
            )
        return {
            **res,
            "suggestion_id": int(suggestion_id),
            "status": "queued" if res.get("queued") else "accepted",
        }

    now = utc_now_iso()
    with db.write_tx() as tx:
        if action == "reject":
            _ensure_not_grouping(db)
            seq = _next_sequence(tx)
            tx.execute(
                """
                INSERT INTO stack_overrides (
                    sequence, action, member_keys_json, member_ids_json,
                    group_type, cover_photo_key, reason, created_at, undone_at
                ) VALUES (?, 'split_pair', ?, ?, NULL, NULL, ?, ?, NULL)
                """,
                (
                    seq,
                    json.dumps(sorted([str(row["left_key"]), str(row["right_key"])])),
                    json.dumps([int(row["left_photo_id"]), int(row["right_photo_id"])]),
                    "Rejected uncertain stack suggestion",
                    now,
                ),
            )
            tx.execute(
                "UPDATE stack_review_suggestions SET status = 'rejected' WHERE id = ?",
                (int(suggestion_id),),
            )
        else:
            tx.execute(
                "UPDATE stack_review_suggestions SET status = 'dismissed' WHERE id = ?",
                (int(suggestion_id),),
            )
    job_id: Optional[str] = None
    if action == "reject":
        job_id = _rebuild_or_queue(
            db,
            data_dir,
            prefer_gpu,
            cached_evidence_only=cached_evidence_only,
            worker=worker,
            cache_store=cache_store,
        )
    queued = job_id is not None
    return {
        "status": "queued" if queued else ("rejected" if action == "reject" else "dismissed"),
        "suggestion_id": int(suggestion_id),
        "can_undo_correction": _can_undo_correction(db.get_conn()),
        "queued": queued,
        "job_id": job_id,
    }
