"""Read-only diagnostic tool explaining what V2 Find Matches misses and summarizing detection eligibility.

Usage:
    backend\\.venv\\Scripts\\python.exe -m backend.services.identity_diagnostics ^
        --db path\\to\\copy.db --person-id 2 --expected-id 38 40
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set

from backend.services.identity_suggestions import (
    DEFAULT_MODEL_NAME,
    _build_profile_index_snapshot,
    _evaluate_candidates_for_profile,
    parse_valid_embedding,
)


class ReadOnlyDatabase:
    """Minimal read-only Database adapter for strict non-mutating diagnostics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Database file not found: {self.db_path}")
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA query_only = ON;")

    def get_conn(self) -> sqlite3.Connection:
        return self._conn

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        raise PermissionError("Read-only diagnostic mode: writes to the input catalog are prohibited.")
        yield  # pragma: no cover

    def get_membership_version(self, conn: Optional[sqlite3.Connection] = None) -> int:
        c = conn or self._conn
        try:
            row = c.execute(
                "SELECT value FROM people_state WHERE key = 'membership_version'"
            ).fetchone()
            return int(row["value"]) if row else 1
        except sqlite3.Error:
            return 1

    def close(self) -> None:
        self._conn.close()


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _compute_detection_counts(
    conn: sqlite3.Connection,
    *,
    target_person_id: int,
    target_identity_id: Optional[str],
    target_dim: int,
    model_name: str,
) -> Dict[str, Any]:
    """Compute disjoint detection counts and explicit provenance breakdown for a target profile."""
    has_face_overrides = _table_exists(conn, "face_overrides")
    has_face_rej = _table_exists(conn, "face_identity_rejections")
    has_face_dismiss = _table_exists(conn, "face_recovery_dismissals")

    rows = conn.execute(
        """
        SELECT f.id, f.photo_id, f.person_cluster_id, f.embedding, f.embedding_model
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        WHERE p.ingest_status = 'indexed'
        ORDER BY f.id ASC
        """
    ).fetchall()

    removed_ids: Set[int] = set()
    if has_face_overrides:
        removed_ids = {
            int(r["face_id"])
            for r in conn.execute("SELECT face_id FROM face_overrides WHERE removed = 1").fetchall()
        }

    target_photo_ids: Set[int] = {
        int(r["photo_id"])
        for r in rows
        if r["person_cluster_id"] is not None and int(r["person_cluster_id"]) == int(target_person_id)
    }

    rejected_face_ids: Set[int] = set()
    dismissed_face_ids: Set[int] = set()
    if target_identity_id:
        if has_face_rej:
            rejected_face_ids = {
                int(r["face_id"])
                for r in conn.execute(
                    "SELECT face_id FROM face_identity_rejections WHERE identity_id = ?",
                    (target_identity_id,),
                ).fetchall()
            }
        if has_face_dismiss:
            dismissed_face_ids = {
                int(r["face_id"])
                for r in conn.execute(
                    "SELECT face_id FROM face_recovery_dismissals WHERE identity_id = ?",
                    (target_identity_id,),
                ).fetchall()
            }

    assigned_count = 0
    explicitly_removed_count = 0
    unassigned_non_removed_count = 0

    # Disjoint breakdown of unassigned_non_removed_count
    unassigned_breakdown: Counter[str] = Counter()
    # Provenance breakdown across all unassigned_non_removed_count
    unassigned_provenance: Counter[str] = Counter()

    for r in rows:
        fid = int(r["id"])
        if fid in removed_ids:
            explicitly_removed_count += 1
            continue
        if r["person_cluster_id"] is not None:
            assigned_count += 1
            continue

        unassigned_non_removed_count += 1
        raw_model = r["embedding_model"]
        if raw_model is None:
            unassigned_provenance["legacy_unknown_model_null"] += 1
        elif raw_model == model_name:
            unassigned_provenance["verified_target_model"] += 1
        else:
            unassigned_provenance["other_model"] += 1

        vec = parse_valid_embedding(r["embedding"])
        if vec is None:
            unassigned_breakdown["invalid_vector"] += 1
            continue
        eff_model = raw_model or DEFAULT_MODEL_NAME
        if eff_model != model_name or (target_dim > 0 and int(vec.shape[0]) != target_dim):
            unassigned_breakdown["incompatible_model_or_dim"] += 1
            continue
        if int(r["photo_id"]) in target_photo_ids:
            unassigned_breakdown["excluded_same_photo_conflict"] += 1
            continue
        if fid in rejected_face_ids:
            unassigned_breakdown["excluded_prior_rejection"] += 1
            continue
        if fid in dismissed_face_ids:
            unassigned_breakdown["excluded_temporary_dismissal"] += 1
            continue
        if raw_model is None:
            unassigned_breakdown["eligible_legacy_unknown_model"] += 1
        else:
            unassigned_breakdown["eligible_verified_model"] += 1

    otherwise_eligible_total = (
        unassigned_breakdown["eligible_verified_model"]
        + unassigned_breakdown["eligible_legacy_unknown_model"]
    )
    return {
        "total_indexed_detections": len(rows),
        "disjoint_assignment_partition": {
            "assigned": assigned_count,
            "explicitly_removed": explicitly_removed_count,
            "unassigned_non_removed": unassigned_non_removed_count,
        },
        "unassigned_disjoint_breakdown": {
            "invalid_vector": unassigned_breakdown["invalid_vector"],
            "incompatible_model_or_dim": unassigned_breakdown["incompatible_model_or_dim"],
            "excluded_same_photo_conflict": unassigned_breakdown["excluded_same_photo_conflict"],
            "excluded_prior_rejection": unassigned_breakdown["excluded_prior_rejection"],
            "excluded_temporary_dismissal": unassigned_breakdown["excluded_temporary_dismissal"],
            "eligible_verified_model": unassigned_breakdown["eligible_verified_model"],
            "eligible_legacy_unknown_model": unassigned_breakdown["eligible_legacy_unknown_model"],
            "otherwise_eligible_total": otherwise_eligible_total,
        },
        "unassigned_provenance": {
            "verified_target_model": unassigned_provenance["verified_target_model"],
            "legacy_unknown_model_null": unassigned_provenance["legacy_unknown_model_null"],
            "other_model": unassigned_provenance["other_model"],
            "legacy_compatibility_note": (
                "Legacy faces with embedding_model IS NULL are not treated as verified; "
                "V2 compatibility assumes they match the default pipeline unless re-indexed."
            ),
        },
    }


def diagnose_profile_misses(
    db: Any,
    person_id: int,
    *,
    expected_ids: Sequence[int] = (),
    expected_version: Optional[int] = None,
    model_name: str = DEFAULT_MODEL_NAME,
) -> Dict[str, Any]:
    """Produce a read-only diagnostic report explaining what V2 Find Matches surfaces or excludes."""
    conn = db.get_conn()
    version = db.get_membership_version(conn)
    snapshot = _build_profile_index_snapshot(db, version, model_name)

    dismissed_for_query: Set[int] = set()
    if _table_exists(conn, "person_suggestion_dismissals"):
        dismissed_for_query = {
            int(r["candidate_person_id"])
            for r in conn.execute(
                "SELECT candidate_person_id FROM person_suggestion_dismissals WHERE source_person_id = ?",
                (int(person_id),),
            ).fetchall()
        }

    verified, forward_diag = _evaluate_candidates_for_profile(
        snapshot,
        int(person_id),
        dismissed_ids=dismissed_for_query,
        collect_diagnostics=True,
    )

    q = snapshot.profiles.get(int(person_id))
    stale_warnings: List[str] = []
    if expected_version is not None and int(expected_version) != int(version):
        stale_warnings.append(
            f"Membership version mismatch: expected {expected_version}, snapshot is at {version}."
        )
    if q is None:
        stale_warnings.append(f"Query profile {person_id} does not exist in this snapshot.")
    if _table_exists(conn, "identity_groups"):
        unresolved = conn.execute(
            "SELECT COUNT(*) AS cnt FROM identity_groups WHERE needs_review = 1"
        ).fetchone()["cnt"]
        if unresolved:
            stale_warnings.append(f"{int(unresolved)} saved identity decision(s) need review.")

    # Compute reverse diagnostics (candidate -> query) for expected IDs and surfaced candidates
    inspect_ids: List[int] = []
    for eid in expected_ids:
        if int(eid) != int(person_id) and int(eid) not in inspect_ids:
            inspect_ids.append(int(eid))

    expected_reports: List[Dict[str, Any]] = []
    for eid in inspect_ids:
        c = snapshot.profiles.get(eid)
        if c is None:
            expected_reports.append(
                {
                    "candidate_id": eid,
                    "snapshot_present": False,
                    "first_exclusion": "candidate_missing",
                    "forward_query_to_candidate": None,
                    "reverse_candidate_to_query": None,
                }
            )
            continue

        dismissed_for_c: Set[int] = set()
        if _table_exists(conn, "person_suggestion_dismissals"):
            dismissed_for_c = {
                int(r["candidate_person_id"])
                for r in conn.execute(
                    "SELECT candidate_person_id FROM person_suggestion_dismissals WHERE source_person_id = ?",
                    (eid,),
                ).fetchall()
            }
        _, rev_diag = _evaluate_candidates_for_profile(
            snapshot,
            eid,
            dismissed_ids=dismissed_for_c,
            collect_diagnostics=True,
        )
        fwd = forward_diag.get(eid)
        rev = rev_diag.get(int(person_id))
        expected_reports.append(
            {
                "candidate_id": eid,
                "snapshot_present": True,
                "candidate_snapshot": {
                    "person_id": c.person_id,
                    "name": c.name,
                    "identity_id": c.identity_id,
                    "face_count": c.face_count,
                    "photo_count": c.photo_count,
                    "exemplar_count": int(c.exemplars.shape[0]),
                    "dim": c.dim,
                },
                "first_exclusion": fwd["first_exclusion"] if fwd else "unknown",
                "reverse_first_exclusion": rev["first_exclusion"] if rev else "unknown",
                "forward_query_to_candidate": fwd,
                "reverse_candidate_to_query": rev,
            }
        )

    exclusion_summary = Counter(item["first_exclusion"] for item in forward_diag.values())
    counts = _compute_detection_counts(
        conn,
        target_person_id=int(person_id),
        target_identity_id=q.identity_id if q else None,
        target_dim=q.dim if q else 0,
        model_name=model_name,
    )

    return {
        "membership_version": version,
        "model_name": model_name,
        "stale_membership": bool(stale_warnings),
        "stale_warnings": stale_warnings,
        "query_snapshot": (
            {
                "person_id": q.person_id,
                "name": q.name,
                "identity_id": q.identity_id,
                "face_count": q.face_count,
                "photo_count": q.photo_count,
                "exemplar_count": int(q.exemplars.shape[0]),
                "dim": q.dim,
            }
            if q
            else None
        ),
        "surfaced_top_five": [
            {
                "person_id": item["person_id"],
                "name": item["name"],
                "photo_count": item["photo_count"],
                "similarity": item["similarity"],
                "peak_similarity": item["peak_similarity"],
                "support_photos": item["support_photos"],
            }
            for item in verified
            if item["person_id"] not in dismissed_for_query
        ][:5],
        "expected_candidates": expected_reports,
        "exclusion_counts_across_profiles": dict(sorted(exclusion_summary.items())),
        "detection_counts": counts,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only V2 Find Matches diagnostic and detection eligibility report."
    )
    parser.add_argument("--db", required=True, help="Path to SQLite catalog (opened strictly read-only).")
    parser.add_argument("--person-id", type=int, required=True, help="Query profile ID in this snapshot.")
    parser.add_argument(
        "--expected-id",
        type=int,
        nargs="*",
        default=[],
        help="Optional expected candidate profile IDs to explain in both directions.",
    )
    parser.add_argument(
        "--expected-version",
        type=int,
        default=None,
        help="Optional expected membership_version to check for stale references.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Model name to evaluate (default: buffalo_s).")
    args = parser.parse_args(argv)

    db = ReadOnlyDatabase(Path(args.db))
    try:
        report = diagnose_profile_misses(
            db,
            args.person_id,
            expected_ids=args.expected_id,
            expected_version=args.expected_version,
            model_name=args.model,
        )
        print(json.dumps(report, indent=2))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
