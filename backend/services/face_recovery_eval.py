"""Offline read-only evaluation for V2.1 profile match diagnostics and unassigned face recovery.

Labels must live outside tracked repository files (e.g. a private CSV or JSONL file).
Format (CSV with header or JSONL):
    task,query_id,candidate_id,label,split
    profile,2,38,same,dev
    unassigned,2,145,same,holdout
    unassigned,2,146,different,holdout
    unassigned,2,147,unsure,holdout

Notes:
    - Never uses current predicted cluster memberships as ground truth.
    - Never marks an unreviewed candidate as wrong.
    - Excludes the candidate face, its SHA-256 copies, and same-burst frames
      (within burst_window_sec of the candidate photo's taken_at/effective_at or same stack_id)
      from target exemplars during evaluation.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.services.face_recovery import _score_unassigned_face
from backend.services.identity_diagnostics import ReadOnlyDatabase
from backend.services.identity_suggestions import (
    DEFAULT_MODEL_NAME,
    MAX_EXEMPLARS_PER_PROFILE,
    ProfileEntry,
    ProfileIndexSnapshot,
    _build_profile_index_snapshot,
    _evaluate_candidates_for_profile,
    parse_valid_embedding,
    select_profile_exemplars,
)


def _parse_iso_ts(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def load_label_rows(labels_path: Path) -> List[Dict[str, Any]]:
    """Load private evaluation labels from CSV or JSONL without modifying files."""
    path = Path(labels_path)
    if not path.is_file():
        raise FileNotFoundError(f"Label file not found: {path}")

    rows: List[Dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            rows.append(_normalize_label_row(obj))
    else:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for obj in reader:
                rows.append(_normalize_label_row(obj))
    return rows


def _normalize_label_row(obj: Dict[str, Any]) -> Dict[str, Any]:
    task = str(obj.get("task", "unassigned")).strip().lower()
    if task not in ("profile", "unassigned"):
        raise ValueError(f"Unsupported task '{task}'; expected 'profile' or 'unassigned'")
    label = str(obj.get("label", "")).strip().lower()
    if label not in ("same", "different", "unsure"):
        raise ValueError(f"Unsupported label '{label}'; expected same|different|unsure")
    return {
        "task": task,
        "query_id": int(obj["query_id"]),
        "candidate_id": int(obj["candidate_id"]),
        "label": label,
        "split": str(obj.get("split", "all")).strip().lower() or "all",
    }


def _build_filtered_target_entry(
    conn: Any,
    target_person_id: int,
    *,
    excluded_sha256: Optional[str],
    excluded_ts: Optional[float],
    excluded_stack_id: Optional[str],
    excluded_photo_id: int,
    burst_window_sec: float,
    model_name: str,
) -> Optional[ProfileEntry]:
    """Rebuild target exemplars and centroid excluding the candidate, its copies, and same-burst frames."""
    p_row = conn.execute(
        "SELECT id, name, is_user_named, avatar_path, face_count, photo_count FROM person_clusters WHERE id = ?",
        (int(target_person_id),),
    ).fetchone()
    if p_row is None:
        return None

    has_stacks = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stack_members'"
        ).fetchone()
        is not None
    )
    stack_join = "LEFT JOIN stack_members sm ON sm.photo_id = p.id" if has_stacks else ""
    stack_col = ", sm.stack_id AS stack_id" if has_stacks else ", NULL AS stack_id"

    face_rows = conn.execute(
        f"""
        SELECT f.id, f.photo_id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
               f.det_score, f.embedding, f.embedding_model,
               p.thumbnail_path, p.sha256, p.taken_at, p.effective_at
               {stack_col}
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        {stack_join}
        WHERE p.ingest_status = 'indexed'
          AND f.person_cluster_id = ?
          AND NOT EXISTS (
              SELECT 1 FROM face_overrides fo WHERE fo.face_id = f.id AND fo.removed = 1
          )
        ORDER BY f.id ASC
        """,
        (int(target_person_id),),
    ).fetchall()

    kept_rows = []
    for r in face_rows:
        pid = int(r["photo_id"])
        if pid == int(excluded_photo_id):
            continue
        if excluded_sha256 and str(r["sha256"]) == excluded_sha256:
            continue
        if excluded_stack_id and r["stack_id"] and str(r["stack_id"]) == excluded_stack_id:
            continue
        if excluded_ts is not None and burst_window_sec > 0:
            r_ts = _parse_iso_ts(r["taken_at"] or r["effective_at"])
            if r_ts is not None and abs(r_ts - excluded_ts) <= burst_window_sec:
                continue
        kept_rows.append(r)

    exemplars, metas, dim = select_profile_exemplars(
        kept_rows,
        model_name=model_name,
        max_exemplars=MAX_EXEMPLARS_PER_PROFILE,
    )
    centroid = None
    if exemplars.shape[0] > 0:
        vecs = []
        for fr in kept_rows:
            if (fr["embedding_model"] or DEFAULT_MODEL_NAME) != model_name:
                continue
            v = parse_valid_embedding(fr["embedding"], expected_dim=dim)
            if v is not None:
                vecs.append(v)
        if vecs:
            mean_v = np.mean(np.vstack(vecs), axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 1e-6:
                centroid = (mean_v / norm).astype(np.float32, copy=False)

    return ProfileEntry(
        person_id=int(p_row["id"]),
        name=str(p_row["name"]),
        is_user_named=bool(p_row["is_user_named"]),
        avatar_url=None,
        face_count=int(p_row["face_count"]),
        photo_count=int(p_row["photo_count"]),
        identity_id=None,
        exemplars=exemplars,
        exemplar_metas=metas,
        centroid=centroid,
        dim=dim,
    )


def evaluate_recovery(
    db: Any,
    label_rows: Sequence[Dict[str, Any]],
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    burst_window_sec: float = 60.0,
    split_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate Task 1 (existing profiles) and Task 2 (unassigned faces) against labeled rows."""
    conn = db.get_conn()
    version = db.get_membership_version(conn)

    tracemalloc.start()
    t0 = time.perf_counter()
    snapshot: ProfileIndexSnapshot = _build_profile_index_snapshot(db, version, model_name)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    filtered = [
        r for r in label_rows if not split_filter or r["split"] == split_filter
    ]

    # ------------------------------------------------------------------
    # Task 1: Existing profile suggestions
    # ------------------------------------------------------------------
    profile_rows = [r for r in filtered if r["task"] == "profile"]
    profile_by_query: Dict[int, Dict[int, str]] = {}
    for r in profile_rows:
        profile_by_query.setdefault(r["query_id"], {})[r["candidate_id"]] = r["label"]

    task1_shown_correct = 0
    task1_shown_wrong = 0
    task1_shown_unknown = 0
    task1_within_top5 = 0
    task1_outside_top5 = 0
    task1_known_same_total = 0
    task1_details: List[Dict[str, Any]] = []

    for qid, cand_labels in sorted(profile_by_query.items()):
        verified, diag = _evaluate_candidates_for_profile(
            snapshot, qid, collect_diagnostics=True
        )
        top5_ids = [int(item["person_id"]) for item in verified[:5]]
        for cid in top5_ids:
            lbl = cand_labels.get(cid)
            if lbl == "same":
                task1_shown_correct += 1
            elif lbl == "different":
                task1_shown_wrong += 1
            else:
                task1_shown_unknown += 1

        for cid, lbl in sorted(cand_labels.items()):
            if lbl == "same":
                task1_known_same_total += 1
                d_entry = diag.get(cid, {})
                v_rank = d_entry.get("verified_rank")
                if v_rank is not None and v_rank <= 5:
                    task1_within_top5 += 1
                else:
                    task1_outside_top5 += 1
                task1_details.append(
                    {
                        "query_id": qid,
                        "candidate_id": cid,
                        "verified_rank": v_rank,
                        "first_exclusion": d_entry.get("first_exclusion"),
                    }
                )

    # ------------------------------------------------------------------
    # Task 2: Unassigned detections (Centroid vs Multi-Exemplar on identical pool)
    # ------------------------------------------------------------------
    unassigned_rows = [r for r in filtered if r["task"] == "unassigned"]
    unassigned_by_query: Dict[int, Dict[int, str]] = {}
    for r in unassigned_rows:
        unassigned_by_query.setdefault(r["query_id"], {})[r["candidate_id"]] = r["label"]

    has_stacks = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stack_members'"
        ).fetchone()
        is not None
    )
    stack_join = "LEFT JOIN stack_members sm ON sm.photo_id = p.id" if has_stacks else ""
    stack_col = ", sm.stack_id AS stack_id" if has_stacks else ", NULL AS stack_id"

    face_meta_by_id: Dict[int, Any] = {}
    if unassigned_rows:
        fids = sorted({r["candidate_id"] for r in unassigned_rows})
        ph = ",".join("?" for _ in fids)
        f_rows = conn.execute(
            f"""
            SELECT f.id, f.photo_id, f.det_score, f.embedding, f.embedding_model,
                   p.sha256, p.taken_at, p.effective_at
                   {stack_col}
            FROM faces f
            JOIN photos p ON p.id = f.photo_id
            {stack_join}
            WHERE f.id IN ({ph})
            """,
            fids,
        ).fetchall()
        face_meta_by_id = {int(r["id"]): r for r in f_rows}

    task2_results: Dict[str, Any] = {}
    for scoring_mode in ("centroid", "multi_exemplar"):
        reviewed_top10_total = 0
        reviewed_top10_correct = 0
        reviewed_top10_wrong = 0
        top10_total_shown = 0
        top10_unreviewed = 0
        known_pos_supplied = 0
        known_pos_retrieved_top10 = 0
        abstentions = 0
        warm_times_ms: List[float] = []

        for qid, cand_labels in sorted(unassigned_by_query.items()):
            q_profile = snapshot.profiles.get(qid)
            if q_profile is None:
                continue
            other_profiles = [p for pid, p in snapshot.profiles.items() if pid != qid]

            scored_items: List[Tuple[float, float, int, str]] = []
            t_q0 = time.perf_counter()
            for fid, lbl in sorted(cand_labels.items()):
                if lbl == "same":
                    known_pos_supplied += 1
                frow = face_meta_by_id.get(fid)
                if frow is None:
                    abstentions += 1
                    continue
                vec = parse_valid_embedding(frow["embedding"])
                if vec is None:
                    abstentions += 1
                    continue

                # Leak-free target entry excluding this candidate, copies & same-burst frames
                excl_ts = _parse_iso_ts(frow["taken_at"] or frow["effective_at"])
                clean_target = _build_filtered_target_entry(
                    conn,
                    qid,
                    excluded_sha256=str(frow["sha256"]),
                    excluded_ts=excl_ts,
                    excluded_stack_id=frow["stack_id"],
                    excluded_photo_id=int(frow["photo_id"]),
                    burst_window_sec=burst_window_sec,
                    model_name=model_name,
                )
                if clean_target is None or clean_target.exemplars.shape[0] == 0:
                    abstentions += 1
                    continue

                res = _score_unassigned_face(
                    vec,
                    clean_target,
                    other_profiles,
                    scoring_mode=scoring_mode,
                )
                if not res["eligible"] or res["score"] is None:
                    abstentions += 1
                    continue
                scored_items.append((float(res["score"]), float(frow["det_score"]), fid, lbl))

            warm_times_ms.append((time.perf_counter() - t_q0) * 1000.0)
            scored_items.sort(key=lambda t: (-t[0], -t[1], t[2]))
            top10 = scored_items[:10]
            top10_total_shown += len(top10)
            for _, _, _, lbl in top10:
                if lbl == "same":
                    reviewed_top10_total += 1
                    reviewed_top10_correct += 1
                    known_pos_retrieved_top10 += 1
                elif lbl == "different":
                    reviewed_top10_total += 1
                    reviewed_top10_wrong += 1
                else:
                    top10_unreviewed += 1

        task2_results[scoring_mode] = {
            "top10_shown": top10_total_shown,
            "reviewed_top10_total": reviewed_top10_total,
            "reviewed_top10_correct": reviewed_top10_correct,
            "reviewed_top10_wrong": reviewed_top10_wrong,
            "top10_unsure_or_unreviewed": top10_unreviewed,
            "precision_among_reviewed_top10": {
                "numerator": reviewed_top10_correct,
                "denominator": reviewed_top10_total,
                "value": (
                    round(reviewed_top10_correct / reviewed_top10_total, 4)
                    if reviewed_top10_total > 0
                    else None
                ),
            },
            "judged_coverage_in_top10": {
                "numerator": reviewed_top10_total,
                "denominator": top10_total_shown,
                "value": (
                    round(reviewed_top10_total / top10_total_shown, 4)
                    if top10_total_shown > 0
                    else None
                ),
            },
            "known_positives_retrieved_top10": {
                "numerator": known_pos_retrieved_top10,
                "denominator": known_pos_supplied,
                "value": (
                    round(known_pos_retrieved_top10 / known_pos_supplied, 4)
                    if known_pos_supplied > 0
                    else None
                ),
            },
            "abstentions": abstentions,
            "warm_query_latency_ms": round(
                float(np.mean(warm_times_ms)) if warm_times_ms else 0.0, 3
            ),
        }

    return {
        "model_name": model_name,
        "split": split_filter or "all",
        "burst_window_sec": burst_window_sec,
        "cold_snapshot_latency_ms": round(cold_ms, 3),
        "snapshot_memory_bytes": snapshot.estimated_memory_bytes(),
        "peak_traced_memory_bytes": int(peak_mem_bytes),
        "task1_existing_profiles": {
            "queries_evaluated": len(profile_by_query),
            "shown_top5_correct": task1_shown_correct,
            "shown_top5_wrong": task1_shown_wrong,
            "shown_top5_unknown": task1_shown_unknown,
            "known_same_total": task1_known_same_total,
            "ranked_within_top5": task1_within_top5,
            "outside_top5_or_excluded": task1_outside_top5,
            "details": task1_details,
        },
        "task2_unassigned_faces": task2_results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline evaluation for V2.1 profile suggestions and unassigned face recovery."
    )
    parser.add_argument("--db", required=True, help="Read-only SQLite catalog path.")
    parser.add_argument("--labels", required=True, help="External CSV or JSONL label file.")
    parser.add_argument("--split", default=None, help="Optional split filter (e.g. dev, holdout).")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--burst-window-sec", type=float, default=60.0)
    args = parser.parse_args(argv)

    db = ReadOnlyDatabase(Path(args.db))
    try:
        rows = load_label_rows(Path(args.labels))
        report = evaluate_recovery(
            db,
            rows,
            model_name=args.model,
            burst_window_sec=args.burst_window_sec,
            split_filter=args.split,
        )
        print(json.dumps(report, indent=2))
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
