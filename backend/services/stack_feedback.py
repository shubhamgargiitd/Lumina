"""Local stack feedback capture and replay format (V2.3).

Feedback records live outside tracked files in JSONL format and support:
- correct_group: {"type": "correct_group", "photo_keys": [...], "group_type": "similar_stack"}
- false_merge: {"type": "false_merge", "photo_keys": [key_a, key_b]}
- missed_pair: {"type": "missed_pair", "photo_keys": [key_a, key_b], "group_type": "similar_stack"}
- preferred_cover: {"type": "preferred_cover", "photo_keys": [...], "cover_key": key}

Unreviewed photo pairs remain explicitly unknown and are never treated as negatives.
"""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.db import Database, utc_now_iso
from backend.stacks import photo_key

VALID_FEEDBACK_TYPES = ("correct_group", "false_merge", "missed_pair", "preferred_cover")


def append_stack_feedback(feedback_path: Path, event: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and append one owner stack feedback record to a local JSONL file."""
    ftype = str(event.get("type", "")).strip()
    if ftype not in VALID_FEEDBACK_TYPES:
        raise ValueError(f"Unsupported feedback type: {ftype!r}")
    keys = [str(k) for k in event.get("photo_keys", []) if str(k)]
    if len(set(keys)) < 2:
        raise ValueError("Feedback record requires at least two distinct photo_keys.")
    record = {
        "type": ftype,
        "photo_keys": sorted(set(keys)),
        "group_type": event.get("group_type"),
        "cover_key": event.get("cover_key"),
        "recorded_at": event.get("recorded_at") or utc_now_iso(),
    }
    if ftype == "preferred_cover" and record["cover_key"] not in record["photo_keys"]:
        raise ValueError("preferred_cover requires cover_key to be in photo_keys.")

    path = Path(feedback_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def load_stack_feedback(feedback_path: Path) -> List[Dict[str, Any]]:
    path = Path(feedback_path)
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def replay_stack_feedback(db: Database, feedback_path: Path) -> Dict[str, Any]:
    """Measure current stack predictions against captured owner feedback without inferring unreviewed pairs."""
    records = load_stack_feedback(feedback_path)
    conn = db.get_conn()
    photo_rows = conn.execute(
        """
        SELECT p.id, p.file_path, p.sha256, m.stack_id, s.cover
        FROM photos p
        LEFT JOIN stack_members m ON m.photo_id = p.id AND m.digest = p.sha256
        LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
        WHERE p.ingest_status = 'indexed'
        """
    ).fetchall()

    key_to_stack: Dict[str, Optional[str]] = {}
    key_to_pid: Dict[str, int] = {}
    stack_to_keys: Dict[str, Set[str]] = {}
    stack_to_cover: Dict[str, Optional[int]] = {}
    for r in photo_rows:
        k = photo_key(str(r["file_path"]), str(r["sha256"]))
        pid = int(r["id"])
        sid = str(r["stack_id"]) if r["stack_id"] is not None else None
        key_to_stack[k] = sid
        key_to_pid[k] = pid
        if sid is not None:
            stack_to_keys.setdefault(sid, set()).add(k)
            if r["cover"] is not None:
                stack_to_cover[sid] = int(r["cover"])

    correct_total = correct_ok = 0
    false_merge_total = false_merge_ok = 0
    missed_total = missed_ok = 0
    cover_total = cover_ok = 0

    for rec in records:
        ftype = rec["type"]
        keys = [str(k) for k in rec["photo_keys"] if str(k) in key_to_stack]
        if len(keys) < 2:
            continue
        if ftype == "correct_group":
            correct_total += 1
            sids = {key_to_stack[k] for k in keys}
            if len(sids) == 1:
                sid = next(iter(sids))
                if sid is not None and stack_to_keys.get(sid) == set(keys):
                    correct_ok += 1
        elif ftype == "false_merge":
            for a, b in combinations(keys, 2):
                false_merge_total += 1
                if key_to_stack[a] is None or key_to_stack[a] != key_to_stack[b]:
                    false_merge_ok += 1
        elif ftype == "missed_pair":
            for a, b in combinations(keys, 2):
                missed_total += 1
                if key_to_stack[a] is not None and key_to_stack[a] == key_to_stack[b]:
                    missed_ok += 1
        elif ftype == "preferred_cover":
            cover_key = str(rec.get("cover_key") or "")
            if cover_key in key_to_pid:
                cover_total += 1
                sid = key_to_stack.get(cover_key)
                if sid is not None and stack_to_cover.get(sid) == key_to_pid[cover_key]:
                    cover_ok += 1

    return {
        "feedback_records": len(records),
        "unreviewed_policy": "unknown",
        "correct_groups_intact": {"numerator": correct_ok, "denominator": correct_total},
        "false_merges_separated": {"numerator": false_merge_ok, "denominator": false_merge_total},
        "missed_pairs_grouped": {"numerator": missed_ok, "denominator": missed_total},
        "preferred_covers_matched": {"numerator": cover_ok, "denominator": cover_total},
    }
