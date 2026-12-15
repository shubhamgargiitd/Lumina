"""Audit a saved automatic run using its stored signals, without reloading any model."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from itertools import combinations
from pathlib import Path

from lumina_grouping.cluster import cluster
from lumina_grouping.rules import (
    AUTO,
    EXACT,
    NEAR,
    STACK,
    Evidence,
    Policy,
    decide,
    stack_floor,
)

from .score import evaluate


def audit(path: Path, truth: dict) -> dict:
    metrics, _ = evaluate(truth, path)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        if (
            db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("Invalid database or foreign key reference")
        policy = Policy(
            **json.loads(db.execute("SELECT value FROM run WHERE key='policy'").fetchone()[0])
        )
        names = {i: p for i, p in db.execute("SELECT id,path FROM photos")}
        edges = {}
        for row in db.execute("SELECT * FROM pair_evidence"):
            values = dict(row)
            for field in ("same_day", "sha256_match", "trip_conflict"):
                if values[field] is not None:
                    values[field] = bool(values[field])
            e = Evidence(**values)
            # Discard the stored verdict to ensure each prediction can be recovered
            # using the signals and thresholds alone.
            raw = {
                key: values[key]
                for key in values
                if key not in {"predicted_type", "decision", "match_type", "confidence", "reason"}
            }
            reproduced = decide(Evidence(**raw), policy)
            if e != reproduced:
                raise ValueError(f"Unexplained decision for {e.key}")
            edges[e.key] = e
        expected = cluster(set(names), edges, set(), [], policy)
        observed = db.execute("SELECT * FROM groups ORDER BY group_id").fetchall()
        if len(expected) != len(observed):
            raise ValueError("Replayed group count changed")
        counts = Counter()
        assigned = Counter()
        for group, saved in zip(expected, observed, strict=True):
            if (
                group.group_id,
                group.group_type,
                group.member_ids,
                group.status,
                group.confidence,
                group.origin,
            ) != (
                saved["group_id"],
                saved["group_type"],
                tuple(json.loads(saved["member_ids"])),
                saved["status"],
                saved["confidence"],
                saved["origin"],
            ):
                raise ValueError(f"Unexplained group {saved['group_id']}")
            if group.status != AUTO:
                continue
            counts[group.group_type] += 1
            for pair in combinations(group.member_ids, 2):
                edge = edges[pair]
                if edge.decision != AUTO or (group.group_type == EXACT and not edge.sha256_match):
                    raise ValueError(f"Unaccepted edge in group {group.group_id}")
                if group.group_type == NEAR and edge.predicted_type not in (EXACT, NEAR):
                    raise ValueError(f"Unverified edit {pair}")
                if group.group_type == STACK and not stack_floor(edge, policy):
                    raise ValueError(f"Stack failed its pairwise floor {pair}")
                assigned[edge.match_type] += 1
        return {
            "accuracy_pass": metrics["accuracy_pass"],
            "signature": metrics["signature"],
            "candidates": len(edges),
            "accepted_groups": dict(counts),
            "pair_evidence_including_nested_groups": dict(assigned),
        }
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    report = audit(args.database, json.loads((args.dataset / "truth.json").read_text(encoding="utf-8")))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["accuracy_pass"] else 1)
