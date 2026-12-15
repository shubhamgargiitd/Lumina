"""Strict, all-pairs acceptance metrics. A rejected or suggested match earns no credit."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from lumina_grouping.cluster import Pair, pairs
from lumina_grouping.rules import AUTO, EXACT, NEAR, STACK

LIMITS = {EXACT: (1.0, 1.0), NEAR: (0.995, 0.95), STACK: (0.97, 0.90)}


def expand(groups: dict[str, list[list[str]]], files: set[str]) -> dict[str, set[Pair]]:
    """Assign each physical pair to its most specific relationship, including copies."""
    result = {}
    stronger = set()
    for category in LIMITS:
        edges = set()
        seen = set()
        for group in groups[category]:
            if not isinstance(group, list) or len(group) < 2 or len(group) != len(set(group)):
                raise ValueError(f"Malformed {category} group")
            if not set(group) <= files or seen.intersection(group):
                raise ValueError(f"Unknown or repeated member in {category}")
            seen.update(group)
            edges.update(pairs(group))
        result[category] = edges - stronger
        stronger.update(edges)
    return result


def validate(truth: dict) -> tuple[dict[str, set[Pair]], set[Pair]]:
    files = truth["files"]
    expected = expand(truth, set(files))
    if not all(expected.values()):
        raise ValueError("The acceptance suite requires positive labels for every tier")
    copies = defaultdict(list)
    for path, signature in files.items():
        copies[signature].append(path)
    if expected[EXACT] != {edge for group in copies.values() for edge in pairs(group)}:
        raise ValueError("Binary labels disagree with the fixture checksums")
    hard = set()
    for pair in truth["hard_negatives"]:
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= files.keys():
            raise ValueError(f"Invalid negative pair {pair}")
        hard.add(tuple(sorted(pair)))
    if not hard or hard.intersection(set.union(*expected.values())):
        raise ValueError("Missing or contradictory hard negatives")
    return expected, hard


def predictions(path: Path, truth: dict) -> tuple[dict, int, str, set[Pair]]:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        photos = {i: name for i, name in db.execute("SELECT id,path FROM photos")}
        if dict(db.execute("SELECT path,sha256 FROM photos")) != truth["files"]:
            raise ValueError("Database and benchmark inventory disagree")
        if db.execute("SELECT COUNT(*) FROM user_overrides").fetchone()[0]:
            raise ValueError("Overrides are forbidden when scoring automatic predictions")
        found = {category: [] for category in LIMITS}
        review = 0
        groups = db.execute("SELECT * FROM groups ORDER BY group_id").fetchall()
        # A weak cross-edge can be blocked by a larger clique yet still cause
        # a false merge if the library only contains the two endpoints.
        automatic_pairs = {
            tuple(sorted((photos[a], photos[b])))
            for a, b in db.execute(
                "SELECT left_id,right_id FROM pair_evidence WHERE decision=?", (AUTO,)
            )
        }
        signals = {
            (a, b): (binary, match, score)
            for a, b, binary, match, score in db.execute(
                "SELECT left_id,right_id,sha256_match,match_type,confidence FROM pair_evidence"
            )
        }
        for gid, category, members, status, confidence, origin in groups:
            keys = json.loads(members)
            if origin != "algorithm":
                raise ValueError("Expected algorithmic predictions only")
            for key in pairs(keys):
                if key not in signals:
                    raise ValueError(f"Missing pair evidence for {gid}")
                if category == EXACT and signals[key] != (1, "binary", 1.0):
                    raise ValueError(f"Invalid binary evidence for {gid}")
            if status == AUTO:
                found[category].append([photos[i] for i in keys])
            else:
                review += 1
        signature = sha256()
        for query in (
            "SELECT * FROM photos ORDER BY id",
            "SELECT * FROM groups ORDER BY group_id",
            "SELECT * FROM pair_evidence ORDER BY left_id,right_id",
        ):
            for row in db.execute(query):
                signature.update(json.dumps(row, allow_nan=False).encode() + b"\n")
        return expand(found, set(photos.values())), review, signature.hexdigest(), automatic_pairs
    finally:
        db.close()


def evaluate(truth: dict, path: Path) -> tuple[dict, dict]:
    expected, hard = validate(truth)
    predicted, review, signature, automatic_pairs = predictions(path, truth)
    result = {"files": len(truth["files"]), "review_groups": review, "signature": signature}
    errors = {}
    passed = True
    for category, (p_min, r_min) in LIMITS.items():
        found, labels = predicted[category], expected[category]
        tp = len(found & labels)
        precision = tp / len(found) if found else 0.0
        recall = tp / len(labels)
        ok = precision >= p_min and recall >= r_min
        result[category] = {
            "true_positive": tp,
            "false_positive": len(found - labels),
            "false_negative": len(labels - found),
            "precision": precision,
            "recall": recall,
            "pass": ok,
        }
        errors[category] = {
            "false_positive": sorted(found - labels),
            "false_negative": sorted(labels - found),
        }
        passed &= ok
    wrong = hard & set.union(*predicted.values())
    result["hard_negatives"] = {
        "pairs": len(hard),
        "false_merges": len(wrong),
        "rate": len(wrong) / len(hard),
        "pass": not wrong,
    }
    errors["hard_negatives"] = sorted(wrong)
    unrelated = automatic_pairs - set.union(*expected.values())
    result["before_clustering"] = {
        "automatic_pairs": len(automatic_pairs),
        "false_merges": len(unrelated),
        "pass": not unrelated,
    }
    errors["before_clustering"] = sorted(unrelated)
    result["accuracy_pass"] = passed and not wrong and not unrelated
    return result, errors
