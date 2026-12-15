"""Recheck both saved benchmark databases and explain the review workload offline."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from lumina_grouping.catalog import digest
from lumina_grouping.rules import Policy
from lumina_grouping.weights import DINO, SIGLIP

from .__main__ import engine_signature, snapshot
from .audit import audit
from .score import evaluate, validate


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inspect(path: Path, truth: dict, device: str) -> dict:
    expected, hard = validate(truth)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        meta = dict(db.execute("SELECT key,value FROM run"))
        if (
            meta["device"] != device
            or meta["dino"] != DINO.sha256
            or meta["siglip"] != SIGLIP.sha256
            or json.loads(meta["policy"]) != asdict(Policy())
        ):
            raise ValueError("Saved device, model or thresholds disagree with the benchmark")
        names = dict(db.execute("SELECT id,path FROM photos"))
        evidence = {
            tuple(sorted((names[a], names[b])))
            for a, b in db.execute("SELECT left_id,right_id FROM pair_evidence")
        }
        reviewed = {
            tuple(sorted((names[a], names[b])))
            for a, b in db.execute(
                "SELECT left_id,right_id FROM group_evidence WHERE status='needs_review'"
            )
        }
    return {
        "review_pairs": len(reviewed),
        "positive_pairs_in_review": {kind: len(reviewed & pairs) for kind, pairs in expected.items()},
        "negative_pairs_in_review": len(reviewed - set.union(*expected.values())),
        "hard_negatives_with_evidence": len(hard & evidence),
        "hard_negatives_in_review": len(hard & reviewed),
    }


def verify(dataset: Path, results: Path) -> dict:
    """Validate a claimed pass from the current source, labels and both SQLite snapshots."""
    report = _read(results / "report.json")
    labels = dataset / "truth.json"
    truth = _read(labels)
    if (
        report["engine_sha256"] != engine_signature()
        or report["truth_sha256"] != digest(labels)
        or report["split"] != truth.get("split", "external")
        or report["files_checked_per_run"] != len(truth["files"])
        or snapshot(dataset / "photos") != truth["files"]
    ):
        raise ValueError("Engine, labels or original files changed")
    if len(report["runs"]) != 2 or not all(
        report[key] for key in ("pass", "deterministic", "originals_unchanged", "python_socket_guard")
    ):
        raise ValueError("Expected a passing two-run benchmark")
    for index, saved in enumerate(report["runs"], 1):
        path = results / f"run-{index}.sqlite"
        metrics, errors = evaluate(truth, path)
        replay = audit(path, truth)
        metrics["accepted_groups"] = replay["accepted_groups"]
        metrics["evidence_pairs"] = replay["candidates"]
        if not metrics["accuracy_pass"] or metrics != {k: v for k, v in saved.items() if k != "seconds"}:
            raise ValueError(f"Run {index} disagrees with report")
        if json.loads(json.dumps(errors)) != _read(results / f"errors-{index}.json"):
            raise ValueError(f"Run {index} disagrees with error list")
        if metrics["signature"] != report["runs"][0]["signature"]:
            raise ValueError("Output signatures disagree")
        stats = _inspect(path, truth, report["device"])
    return {"split": report["split"], "signature": metrics["signature"], **stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.dataset, args.results), indent=2))
