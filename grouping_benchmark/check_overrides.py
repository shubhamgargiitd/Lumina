"""Exercise the offline CLI on eight disposable copies of development fixtures."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .__main__ import snapshot
from .audit import audit
from .score import validate


def _cli(*args: str | Path) -> None:
    subprocess.run([sys.executable, "-m", "grouping_benchmark.offline", *args], check=True)


def _members(db: Path) -> dict[str, tuple[str, str, frozenset[str]]]:
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        paths = dict(conn.execute("SELECT id, path FROM photos"))
        return {
            gid: (kind, origin, frozenset(paths[i] for i in json.loads(ids)))
            for gid, kind, origin, ids in conn.execute(
                "SELECT group_id,group_type,origin,member_ids FROM groups WHERE status='auto_grouped'"
            )
        }


def check(dataset: Path, weights: Path, device: str) -> None:
    truth = json.loads((dataset / "truth.json").read_text(encoding="utf-8"))
    validate(truth)
    copies = truth["exact"][0]
    edits = truth["near_duplicate"][0][:3]
    stack = truth["similar_stack"][0]
    unrelated = truth["hard_negatives"][0]
    names = set(copies + edits + stack + unrelated)
    if truth["split"] != "dev" or len(names) != 8 or any(Path(n).name != n for n in names):
        raise ValueError("Use the bundled development split")
    subset = {
        "exact": [copies],
        "near_duplicate": [edits],
        "similar_stack": [stack],
        "hard_negatives": [unrelated],
        "files": {name: truth["files"][name] for name in names},
    }

    with TemporaryDirectory(prefix="lumina-corrections-") as tmp:
        root = Path(tmp) / "photos"
        root.mkdir()
        for name in names:
            shutil.copyfile(dataset / "photos" / name, root / name)
        db = Path(tmp) / "groups.sqlite"

        def run() -> dict:
            if snapshot(root) != subset["files"]:
                raise ValueError("Fixture inventory changed")
            _cli("run", root, db, "--weights", weights, "--device", device)
            if snapshot(root) != subset["files"]:
                raise ValueError("Input checksums changed during inference")
            return _members(db)

        before = run()
        if not audit(db, subset)["accuracy_pass"]:
            raise ValueError("The original eight-file predictions failed")
        stack_id = next(gid for gid, (_, _, members) in before.items() if members == set(stack))
        _cli("split_pair", db, *copies)
        _cli("merge_groups", db, "--type", "similar_stack", stack_id, unrelated[0])
        corrected = run()
        if any(set(copies) <= members for _, _, members in corrected.values()):
            raise ValueError("Split was not respected")
        expected = ("similar_stack", "user", frozenset(stack + [unrelated[0]]))
        if expected not in corrected.values():
            raise ValueError("Explicit merge did not override the algorithm")
        if run() != corrected:
            raise ValueError("Corrections changed after a restart")
    print(f"PASS: {device}, all three tiers, split and merge, two rescans, eight unchanged files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    check(args.dataset, args.weights, args.device)
