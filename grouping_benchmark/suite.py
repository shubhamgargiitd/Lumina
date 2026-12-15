"""Run all prepared suites, or recheck completed results without model inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from .__main__ import run
from .score import validate
from .verify import verify

SPLITS = ("dev", "test", "validation", "combined", "holdout", "independent")


def _check_sets(datasets: dict[str, Path]) -> None:
    """Guard against leaked input files and mislabeled combinations of the same data."""
    seen = set()
    inventory = {}
    for name, path in datasets.items():
        truth = json.loads((path / "truth.json").read_bytes())
        if truth["split"] != name:
            raise ValueError(f"Wrong benchmark split in {path}")
        positives, negatives = validate(truth)
        inventory[name] = {"files": truth["files"], "hard_negatives": negatives, **positives}
        if name != "combined":
            hashes = set(truth["files"].values())
            if seen & hashes:
                raise ValueError(f"Source images overlap another split in {path}")
            seen.update(hashes)
    a, b, combined = (inventory[name] for name in ("test", "validation", "combined"))
    if a["files"].keys() & b["files"].keys() or any(combined[k] != a[k] | b[k] for k in a):
        raise ValueError("Combined data must be the exact union of test and validation")


def evaluate_all(base: Path, results: Path, *, weights: Path | None = None, device: str = "cpu") -> dict:
    """Without weights, require preexisting results. Recheck any previous pass before reuse."""
    datasets = {name: base / f"{name}-suite" for name in SPLITS}
    for path in datasets.values():
        if results.resolve().is_relative_to(path.resolve()):
            raise ValueError("Results must live outside all dataset directories")
    _check_sets(datasets)
    checks = {}
    for name, dataset in datasets.items():
        target = results / name
        if target.exists():
            print(f"Verifying saved results for {name}", flush=True)
            checks[name] = verify(dataset, target)
            if (
                weights is not None
                and json.loads((target / "report.json").read_bytes())["device"] != device
            ):
                raise ValueError(
                    f"Saved {name} results use another device. Choose a new output directory."
                )
            continue
        if weights is None:
            raise FileNotFoundError(f"Missing {target}. Supply --weights to run missing suites.")
        # Publish a directory only when both subprocesses pass and the stored
        # evidence replays. An interruption leaves the attempt available for inspection.
        attempt = results / f".{name}-{uuid4().hex}.partial"
        print(f"Evaluating {name} in {attempt}", flush=True)
        report = run(dataset, attempt, weights, device)
        if not report["pass"]:
            raise RuntimeError(f"Acceptance failed. See {attempt / 'report.json'}")
        checks[name] = verify(dataset, attempt)
        if target.exists():
            raise FileExistsError(target)
        attempt.rename(target)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Directory containing the prepared *-suite directories")
    parser.add_argument("results", type=Path, help="Directory with a subdirectory per completed split")
    parser.add_argument("--weights", type=Path, help="Run missing suites with these local weights")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    checks = evaluate_all(args.base, args.results, weights=args.weights, device=args.device)
    print(json.dumps(checks, indent=2))
    print(f"PASS {len(checks)} suites")
