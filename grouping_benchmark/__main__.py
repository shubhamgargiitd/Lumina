"""Run two independent inferences, checking labels, output identity and source bytes."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import cv2

import lumina_grouping
from lumina_grouping.catalog import digest

from .audit import audit
from .score import evaluate, validate


def snapshot(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def engine_signature() -> str:
    signature = sha256()
    for path in sorted(Path(lumina_grouping.__file__).parent.glob("*.py")):
        signature.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode())
    return signature.hexdigest()


def save(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def run(dataset: Path, results: Path, weights: Path, device: str) -> dict:
    root = dataset / "photos"
    if results.resolve().is_relative_to(dataset.resolve()) or results.resolve().is_relative_to(
        root.resolve()
    ):
        raise ValueError("Results must live outside the dataset")
    label_path = dataset / "truth.json"
    label_bytes = label_path.read_bytes()
    truth = json.loads(label_bytes)
    validate(truth)
    before = snapshot(root)
    if before != truth["files"]:
        raise ValueError("Fixture inventory changed before the benchmark")
    results.mkdir(parents=True)
    revision = engine_signature()
    runs = []
    unchanged = True
    for number in (1, 2):
        db = results / f"run-{number}.sqlite"
        started = time.monotonic()
        # Fresh process, database, model load, inference and geometric verification.
        # A different hash seed makes accidental reliance on set iteration visible.
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONHASHSEED=str(number))
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "grouping_benchmark.offline",
                    "run",
                    str(root),
                    str(db),
                    "--weights",
                    str(weights),
                    "--device",
                    device,
                ],
                env=env,
                check=True,
            )
        finally:
            after = snapshot(root)
            changes = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
            if changes:
                save(results / f"changed-files-{number}.json", changes)
                unchanged = False
        if not unchanged:
            break
        if label_bytes != label_path.read_bytes():
            raise RuntimeError("Benchmark labels changed during evaluation")
        if revision != engine_signature():
            raise RuntimeError("Grouping source changed during evaluation")
        summary, errors = evaluate(truth, db)
        verified = audit(db, truth)
        summary["accepted_groups"] = verified["accepted_groups"]
        summary["evidence_pairs"] = verified["candidates"]
        summary["seconds"] = round(time.monotonic() - started, 3)
        save(results / f"errors-{number}.json", errors)
        runs.append(summary)
        print(json.dumps(summary, indent=2), flush=True)
    deterministic = len(runs) == 2 and runs[0]["signature"] == runs[1]["signature"]
    report = {
        "split": truth.get("split", "external"),
        "device": device,
        "opencv": cv2.__version__,
        "files_checked_per_run": len(before),
        "python_socket_guard": True,
        "engine_sha256": revision,
        "runs": runs,
        "python": platform.python_version(),
        "versions": {
            p: version(p) for p in ("numpy", "Pillow", "timm", "torch", "torchvision", "safetensors")
        },
        "truth_sha256": sha256(label_bytes).hexdigest(),
        "deterministic": deterministic,
        "originals_unchanged": unchanged,
        "pass": deterministic and unchanged and all(r["accuracy_pass"] for r in runs),
    }
    save(results / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory containing truth.json and photos/")
    parser.add_argument("results", type=Path, help="New directory for databases and reports")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    report = run(args.dataset, args.results, args.weights, args.device)
    print("PASS" if report["pass"] else "FAIL", args.results / "report.json")
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
