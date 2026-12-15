"""The full-suite driver must resume safely and never count reused fixtures as new data."""

import json
from pathlib import Path

import pytest

from grouping_benchmark import suite


@pytest.fixture
def prepared(tmp_path):
    base = tmp_path / "data"
    for split in suite.SPLITS:
        pieces = ("test", "validation") if split == "combined" else (split,)
        data = {"split": split, "files": {}, "exact": [], "near_duplicate": [], "similar_stack": []}
        data["hard_negatives"] = []
        for key in pieces:
            names = [key + ch for ch in "abcde"]
            data["files"].update({n: n for n in names})
            data["files"][names[1]] = names[0]
            data["exact"].append(names[:2])
            data["near_duplicate"].append(names[:3])
            data["similar_stack"].append(names[-2:])
            data["hard_negatives"].append([names[1], names[-1]])
        folder = base / f"{split}-suite"
        folder.mkdir(parents=True)
        (folder / "truth.json").write_text(json.dumps(data))
    return base, tmp_path / "passes"


def test_driver_resumes_only_verified_results(prepared, monkeypatch):
    root, output = prepared
    calls = []
    replays = []

    def fake(dataset: Path, attempt: Path, weights: Path, device: str):
        calls.append(dataset.name)
        attempt.mkdir(parents=True)
        if len(calls) == 2:
            raise RuntimeError("terminated child")
        (attempt / "report.json").write_text(json.dumps({"device": device}))
        return {"pass": True}

    def replay(dataset: Path, result: Path):
        replays.append(dataset.name)
        if not (result / "report.json").is_file():
            raise ValueError("Missing report")
        return {"split": dataset.name}

    monkeypatch.setattr(suite, "run", fake)
    monkeypatch.setattr(suite, "verify", replay)
    with pytest.raises(FileNotFoundError):
        suite.evaluate_all(root, output)
    assert not output.exists()
    with pytest.raises(RuntimeError, match="terminated child"):
        suite.evaluate_all(root, output, weights=root)
    assert (output / "dev").is_dir() and not (output / "test").exists()
    assert len(list(output.glob(".test-*.partial"))) == 1
    checks = suite.evaluate_all(root, output, weights=root)
    assert set(checks) == set(suite.SPLITS)
    assert len(calls) == len(suite.SPLITS) + 1
    assert calls.count("dev-suite") == 1 and replays.count("dev-suite") == 2
    assert suite.evaluate_all(root, output) == checks
    with pytest.raises(ValueError, match="another device"):
        suite.evaluate_all(root, output, weights=root, device="cuda")
    assert len(calls) == len(suite.SPLITS) + 1


def test_driver_guards_input_directories_and_disjoint_splits(prepared):
    root, output = prepared
    with pytest.raises(ValueError, match="outside"):
        suite.evaluate_all(root, root / "test-suite" / "bad", weights=root)
    labels = root / "independent-suite" / "truth.json"
    truth = json.loads(labels.read_text())
    truth["files"]["independentc"] = "devc"
    labels.write_text(json.dumps(truth))
    with pytest.raises(ValueError, match="overlap"):
        suite.evaluate_all(root, output, weights=root)
    assert not output.exists()


def test_driver_rejects_incomplete_combined_ground_truth(prepared):
    root, output = prepared
    labels = root / "combined-suite" / "truth.json"
    truth = json.loads(labels.read_text())
    truth["hard_negatives"].pop()
    labels.write_text(json.dumps(truth))
    with pytest.raises(ValueError, match="exact union"):
        suite.evaluate_all(root, output, weights=root)
    assert not output.exists()
