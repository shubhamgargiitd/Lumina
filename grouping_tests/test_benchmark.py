import json
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from grouping_benchmark import prepare
from grouping_benchmark.__main__ import run, snapshot
from grouping_benchmark.audit import audit
from grouping_benchmark.score import evaluate, validate
from grouping_benchmark.verify import verify
from lumina_grouping.catalog import Photo
from lumina_grouping.cluster import Group, cluster, pairs
from lumina_grouping.features import Features
from lumina_grouping.geometry import Geometry
from lumina_grouping.photometry import PixelFit
from lumina_grouping.rules import (
    AUTO,
    EXACT,
    NEAR,
    REVIEW,
    STACK,
    Policy,
    decide,
    measure,
)
from lumina_grouping.storage import database, publish
from lumina_grouping.weights import DINO, SIGLIP


def fixtures():
    return {
        "files": {key: key.replace("b", "a") for key in "abcdef"},
        EXACT: [["a", "b"]],
        NEAR: [["a", "b", "c"]],
        STACK: [["d", "e", "f"]],
        "hard_negatives": [["c", "f"]],
    }


@pytest.fixture
def dataset(tmp_path):
    folder = tmp_path / "fixtures"
    root = folder / "photos"
    root.mkdir(parents=True)
    truth = fixtures()
    for name, value in truth["files"].items():
        (root / name).write_text(value)
    truth["files"] = snapshot(root)
    (folder / "truth.json").write_text(json.dumps(truth))
    return folder


def test_preparation_never_fetches_implicitly_or_overwrites_sources(tmp_path, monkeypatch):
    def offline():
        pytest.fail("unexpected network session")

    monkeypatch.setattr(prepare, "_session", offline)
    fixture = tmp_path / "source.jpg"
    files = {fixture.name: sha256(b"sample").hexdigest()}
    with pytest.raises(FileNotFoundError, match="--download"):
        prepare.provision(tmp_path, files, online=False)
    fixture.write_bytes(b"sample")
    prepare.provision(tmp_path, files, online=False)
    prepare.provision(tmp_path, files, online=True)
    fixture.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="checksum"):
        prepare.provision(tmp_path, files, online=True)
    assert fixture.read_bytes() == b"unrelated"
    with pytest.raises(FileExistsError):
        prepare.build(tmp_path, tmp_path, "dev")


def test_inference_guard_blocks_address_resolution_and_socket_connections():
    # The audit hook is permanent for a Python process, so isolate it as the CLI does.
    script = """
import socket, sys
from grouping_benchmark.offline import reject_network
sys.addaudithook(reject_network)
with socket.socket() as sock:
    for action in (lambda: socket.getaddrinfo('localhost', 80), lambda: sock.connect(('127.0.0.1', 1))):
        try:
            action()
        except RuntimeError as exc:
            assert 'Unexpected network attempt' in str(exc)
        else:
            raise AssertionError('Networking guard was bypassed')
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_preparation_resolves_correct_camera_objects():
    assert prepare.source_url("kodim01.png") == "https://r0k.us/graphics/kodak/kodak/kodim01.png"
    assert prepare.source_url("0006_20160722_115157_431-2.dng").endswith(
        "bursts/0006_20160722_115157_431/payload_N002.dng"
    )
    assert prepare.source_url("0006_20160722_115157_431.jpg").endswith(
        "gallery_20171023/0006_20160722_115157_431.jpg"
    )
    assert prepare.source_url("59b93afb-23d2-11e8-a6a3-ec086b02610b.jpg").endswith(
        "cct_images/59b93afb-23d2-11e8-a6a3-ec086b02610b.jpg"
    )


def test_combined_library_reuses_both_evaluation_sets_without_development_files(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    plans = {}
    for i, split in enumerate(("test", "validation"), start=1):
        stem = f"{i:04}_20250101_010101_001"
        source = cache / (stem + ".jpg")
        Image.new("RGB", (64, 64), (40 * i, 50, 100)).save(source)
        mobile = f"{i:04}_20250101_020202_002"
        files = [source]
        for idx in range(2 * i):
            frame = cache / f"{mobile}-{idx}.dng"
            frame.write_bytes(bytes([i, idx]))
            files.append(frame)
        plans[split] = {
            "sources": [stem],
            "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
            "rail": [],
            "mobile": [mobile],
            "sites": {},
        }

    def develop(path, taken):
        i, idx = path.read_bytes()
        return Image.new("RGB", (64, 64), (20 * idx, 35 * i, 90)), taken

    monkeypatch.setattr(prepare, "develop", develop)
    plan = tmp_path / "plans.json"
    plan.write_text(json.dumps({**plans, "dev": {}}))
    monkeypatch.setattr(prepare, "PLAN", plan)
    truth = {}
    for split in ("test", "validation", "combined"):
        prepare.build(cache, tmp_path / split, split)
        truth[split] = json.loads((tmp_path / split / "truth.json").read_text())
    for key in ("near_duplicate", "exact", "similar_stack"):
        assert truth["combined"][key] == truth["test"][key] + truth["validation"][key]
    assert truth["combined"]["files"] == truth["test"]["files"] | truth["validation"]["files"]
    assert list(map(len, truth["combined"]["similar_stack"])) == [2, 4]


def test_audit_rejects_fabricated_group_or_score(tmp_path):
    truth = fixtures()
    photos = {name: Photo(name, name, sha) for name, sha in truth["files"].items()}
    edges = {
        key: decide(measure(photos[key[0]], photos[key[1]], None, None, Geometry()), Policy())
        for key in pairs(photos)
    }
    groups = cluster(set(photos), edges, set(), [], Policy())
    path = tmp_path / "out.sqlite"
    with database(path, tmp_path / "photos") as db:
        publish(db, list(photos.values()), groups, edges.values(), {"policy": "{}"})
    assert audit(path, truth)["accepted_groups"] == {"exact": 1}
    with database(path) as db:
        db.execute("UPDATE pair_evidence SET confidence=0.97 WHERE sha256_match=0")
    with pytest.raises(ValueError, match="Unexplained decision"):
        audit(path, truth)
    with database(path) as db:
        db.execute("UPDATE pair_evidence SET confidence=0 WHERE sha256_match=0")
        db.execute(
            "INSERT INTO groups VALUES(?,?,?,?,?,?)",
            ("unverified", NEAR, json.dumps(["c", "d"]), AUTO, 0.96, "algorithm"),
        )
    with pytest.raises(ValueError, match="Replayed group count"):
        audit(path, truth)


def test_all_pairs_credit_no_review_credit_and_false_merge_detection(tmp_path):
    path = tmp_path / "out.sqlite"
    truth = fixtures()
    photos = {i: Photo(i, i, h) for i, h in truth["files"].items()}
    signals = [
        decide(measure(photos[a], photos[b], None, None, Geometry()), Policy()) for a, b in pairs(photos)
    ]
    groups = [
        Group(EXACT, ("a", "b"), AUTO, 1.0),
        Group(NEAR, ("a", "b", "c"), AUTO, 0.97),
        Group(STACK, ("d", "e", "f"), AUTO, 0.9),
        Group(STACK, ("c", "f"), REVIEW, 0.6),
    ]
    with database(path, tmp_path / "photos") as db:
        publish(db, list(photos.values()), groups, signals, {})
    report, _ = evaluate(truth, path)
    assert report["accuracy_pass"] and report["review_groups"] == 1
    assert report[NEAR]["true_positive"] == 2 and report[STACK]["true_positive"] == 3
    # A correct final partition must not mask a pair that would merge on its own.
    with database(path) as db:
        db.execute("UPDATE pair_evidence SET decision=? WHERE left_id='c' AND right_id='f'", (AUTO,))
    report, errors = evaluate(truth, path)
    assert not report["accuracy_pass"] and report["hard_negatives"]["pass"]
    assert report["before_clustering"]["false_merges"] == 1
    assert errors["before_clustering"] == [("c", "f")]
    with database(path) as db:
        db.execute("UPDATE pair_evidence SET decision=? WHERE left_id='c' AND right_id='f'", (REVIEW,))
        db.execute("DELETE FROM groups WHERE group_type=?", (STACK,))
        db.execute(
            "INSERT INTO groups VALUES(?,?,?,?,?,?)",
            ("bad", STACK, json.dumps(["c", "d", "e", "f"]), AUTO, 0.6, "algorithm"),
        )
    report, errors = evaluate(truth, path)
    assert not report["accuracy_pass"]
    assert report[STACK]["false_positive"] == 3 and report["hard_negatives"]["rate"] == 1
    assert errors["hard_negatives"] == [("c", "f")]
    with database(path) as db:
        db.execute("UPDATE groups SET status=? WHERE group_type=?", (REVIEW, STACK))
    report, errors = evaluate(truth, path)
    assert not report["accuracy_pass"] and report[STACK]["recall"] == 0
    assert report["hard_negatives"]["false_merges"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {STACK: []},
        {"hard_negatives": []},
        {"hard_negatives": [["a", "b"]]},
        {EXACT: [["b", "c"]]},
        {STACK: [["d", "missing"]]},
    ],
)
def test_malformed_or_vacuous_acceptance_sets_fail(bad):
    with pytest.raises(ValueError):
        validate({**fixtures(), **bad})


def test_mutation_fails_even_if_the_child_did_not_produce_a_database(tmp_path, dataset, monkeypatch):
    root = dataset / "photos"

    def simulate_mutation(*args, **kwargs):
        (root / "a").write_bytes(b"changed fixture")

    monkeypatch.setattr("subprocess.run", simulate_mutation)
    report = run(dataset, tmp_path / "results", tmp_path, "cpu")
    assert not report["pass"] and not report["originals_unchanged"]
    assert not report["deterministic"] and report["runs"] == []


def test_label_changes_during_inference_invalidate_the_benchmark(tmp_path, dataset, monkeypatch):
    labels = dataset / "truth.json"
    truth = json.loads(labels.read_text())

    def change_labels(*args, **kwargs):
        labels.write_text(json.dumps({**truth, "hard_negatives": [["b", "e"]]}))

    monkeypatch.setattr("subprocess.run", change_labels)
    with pytest.raises(RuntimeError, match="labels changed"):
        run(dataset, tmp_path / "results", tmp_path, "cpu")


def test_saved_results_require_two_reproducible_databases_reports_and_inputs(
    tmp_path, dataset, monkeypatch
):
    results = tmp_path / "results"
    root = dataset / "photos"
    truth = json.loads((dataset / "truth.json").read_text())
    photos = {name: Photo(name, name, sha) for name, sha in truth["files"].items()}
    for name in "def":
        photos[name] = replace(photos[name], captured=datetime(2026, 1, 1))
    visual = Features(np.ones(1), np.ones(1), (0,))
    geometry = Geometry(100, 95, 0.5, 0.1, 0.99, 0.001, 0.02, PixelFit(4, 1, 0.9, 0.1))
    edges = {}
    for a, b in [*pairs("abc"), *pairs("def"), ("c", "f")]:
        fit = geometry if a in "ab" else Geometry()
        edge = measure(photos[a], photos[b], visual, visual, fit)
        edges[edge.key] = decide(edge, Policy())
    groups = cluster(set(photos), edges, set(), [], Policy())

    def write_predictions(command, **kwargs):
        metadata = {
            "dino": DINO.sha256,
            "siglip": SIGLIP.sha256,
            "device": "cpu",
            "policy": json.dumps(asdict(Policy())),
        }
        with database(Path(command[command.index("run") + 2]), root) as db:
            publish(db, list(photos.values()), groups, edges.values(), metadata)

    monkeypatch.setattr("subprocess.run", write_predictions)
    assert run(dataset, results, tmp_path, "cpu")["pass"]
    stats = verify(dataset, results)
    assert stats["negative_pairs_in_review"] == stats["hard_negatives_in_review"] == 1
    assert not any(stats["positive_pairs_in_review"].values())
    errors = results / "errors-1.json"
    original = errors.read_bytes()
    errors.write_text("{}")
    with pytest.raises(ValueError, match="error list"):
        verify(dataset, results)
    errors.write_bytes(original)
    with database(results / "run-2.sqlite") as db:
        db.execute("UPDATE run SET value='other' WHERE key='dino'")
    with pytest.raises(ValueError, match="model"):
        verify(dataset, results)
    (root / "c").write_bytes(b"changed")
    with pytest.raises(ValueError, match="original files"):
        verify(dataset, results)


def test_sources_are_disjoint_and_pinned():
    data = json.loads((Path(__file__).parents[1] / "grouping_benchmark/sources.json").read_text())

    def locations(plan):
        return set(plan["sites"]) | {scene["site"] for scene in plan.get("scene_edits", {}).values()}

    for plan in data.values():
        assert all(len(item) == 64 for item in plan["sha256"].values())
        assert set(plan["mobile"]).isdisjoint(plan["sources"])
        assert len(locations(plan)) == len(plan["sites"]) + len(plan.get("scene_edits", {}))
        assert all(f"{stem}.jpg" in plan["sha256"] for stem in plan.get("scene_edits", {}))
    for a, b in combinations(data.values(), 2):
        assert set(a["rail"]).isdisjoint(b["rail"])
        assert locations(a).isdisjoint(locations(b))
        assert set(a["sha256"].values()).isdisjoint(b["sha256"].values())
        prefixes = [{i[:4] for i in plan["mobile"] + plan["sources"]} for plan in (a, b)]
        assert prefixes[0].isdisjoint(prefixes[1])
