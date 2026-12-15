from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from grouping_benchmark.__main__ import snapshot
from lumina_grouping import Policy, engine, group_library, record
from lumina_grouping.catalog import digest, scan
from lumina_grouping.features import Features
from lumina_grouping.geometry import Geometry
from lumina_grouping.photometry import PixelFit
from lumina_grouping.rules import AUTO, EXACT, NEAR, REVIEW, STACK
from lumina_grouping.storage import database


def write(path: Path, seed: int, stamp=None, fraction=None, offset=None):
    exif = Image.Exif()
    if stamp is not None:
        tags = {36867: stamp}
        if fraction:
            tags[37521] = fraction
        if offset:
            tags[36881] = offset
        exif[34665] = tags
    pixels = np.random.default_rng(seed).integers(0, 256, size=(180, 260, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, exif=exif, quality=92)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "library"
    root.mkdir()
    return root, tmp_path / "groups.sqlite"


@pytest.fixture
def fixed_vectors(monkeypatch):
    # Only isolate the model dependency in unit tests. Geometry, SQLite and
    # the separate two-process acceptance suite always use their real implementations.
    def fake(items, *args):
        return {p.sha256: Features(np.array([1.0, 0.0]), np.array([1.0, 0.0]), (12,)) for p in items}

    monkeypatch.setattr(engine.features, "extract", fake)


def test_exact_undecodable_groups_and_splits_are_durable(tree):
    root, db = tree
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        (root / name).write_bytes(b"broken jpeg")
    before = snapshot(root)
    groups = group_library(root, db, root / "no models")
    assert len(groups) == 1 and groups[0].group_type == EXACT and groups[0].confidence == 1
    with database(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM photos WHERE error IS NOT NULL").fetchone() == (3,)
        assert conn.execute(
            "SELECT COUNT(*) FROM group_evidence WHERE sha256_match=1 AND match_type='binary'"
        ).fetchone() == (3,)
    record(db, "split_pair", ["a.jpg", "c.jpg"])
    for _ in range(2):
        got = group_library(root, db, root)
        assert max(len(g.member_ids) for g in got) == 2
        with database(db) as conn:
            assert not conn.execute("""SELECT group_id FROM group_members JOIN photos ON id=photo_id
                                     WHERE path IN ('a.jpg','c.jpg') GROUP BY group_id HAVING COUNT(*)=2""").fetchall()
    assert before == snapshot(root)


def test_capture_time_and_trip_metadata(tree):
    root, _ = tree
    write(root / "day.jpg", 1, "2024:03:06 13:01:02", "125", "+05:30")
    write(root / "unknown.jpg", 2)
    write(root / "malformed.jpg", 3, "0000:00:00 00:00:00")
    photos = {p.path: p for p in scan(root, {"day.jpg": "trip-1"})}
    assert photos["day.jpg"].captured == datetime.fromisoformat("2024-03-06T13:01:02.125+05:30")
    assert photos["day.jpg"].trip == "trip-1"
    assert photos["unknown.jpg"].captured is None
    assert photos["malformed.jpg"].captured is None
    with pytest.raises(ValueError):
        scan(root, {"oops.jpg": "unknown"})


def test_override_materialization_preserves_raw_evidence_and_replacement_safety(tree, fixed_vectors):
    root, db = tree
    for name, seed in (("a", 5), ("b", 6)):
        write(root / (name + ".jpg"), seed)
        shutil.copyfile(root / (name + ".jpg"), root / (name + "2.jpg"))
    original = group_library(root, db, root)
    groups = [g.group_id for g in original if g.status == AUTO]
    assert len(groups) == 2
    record(db, "merge_groups", groups, STACK)
    first = group_library(root, db, root)
    assert first == group_library(root, db, root)
    assert len(first) == 1 and first[0].origin == "user" and len(first[0].member_ids) == 4
    with database(db) as con:
        assert con.execute("SELECT COUNT(*) FROM group_evidence").fetchone() == (6,)
        assert con.execute(
            "SELECT COUNT(*) FROM group_evidence WHERE decision='needs_review'"
        ).fetchone() == (4,)
    record(db, "split_pair", ["a.jpg", "b.jpg"])
    changed = group_library(root, db, root)
    assert len(changed[0].member_ids) == 3
    write(root / "a.jpg", 50)
    new_id = next(p.id for p in scan(root) if p.path == "a.jpg")
    after = group_library(root, db, root)
    assert all(new_id not in g.member_ids for g in after if g.origin == "user")


def test_strong_identical_embeddings_without_geometry_are_suggestions(tree, fixed_vectors):
    root, db = tree
    for i in range(2):
        Image.new("RGB", (200, 200), (i, 50, 100)).save(root / f"{i}.png")
    before = snapshot(root)
    [suggestion] = group_library(root, db, root)
    assert suggestion.status == REVIEW
    assert snapshot(root) == before
    with database(db) as conn:
        assert conn.execute(
            "SELECT inlier_match_count, time_delta_sec FROM group_evidence"
        ).fetchone() == (0, None)


def test_scan_of_dense_burst_is_not_limited_by_k(tree, fixed_vectors):
    root, db = tree
    for i in range(4):
        write(root / f"{i}.jpg", i, f"2024:07:01 12:30:0{i}")
    original = engine.features.extract

    def distinct_hashes(photos, *args):
        return {
            key: Features(f.dino, f.siglip, (i,)) for i, (key, f) in enumerate(original(photos).items())
        }

    from unittest.mock import patch

    with patch.object(engine.features, "extract", distinct_hashes):
        groups = group_library(root, db, root, policy=Policy(top_k=1, hash_radius=0))
    assert len(groups) == 1 and groups[0].group_type == STACK and len(groups[0].member_ids) == 4
    with database(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM group_evidence").fetchone() == (6,)


@pytest.mark.parametrize("third_passes", [False, True])
def test_missing_neighbour_edge_must_be_verified_independently(tree, monkeypatch, third_passes):
    root, db = tree
    for i in range(3):
        write(root / f"{i}.jpg", i)

    def images(photos, *args):
        vectors = {}
        for p in photos:
            i = int(p.path[0])
            angle = (i - 1) * 0.25
            vector = np.array([np.sin(angle), np.cos(angle)])
            vectors[p.sha256] = Features(vector, vector, (i,))
        return vectors

    visited = []

    def check(first, second):
        pair = tuple(sorted([first, second]))
        visited.append(pair)
        if pair == ("0.jpg", "2.jpg") and not third_passes:
            return Geometry()
        return Geometry(90, 80, 0.52, 0.2, 0.99, 0.001, 0.02, PixelFit(4, 1, 0.9, 0.1))

    monkeypatch.setattr(engine.features, "extract", images)
    monkeypatch.setattr(engine, "describe", lambda path: path.name)
    monkeypatch.setattr(engine, "verify", check)
    result = group_library(root, db, root, policy=Policy(top_k=1, hash_radius=0))
    assert len(visited) == 3 and visited[-1] == ("0.jpg", "2.jpg")
    [accepted] = [item for item in result if item.status == AUTO]
    assert accepted.group_type == NEAR
    assert len(accepted.member_ids) == (3 if third_passes else 2)


def test_failed_rerun_preserves_previous_snapshot(tree, fixed_vectors, monkeypatch):
    root, db = tree
    write(root / "a.jpg", 1)
    shutil.copyfile(root / "a.jpg", root / "b.jpg")
    [first] = group_library(root, db, root)
    write(root / "c.jpg", 2)
    publish = engine.publish

    def fail(*args):
        publish(*args)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(engine, "publish", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        group_library(root, db, root)
    with database(db) as conn:
        assert conn.execute("SELECT group_id FROM groups").fetchall() == [(first.group_id,)]
        assert conn.execute("SELECT COUNT(*) FROM photos").fetchone() == (2,)


def test_pixel_evidence_migration_preserves_prior_groups_and_overrides(tree):
    root, db = tree
    write(root / "a.jpg", 1)
    shutil.copyfile(root / "a.jpg", root / "b.jpg")
    [original] = group_library(root, db, root)
    record(db, "split_pair", ["a.jpg", "b.jpg"])
    with database(db) as conn:
        for key in ("pixel_mae", "colour_delta", "colour_residual", "jpeg_residual"):
            conn.execute(f"ALTER TABLE pair_evidence DROP COLUMN {key}")
        conn.execute("PRAGMA user_version=1")
    with database(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (2,)
        assert conn.execute("SELECT group_id,pixel_mae FROM group_evidence").fetchall() == [
            (original.group_id, None)
        ]
        assert conn.execute("SELECT action FROM user_overrides").fetchall() == [("split_pair",)]
    assert group_library(root, db, root) == []


def test_source_replaced_during_analysis_cannot_publish_stale_predictions(tree, fixed_vectors):
    root, db = tree
    write(root / "a.jpg", 1)
    shutil.copyfile(root / "a.jpg", root / "b.jpg")
    [original] = group_library(root, db, root)
    before = digest(root / "b.jpg")

    def external_change(message):
        if message.startswith("Verifying"):
            write(root / "b.jpg", 9)

    with pytest.raises(RuntimeError, match="Photo changed"):
        group_library(root, db, root, progress=external_change)
    assert digest(root / "b.jpg") != before
    with database(db) as conn:
        assert conn.execute("SELECT group_id FROM groups").fetchall() == [(original.group_id,)]
        assert conn.execute("SELECT sha256 FROM photos WHERE path='b.jpg'").fetchone() == (before,)


def test_override_saved_during_scan_survives_and_blocks_stale_publication(tree):
    root, db = tree
    write(root / "a.jpg", 7)
    shutil.copyfile(root / "a.jpg", root / "b.jpg")
    [original] = group_library(root, db, root)

    def split_during_analysis(message):
        if message.startswith("Verifying"):
            record(db, "split_pair", ["a.jpg", "b.jpg"])

    with pytest.raises(RuntimeError, match="Overrides changed"):
        group_library(root, db, root, progress=split_during_analysis)
    with database(db) as conn:
        assert conn.execute("SELECT group_id FROM groups").fetchall() == [(original.group_id,)]
        assert conn.execute("SELECT action FROM user_overrides").fetchall() == [("split_pair",)]
    assert group_library(root, db, root) == []


def test_unrelated_scan_cannot_replace_a_previous_library(tree):
    root, db = tree
    write(root / "x.jpg", 5)
    group_library(root, db, root)
    other = root.parent / "different"
    other.mkdir()
    write(other / "other.jpg", 6)
    with pytest.raises(ValueError, match="another library"):
        group_library(other, db, root)
    with database(db) as conn:
        assert conn.execute("SELECT path FROM photos").fetchall() == [("x.jpg",)]


def test_unsafe_targets_are_untouched(tree):
    root, db = tree
    write(root / "x.jpg", 2)
    before = digest(root / "x.jpg")
    with pytest.raises(ValueError):
        group_library(root, root / "x.jpg", root)
    with pytest.raises(ValueError, match="outside"):
        group_library(root, root / "x.db", root)
    db.hardlink_to(root / "x.jpg")
    with pytest.raises(ValueError, match="Unsafe"):
        group_library(root, db, root)
    assert before == digest(root / "x.jpg")
    other = db.with_name("other.sqlite")
    with sqlite3.connect(other) as unrelated:
        unrelated.execute("CREATE TABLE other(b BLOB)")
    unrelated.close()
    previous = digest(other)
    with pytest.raises(ValueError, match="non-grouping"):
        group_library(root, other, root)
    assert previous == digest(other)


def test_no_silent_fallback_when_model_is_missing(tree):
    root, db = tree
    write(root / "a.jpg", 1)
    write(root / "b.jpg", 2)
    with pytest.raises(FileNotFoundError):
        group_library(root, db, root / "no models")
    with database(db) as conn:
        assert not conn.execute("SELECT * FROM groups").fetchall()
