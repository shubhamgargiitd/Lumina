from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from itertools import combinations

import numpy as np
import pytest

from lumina_grouping.catalog import Photo
from lumina_grouping.cluster import Override, cluster, constraints
from lumina_grouping.features import Features, candidates
from lumina_grouping.geometry import Geometry
from lumina_grouping.photometry import PixelFit
from lumina_grouping.rules import (
    AUTO,
    EXACT,
    NEAR,
    NO,
    REVIEW,
    STACK,
    Policy,
    decide,
    measure,
)

START = datetime(2024, 5, 1, 8)
ATTR = Features(np.array([0.6, 0.8]), np.array([0.0, 1.0]), (1, 2, 4, 8))
VALID = Geometry(100, 98, 0.5, 0.1, 0.99, 0.001, 0.02, PixelFit(4, 1, 0.9, 0.1))
POLICY = Policy()


def photo(name, seconds=0, trip=None):
    return Photo(name, name, name, START + timedelta(seconds=seconds), trip)


def predict(a, b, geo=None):
    return decide(measure(a, b, ATTR, ATTR, geo or Geometry()), POLICY)


def test_identical_embeddings_do_not_prove_an_edit():
    a = replace(photo("a"), captured=None)
    b = photo("b")
    assert predict(a, b).decision == REVIEW
    for field, value in [
        ("inliers", 7),
        ("coverage", 0.01),
        ("median_error", 3),
        ("detail_cosine", 0.6),
        ("changed_fraction", 0.3),
        ("grid_drift", 2.0),
    ]:
        assert predict(a, b, replace(VALID, **{field: value})).decision != AUTO
    assert predict(a, b, VALID).predicted_type == NEAR


def test_trip_and_day_conflicts_override_even_perfect_visual_matches():
    a = photo("a", trip="first")
    assert predict(a, photo("b", trip="second"), VALID).decision == NO
    assert predict(photo("a", -8 * 3600 - 1), photo("b", -8 * 3600), VALID).decision == NO
    assert predict(a, photo("b", 86400), VALID).decision == NO
    other = replace(a, id="copy", trip="second")
    assert predict(a, other).predicted_type == EXACT


def test_capture_windows_and_missing_offsets():
    a = photo("a")
    assert predict(a, photo("b", 30), VALID).predicted_type == STACK
    assert predict(a, photo("b", POLICY.stack_seconds + 1)).decision == REVIEW
    assert predict(a, photo("b", 7200)).decision == NO
    b = replace(photo("b"), captured=START.replace(tzinfo=UTC))
    assert predict(a, b).decision == REVIEW
    c = replace(a, captured=(START + timedelta(hours=1)).replace(tzinfo=timezone(timedelta(hours=1))))
    assert predict(b, c).time_delta_sec == 0
    assert predict(b, c).decision == AUTO


def test_independent_floors_and_registered_burst():
    edge = measure(photo("a"), photo("b", 2), ATTR, ATTR, VALID)
    assert decide(replace(edge, siglip_cosine=0.77), POLICY).decision == REVIEW
    assert decide(replace(edge, dino_cosine=0.65), POLICY).match_type == "registered_burst"
    assert decide(replace(edge, dino_cosine=0.65, time_delta_sec=30), POLICY).decision != AUTO
    assert decide(replace(edge, dino_cosine=0.4), POLICY).decision != AUTO


@pytest.mark.parametrize(
    ("delta", "dino", "siglip", "matches", "spread"),
    [(1, 0.83, 0.87, 127, 0.017), (24, 0.96, 0.87, 22, 0.03)],
)
def test_timed_matches_confined_to_a_small_region_require_review_even_in_isolation(
    delta, dino, siglip, matches, spread
):
    # Two cameras with similar overlays or frames with a shared patch can have
    # many inliers without matching across the composition.
    raw = measure(photo("a"), photo("b", delta), ATTR, ATTR, VALID)
    edge = replace(
        raw,
        dino_cosine=dino,
        siglip_cosine=siglip,
        tentative_count=160,
        inlier_match_count=matches,
        coverage=spread,
    )
    isolated = decide(edge, POLICY)
    [group] = cluster({"a", "b"}, {isolated.key: isolated}, set(), [], POLICY)
    assert (group.group_type, group.status) == (STACK, REVIEW)
    assert decide(replace(edge, coverage=0.55, tentative_count=matches + 5), POLICY).decision == AUTO


@pytest.mark.parametrize(
    ("dino", "siglip"),
    [
        (POLICY.burst_dino - 0.01, POLICY.burst_siglip + 0.02),
        (POLICY.burst_dino + 0.02, POLICY.burst_siglip - 0.01),
        (POLICY.burst_dino - 0.02, POLICY.burst_siglip - 0.02),
    ],
)
def test_close_registered_bursts_just_below_either_floor_are_reviewed(dino, siglip):
    raw = measure(photo("a"), photo("b", 2), ATTR, ATTR, VALID)
    borderline = replace(raw, dino_cosine=dino, siglip_cosine=siglip)
    decision = decide(borderline, POLICY)
    assert (decision.decision, decision.predicted_type) == (REVIEW, STACK)
    assert decide(replace(borderline, trip_conflict=True), POLICY).decision == NO
    assert decide(replace(borderline, same_day=False), POLICY).decision == NO
    assert decide(replace(borderline, inlier_match_count=1), POLICY).decision == NO
    assert decide(replace(borderline, time_delta_sec=300), POLICY).decision == NO
    assert decide(replace(borderline, dino_cosine=0.15), POLICY).decision == NO


def test_small_but_well_supported_motion_is_a_separate_exposure():
    edge = measure(photo("a"), photo("b"), ATTR, ATTR, VALID)
    accurate = replace(
        edge,
        grid_drift=0.14,
        tentative_count=920,
        inlier_match_count=900,
        median_error=0.1,
        coverage=0.8,
    )
    assert accurate.motion_ratio > POLICY.max_motion_ratio
    assert decide(accurate, POLICY).predicted_type == STACK
    assert decide(replace(accurate, grid_drift=0.01), POLICY).predicted_type == NEAR


def test_same_second_stationary_exposures_require_evidence_of_an_edit():
    raw = measure(photo("a"), photo("b"), ATTR, ATTR, VALID)
    stationary = replace(raw, pixel_mae=1.5, colour_delta=0.4, colour_residual=1.02, jpeg_residual=1.03)
    assert decide(stationary, POLICY).predicted_type == STACK
    undated = replace(stationary, time_delta_sec=None, same_day=None)
    assert decide(undated, POLICY).decision == REVIEW
    assert decide(replace(undated, pixel_mae=0), POLICY).predicted_type == NEAR
    assert decide(replace(undated, jpeg_residual=0.05), POLICY).decision == AUTO
    graded = replace(undated, colour_delta=12, colour_residual=0.2)
    assert decide(graded, POLICY).decision == AUTO
    assert decide(replace(graded, coverage=0.01), POLICY).decision != AUTO


@pytest.mark.parametrize("kind", [NEAR, STACK])
@pytest.mark.parametrize("missing", [True, False])
def test_weak_or_absent_edge_never_chains(kind, missing):
    ids = set("abc")
    links = {}
    for a, b in combinations(sorted(ids), 2):
        e = predict(photo(a), photo(b), VALID if kind == NEAR else Geometry())
        links[e.key] = e
    if missing:
        del links["a", "c"]
    else:
        links["a", "c"] = replace(links["a", "c"], decision=NO)
    items = cluster(ids, links, set(), [], POLICY)
    assert [g.member_ids for g in items if g.status == AUTO] == [("a", "b")]
    assert [g.member_ids for g in items if g.status == REVIEW] == [("b", "c")]
    assert items == cluster(ids, dict(reversed(links.items())), set(), [], POLICY)


def test_every_cross_edge_is_required_between_two_existing_cliques():
    photos = [photo(i, j * 10) for j, i in enumerate("abcd")]
    edges = [predict(a, b) for a, b in combinations(photos, 2)]
    links = {e.key: e for e in edges}
    links["a", "d"] = replace(links["a", "d"], decision=NO)
    links["c", "d"] = replace(links["c", "d"], confidence=1)
    groups = cluster(set("abcd"), links, set(), [], POLICY)
    assert {g.member_ids for g in groups if g.status == AUTO} == {("a", "b"), ("c", "d")}


@pytest.mark.parametrize("kind", [NEAR, STACK])
def test_all_five_photo_edge_configurations_require_complete_groups(kind):
    # Five photos yield ten possible edges and 1,024 different graphs.
    ids = set("abcde")
    links = list(combinations(sorted(ids), 2))
    possible = [predict(photo(a), photo(b), VALID if kind == NEAR else None) for a, b in links]
    for mask in range(1 << len(links)):
        edges = {e.key: e for i, e in enumerate(possible) if mask & (1 << i)}
        groups = cluster(ids, edges, set(), [], POLICY)
        used, accepted, suggestions = set(), set(), set()
        for g in groups:
            if g.status == AUTO:
                assert used.isdisjoint(g.member_ids)
                used.update(g.member_ids)
                accepted.update(combinations(g.member_ids, 2))
            else:
                suggestions.add(g.member_ids)
        assert accepted <= edges.keys()
        assert suggestions == edges.keys() - accepted


def test_edit_with_missing_time_does_not_enter_a_stack_through_its_source():
    a, b, c = photo("a"), replace(photo("b"), captured=None), photo("c", 1)
    links = [predict(a, b, VALID), predict(a, c), predict(b, c)]
    groups = cluster(set("abc"), {e.key: e for e in links}, set(), [], POLICY)
    assert [(g.group_type, g.member_ids) for g in groups if g.status == AUTO] == [(NEAR, ("a", "b"))]
    assert {g.member_ids for g in groups if g.status == REVIEW} == {("a", "c"), ("b", "c")}


def test_phash_adds_rotated_candidates_beyond_k():
    def v(x, y, hashes):
        return Features(np.array([x, y]), np.array([x, y]), hashes)

    values = {
        "a": v(1, 0, (1, 2)),
        "b": v(0.9, 0.1, (3, 4)),
        "c": v(0, 1, (5, 1)),
        "d": v(0.1, 0.9, (6, 7)),
    }
    assert set(candidates(values, 1, 0)) == {("a", "b"), ("c", "d"), ("a", "c")}


def test_latest_directive_and_disconnected_volume():
    merge = Override("merge_groups", ("a", "b", "c"), STACK)
    split = Override("split_pair", ("a", "c"))
    blocked, locked = constraints([merge, split], set("abc"))
    assert blocked == {("a", "c")}
    assert locked[0].member_ids == ("a", "b")
    assert constraints([merge, split], set("ab")) == (blocked, locked)
    blocked, locked = constraints([merge, split, merge], set("abc"))
    assert not blocked
    assert locked[0].member_ids == ("a", "b", "c")
