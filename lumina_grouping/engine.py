"""Standalone offline grouping API. No imports from the application or network clients."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import asdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2 as cv

from . import features
from .catalog import Photo, digest, scan
from .cluster import Group, Pair, cluster, constraints, pairs
from .geometry import Geometry, describe, verify
from .rules import AUTO, NEAR, Evidence, Policy, decide, measure
from .storage import database, overrides, publish, validate_output
from .weights import DINO, SIGLIP

Progress = Callable[[str], None]
DEFAULT_POLICY = Policy()


def _time_candidates(photos: list[Photo], window: float):
    """Complete dense bursts even when their size exceeds K."""
    for aware in (False, True):
        timed = sorted(
            (p.captured, p.sha256)
            for p in photos
            if p.captured and (p.captured.tzinfo is not None) == aware
        )
        start = 0
        for end, (stamp, key) in enumerate(timed):
            while (stamp - timed[start][0]).total_seconds() > window:
                start += 1
            for pos in range(start, end):
                yield tuple(sorted((key, timed[pos][1])))


def _analyse(
    photos: list[Photo],
    root: Path,
    weights: Path,
    device: str,
    policy: Policy,
    forced: list[Group],
    progress: Progress,
) -> dict[Pair, Evidence]:
    by_id = {photo.id: photo for photo in photos}
    by_hash = defaultdict(list)
    for photo in photos:
        by_hash[photo.sha256].append(photo)
    unique = [items[0] for items in by_hash.values() if not items[0].error]
    progress(f"{len(photos)} files, {len(unique)} distinct decodable images")
    vectors = features.extract(unique, root, weights, device, progress) if len(unique) > 1 else {}
    evidence = {}
    for copies in by_hash.values():
        for a, b in pairs(p.id for p in copies):
            e = measure(by_id[a], by_id[b], None, None, Geometry())
            evidence[e.key] = decide(e, policy)

    @lru_cache(maxsize=384)
    def local(key: str):
        return describe(root / by_hash[key][0].path)

    candidates = set(features.candidates(vectors, policy.top_k, policy.hash_radius))
    candidates.update(_time_candidates(unique, policy.stack_seconds))
    for group in forced:
        for a, b in pairs(group.member_ids):
            left, right = by_id[a].sha256, by_id[b].sha256
            if left != right:
                candidates.add(tuple(sorted((left, right))))
    neighbours: dict[str, set[str]] = defaultdict(set)

    def check(a: str, b: str) -> None:
        x, y = vectors.get(a), vectors.get(b)
        geometry = verify(local(a), local(b)) if x and y else Geometry()
        for left, right in product(by_hash[a], by_hash[b]):
            e = decide(measure(left, right, x, y, geometry), policy)
            evidence[e.key] = e
            if e.decision == AUTO and e.predicted_type == NEAR:
                neighbours[a].add(b)
                neighbours[b].add(a)

    progress(f"Verifying {len(candidates)} candidate pairs")
    try:
        for i, (a, b) in enumerate(sorted(candidates), 1):
            check(a, b)
            if i % 250 == 0:
                progress(f"Verified {i}/{len(candidates)}")
        # A crop and a rotation can both match their source yet miss each
        # other's top K. Sharing a verified neighbour only proposes a check.
        # Every extra edge must pass the full verifier on its own pixels.
        extra = {
            link
            for adjacent in neighbours.values()
            for link in pairs(adjacent)
            if link not in candidates
        }
        if extra:
            progress(f"Checking {len(extra)} missing edit-family edges")
        for a, b in sorted(extra):
            check(a, b)
    finally:
        local.cache_clear()
    return evidence


def group_library(
    root: Path,
    output: Path,
    weights: Path,
    *,
    device: str = "cpu",
    policy: Policy = DEFAULT_POLICY,
    trips: Mapping[str, str] | None = None,
    progress: Progress = lambda message: None,
) -> list[Group]:
    """Read library, verify candidates and atomically publish a fresh prediction snapshot."""
    root, output, weights = Path(root).resolve(), Path(output), Path(weights)
    if device not in {"cpu", "cuda"}:
        raise ValueError("Select cpu or cuda")
    validate_output(output, root)
    photos = scan(root, trips)
    ids = {p.id for p in photos}
    with database(output, root) as conn:
        actions = overrides(conn)
    blocked, forced = constraints(actions, ids)
    previous = cv.getNumThreads()
    try:
        cv.setNumThreads(1)
        evidence = _analyse(photos, root, weights, device, policy, forced, progress)
    finally:
        cv.setNumThreads(previous)
    groups = cluster(ids, evidence, blocked, forced, policy)
    for photo in photos:
        if digest(root / photo.path) != photo.sha256:
            raise RuntimeError(f"Photo changed during analysis: {photo.path}")
    metadata = {
        "library": str(root),
        "device": device,
        "policy": json.dumps(asdict(policy), sort_keys=True),
        "dino": DINO.sha256,
        "siglip": SIGLIP.sha256,
        "override_count": str(len(actions)),
    }
    with database(output, root) as conn:
        if actions != overrides(conn):
            raise RuntimeError("Overrides changed during analysis. Re-run to apply them.")
        publish(conn, photos, groups, (evidence[key] for key in sorted(evidence)), metadata)
    return groups
