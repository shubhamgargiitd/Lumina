"""Deterministic clique partitioning and explicit, ordered human constraints."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product

from .rules import AUTO, EXACT, NEAR, REVIEW, STACK, Evidence, Policy, stack_floor

Pair = tuple[str, str]


def pairs(ids: Iterable[str]) -> Iterable[Pair]:
    return combinations(sorted(ids), 2)


@dataclass(frozen=True)
class Group:
    group_type: str
    member_ids: tuple[str, ...]
    status: str
    confidence: float | None
    origin: str = "algorithm"

    @property
    def group_id(self) -> str:
        return sha256("|".join((self.group_type, *self.member_ids)).encode()).hexdigest()


@dataclass(frozen=True)
class Override:
    action: str
    member_ids: tuple[str, ...]
    group_type: str | None = None


def constraints(actions: Iterable[Override], present: set[str]) -> tuple[set[Pair], list[Group]]:
    """Replay even absent IDs so temporarily disconnected files retain their history."""
    forbidden = set()
    manual = []
    for action in actions:
        ids = set(action.member_ids)
        if action.action == "split_pair":
            a, b = action.member_ids
            forbidden.add(tuple(sorted([a, b])))
            # A later split releases the second endpoint from a previous manual group.
            for _, members in manual:
                if {a, b} <= members:
                    members.remove(b)
        elif action.action == "merge_groups":
            remain = []
            for kind, members in manual:
                if members & ids:
                    ids.update(members)
                else:
                    remain.append((kind, members))
            forbidden.difference_update(pairs(ids))
            manual = remain + [(action.group_type, ids)]
        else:
            raise ValueError(f"Unknown override {action.action}")
    forced = [
        Group(kind, tuple(sorted(ids & present)), AUTO, None, "user")
        for kind, ids in manual
        if len(ids & present) >= 2
    ]
    return forbidden, forced


def cluster(
    ids: set[str],
    evidence: dict[Pair, Evidence],
    blocked: set[Pair],
    forced: list[Group],
    policy: Policy,
) -> list[Group]:
    """Each join requires every cross-edge. No inferred edges or transitive closure."""
    locked = {i for g in forced for i in g.member_ids}
    assigned = {i: frozenset((i,)) for i in ids - locked}
    automatic = [
        e
        for e in evidence.values()
        if e.decision == AUTO
        and e.key not in blocked
        and e.left_id not in locked
        and e.right_id not in locked
    ]
    automatic.sort(key=lambda e: (-e.confidence, e.key))
    groups = list(forced)
    for level in (EXACT, NEAR, STACK):

        def permitted(key: Pair, level: str = level) -> bool:
            edge = evidence.get(key)
            if edge is None or key in blocked or edge.decision != AUTO:
                return False
            if level == STACK:
                return stack_floor(edge, policy)
            return edge.predicted_type == level or edge.predicted_type == EXACT

        joined = set()
        for edge in automatic:
            if edge.predicted_type != level:
                continue
            a, b = assigned[edge.left_id], assigned[edge.right_id]
            if a == b:
                continue
            if not all(permitted(tuple(sorted(link))) for link in product(a, b)):
                continue
            if level == STACK and not all(permitted(p) for block in (a, b) for p in pairs(block)):
                continue
            new = a | b
            joined.discard(a)
            joined.discard(b)
            joined.add(new)
            for i in new:
                assigned[i] = new
        # Keep nested, stronger groups. E.g. an exact pair inside an edit family.
        for block in joined:
            confidence = min(evidence[p].confidence for p in pairs(block))
            groups.append(Group(level, tuple(sorted(block)), AUTO, confidence))

    for edge in evidence.values():
        if edge.key in blocked or edge.left_id in locked or edge.right_id in locked:
            continue
        if assigned[edge.left_id] == assigned[edge.right_id]:
            continue
        if edge.decision in (AUTO, REVIEW):
            # A strong pair blocked by a missing or weak clique edge is a suggestion only.
            groups.append(Group(edge.predicted_type, edge.key, REVIEW, edge.confidence))
    return sorted(groups, key=lambda g: g.group_id)
