"""Pair decisions. Confidence is a reproducible strength score, not a probability."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt

from .catalog import Photo
from .features import Features, cosine, hamming
from .geometry import Geometry

EXACT = "exact"
NEAR = "near_duplicate"
STACK = "similar_stack"
AUTO = "auto_grouped"
REVIEW = "needs_review"
NO = "rejected"


@dataclass(frozen=True)
class Policy:
    top_k: int = 12
    hash_radius: int = 8
    min_inliers: int = 16
    min_fraction: float = 0.62
    min_coverage: float = 0.13
    max_error: float = 0.60
    min_detail: float = 0.935
    max_changed: float = 0.018
    max_grid_drift: float = 0.20
    max_motion_ratio: float = 22.0
    min_colour_delta: float = 3.0
    max_colour_residual: float = 0.50
    max_jpeg_residual: float = 0.50
    stack_seconds: float = 60.0
    stack_dino: float = 0.80
    stack_siglip: float = 0.80
    stack_without_geometry: float = 0.90
    burst_seconds: float = 5.0
    burst_dino: float = 0.55
    burst_siglip: float = 0.88
    burst_inliers: int = 64

    def __post_init__(self):
        if self.top_k < 1 or not 0 <= self.hash_radius <= 63 or self.min_inliers < 8:
            raise ValueError("Invalid candidate or inlier limits")
        if not (
            0 < self.stack_seconds <= 86400
            and 0 < self.max_error <= 3
            and 0 < self.max_grid_drift <= 2
            and 0 < self.min_colour_delta <= 255
            and self.burst_seconds > 0
            and self.burst_inliers >= 8
            and isfinite(self.max_motion_ratio)
            and self.max_motion_ratio > 0
        ):
            raise ValueError("Invalid time window or geometric tolerance")
        for value in (
            self.min_fraction,
            self.min_coverage,
            self.min_detail,
            self.max_changed,
            self.max_colour_residual,
            self.max_jpeg_residual,
            self.stack_dino,
            self.stack_siglip,
            self.stack_without_geometry,
            self.burst_dino,
            self.burst_siglip,
        ):
            if not 0 <= value <= 1:
                raise ValueError("Invalid similarity threshold")


@dataclass(frozen=True)
class Evidence:
    left_id: str
    right_id: str
    sha256_match: bool
    dino_cosine: float | None
    siglip_cosine: float | None
    phash_distance: int | None
    time_delta_sec: float | None
    same_day: bool | None
    trip_conflict: bool
    tentative_count: int
    inlier_match_count: int
    coverage: float
    median_error: float | None
    detail_cosine: float | None
    changed_fraction: float | None
    grid_drift: float | None
    pixel_mae: float | None = None
    colour_delta: float | None = None
    colour_residual: float | None = None
    jpeg_residual: float | None = None
    predicted_type: str | None = None
    decision: str = NO
    match_type: str | None = None
    confidence: float = 0.0
    reason: str = "insufficient evidence"

    @property
    def key(self) -> tuple[str, str]:
        return self.left_id, self.right_id

    @property
    def motion_ratio(self) -> float | None:
        """Scale grid displacement by the strength and extent of the keypoint fit."""
        if self.grid_drift is None or self.median_error is None:
            return None
        support = sqrt(self.coverage * self.inlier_match_count)
        return self.grid_drift * support / max(0.025, self.median_error)


def measure(a: Photo, b: Photo, x: Features | None, y: Features | None, g: Geometry) -> Evidence:
    dt = same_day = None
    if a.captured is not None and b.captured is not None:
        same_day = a.captured.date() == b.captured.date()
        if (a.captured.tzinfo is None) == (b.captured.tzinfo is None):
            dt = abs((a.captured - b.captured).total_seconds())
    dino = siglip = distance = None
    if x is not None and y is not None:
        dino = cosine(x.dino, y.dino)
        siglip = cosine(x.siglip, y.siglip)
        distance = hamming(x, y)
    return Evidence(
        *sorted((a.id, b.id)),
        a.sha256 == b.sha256,
        dino,
        siglip,
        distance,
        dt,
        same_day,
        bool(a.trip and b.trip and a.trip != b.trip),
        g.tentative,
        g.inliers,
        g.coverage,
        g.median_error,
        g.detail_cosine,
        g.changed_fraction,
        g.grid_drift,
        g.pixels.pixel_mae,
        g.pixels.colour_delta,
        g.pixels.colour_residual,
        g.pixels.jpeg_residual,
    )


def _short_registered_burst(e: Evidence, policy: Policy) -> bool:
    return (
        e.time_delta_sec is not None
        and e.time_delta_sec <= min(policy.stack_seconds, policy.burst_seconds)
        and e.inlier_match_count >= policy.burst_inliers
        and e.coverage >= 0.3
        and e.inlier_match_count >= 0.55 * e.tentative_count
        and e.median_error is not None
        and e.median_error <= 0.8
    )


def _broad_support(e: Evidence, p: Policy) -> bool:
    # A date stamp or camera overlay can produce many matches in a tiny patch.
    return (
        e.inlier_match_count >= p.min_inliers
        and e.inlier_match_count >= 0.4 * e.tentative_count
        and e.coverage >= p.min_coverage
    )


def stack_floor(e: Evidence, policy: Policy) -> bool:
    if (
        e.trip_conflict
        or e.same_day is not True
        or e.time_delta_sec is None
        or e.time_delta_sec > policy.stack_seconds
    ):
        return False
    if e.sha256_match:
        return True
    if e.dino_cosine is None or e.siglip_cosine is None:
        return False
    if e.dino_cosine >= policy.stack_dino and e.siglip_cosine >= policy.stack_siglip:
        return (
            _broad_support(e, policy)
            or min(e.dino_cosine, e.siglip_cosine) >= policy.stack_without_geometry
        )
    return (
        _short_registered_burst(e, policy)
        and e.dino_cosine >= policy.burst_dino
        and e.siglip_cosine >= policy.burst_siglip
    )


def _edit_evidence(e: Evidence, p: Policy) -> str | None:
    if e.grid_drift is None:
        return "registered edit transform and aligned image detail"
    if e.pixel_mae == 0:
        return "identical decoded pixels and SIFT consensus"
    if e.jpeg_residual is not None and e.jpeg_residual <= p.max_jpeg_residual:
        return "JPEG reconstruction and SIFT consensus"
    if (
        e.colour_delta is not None
        and e.colour_delta >= p.min_colour_delta
        and e.colour_residual is not None
        and e.colour_residual <= p.max_colour_residual
    ):
        return "consistent global colour transform and SIFT consensus"
    return None


def decide(e: Evidence, p: Policy) -> Evidence:
    if e.sha256_match:
        return replace(
            e,
            predicted_type=EXACT,
            decision=AUTO,
            confidence=1.0,
            match_type="binary",
            reason="identical full-file SHA-256",
        )
    if e.trip_conflict or e.same_day is False:
        return replace(e, reason="different capture days or trips")
    if e.dino_cosine is None or e.siglip_cosine is None:
        return replace(e, reason="unavailable image features")

    n = e.inlier_match_count
    fraction = n / max(1, e.tentative_count)
    aligned = (
        n >= p.min_inliers
        and fraction >= p.min_fraction
        and e.coverage >= p.min_coverage
        and e.median_error is not None
        and e.median_error <= p.max_error
        and e.detail_cosine is not None
        and e.detail_cosine >= p.min_detail
        and e.changed_fraction is not None
        and e.changed_fraction <= p.max_changed
        and (e.grid_drift is None or e.grid_drift <= p.max_grid_drift)
        and (e.motion_ratio is None or e.motion_ratio <= p.max_motion_ratio)
    )
    # A stationary camera may record multiple exposures in the same EXIF second.
    # Require positive evidence of an edit on an unchanged pixel grid.
    edit_reason = _edit_evidence(e, p)
    if aligned and edit_reason and (e.time_delta_sec == 0 or e.same_day is None):
        strength = (fraction + min(n / 80, 1) + e.detail_cosine + min(1, e.coverage / 0.5)) / 4
        return replace(
            e,
            predicted_type=NEAR,
            decision=AUTO,
            match_type="verified_edit",
            confidence=min(strength, 0.999999),
            reason=edit_reason,
        )

    visual = (e.dino_cosine + e.siglip_cosine) / 2
    if stack_floor(e, p):
        score = 0.9 * visual + 0.1 * (1 - e.time_delta_sec / p.stack_seconds)
        burst = e.dino_cosine < p.stack_dino or e.siglip_cosine < p.stack_siglip
        if aligned and not edit_reason:
            reason = "timed stack with a stable camera but no pixel evidence of an edit"
        elif burst:
            reason = "short burst with spatial consensus"
        elif _broad_support(e, p):
            reason = "both visual floors, broad keypoint support and capture window"
        else:
            reason = "both stricter visual floors and capture window"
        return replace(
            e,
            predicted_type=STACK,
            decision=AUTO,
            match_type="registered_burst" if burst else "timed_visual",
            confidence=min(score, 0.999999),
            reason=reason,
        )

    if e.time_delta_sec is not None and e.time_delta_sec > 1.5 * p.stack_seconds:
        return replace(e, reason="outside capture window")
    if (
        e.same_day is True
        and e.time_delta_sec is not None
        and e.time_delta_sec <= p.stack_seconds
        and e.dino_cosine >= p.stack_dino
        and e.siglip_cosine >= p.stack_siglip
    ):
        return replace(
            e,
            predicted_type=STACK,
            decision=REVIEW,
            match_type="uncertain_stack",
            confidence=visual,
            reason="visual agreement but insufficient keypoint coverage or consensus",
        )
    # Give the spatially verified short-burst path its own uncertainty band.
    # The ordinary stack's review floors can exceed the burst's acceptance floors.
    if (
        e.same_day is True
        and _short_registered_burst(e, p)
        and e.dino_cosine >= p.burst_dino - 0.10
        and e.siglip_cosine >= p.burst_siglip - 0.10
    ):
        return replace(
            e,
            predicted_type=STACK,
            decision=REVIEW,
            match_type="uncertain_stack",
            confidence=max(0.0, visual),
            reason="strong burst geometry but borderline visual similarity",
        )
    if (
        n >= 8
        and fraction >= 0.4
        and e.coverage >= 0.05
        and e.time_delta_sec in (0, None)
        and e.detail_cosine is not None
        and e.detail_cosine >= 0.75
    ):
        return replace(
            e,
            predicted_type=NEAR,
            decision=REVIEW,
            match_type="uncertain_edit",
            confidence=max(0.0, visual),
            reason="stable camera but no pixel evidence of an edit"
            if aligned and not edit_reason
            else "weak geometric or detail agreement",
        )
    # Without a clock, require particularly strong visual evidence before even
    # presenting a suggestion. Shared scenery alone would flood the review list.
    spatial = n >= p.min_inliers and fraction >= p.min_fraction and e.coverage >= p.min_coverage
    margin = 0.08 if e.time_delta_sec is None and not spatial else -0.10
    if e.dino_cosine >= min(1, p.stack_dino + margin) and e.siglip_cosine >= min(
        1, p.stack_siglip + margin
    ):
        return replace(
            e,
            predicted_type=STACK,
            decision=REVIEW,
            match_type="uncertain_stack",
            confidence=max(0.0, visual),
            reason="missing time or borderline visual/time evidence",
        )
    return e
