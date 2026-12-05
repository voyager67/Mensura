"""Validity-gated anytime-valid sequential monitoring for independent block updates (M6).

Implements a classical sub-Gaussian / bounded Hoeffding mixture-martingale confidence
sequence (Howard et al. 2021) ONLY when the caller explicitly verifies that sequential
blocks are independent units (e.g., disjoint benchmark item batches with fixed judges
and templates).

Does NOT claim novelty or bundle unverified/unlicensed GLIDE or CAQ code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mensura.core.errors import ValidationGateError


@dataclass(frozen=True)
class SequentialAssumptions:
    """Explicit validity checklist required before emitting anytime-valid bounds."""

    independent_block_units: bool
    fixed_non_adaptive_facets: bool
    known_bounded_range: tuple[float, float] | None = None  # (low, high) for Hoeffding CS


@dataclass(frozen=True)
class ConfidenceSequenceStep:
    """Single step of a time-uniform confidence sequence."""

    t: int
    running_mean: float
    radius: float
    lower: float
    upper: float


def compute_independent_block_cs(
    block_means: np.ndarray,
    *,
    assumptions: SequentialAssumptions,
    alpha: float = 0.05,
    rho: float = 1.0,
) -> list[ConfidenceSequenceStep]:
    """Compute a time-uniform Hoeffding-mixture confidence sequence for bounded independent blocks.

    Uses Howard et al. (2021) normal-mixture boundary for sub-Gaussian random variables
    with scale sigma = (high - low) / 2:
        radius_t = sigma * sqrt( (t + rho) / t^2 * (2 * log(sqrt((t + rho) / rho) / alpha)) )
    """
    if not assumptions.independent_block_units or not assumptions.fixed_non_adaptive_facets:
        raise ValidationGateError(
            "Sequential confidence sequence BLOCKED: independent_block_units and fixed_non_adaptive_facets "
            "must both be verified True.",
            remedy=(
                "Aggregate dependent runs/judges into independent item-level blocks first, or use "
                "fixed-horizon paired inference."
            ),
        )
    if assumptions.known_bounded_range is None:
        raise ValidationGateError(
            "Sequential Hoeffding-mixture CS requires an explicit known_bounded_range=(low, high).",
            remedy="Provide the known score bounds (e.g., (-1.0, 1.0) for binary paired contrasts).",
        )
    lo, hi = assumptions.known_bounded_range
    if hi <= lo:
        raise ValueError(f"Invalid bounded range: ({lo}, {hi}).")

    vals = np.asarray(block_means, dtype=np.float64)
    if vals.size == 0:
        raise ValueError("block_means must be non-empty.")
    if np.any(vals < lo - 1e-9) or np.any(vals > hi + 1e-9):
        raise ValidationGateError(
            f"Observed block means fall outside declared bounds [{lo}, {hi}].",
            remedy="Provide accurate score bounds matching the observation range.",
        )

    sigma = 0.5 * (hi - lo)
    steps: list[ConfidenceSequenceStep] = []
    cumsum = 0.0
    for idx, val in enumerate(vals, start=1):
        cumsum += float(val)
        mean_t = cumsum / float(idx)
        # Two-sided time-uniform normal-mixture boundary (alpha/2 per tail -> alpha in log)
        inside = 2.0 * np.log(np.sqrt((idx + rho) / rho) / (alpha / 2.0))
        rad = float(sigma * np.sqrt(((idx + rho) / float(idx * idx)) * inside))
        steps.append(
            ConfidenceSequenceStep(
                t=idx,
                running_mean=mean_t,
                radius=rad,
                lower=mean_t - rad,
                upper=mean_t + rad,
            )
        )
    return steps
