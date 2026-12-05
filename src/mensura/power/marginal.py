"""Outcome-scale G-computation / marginalization for binary logit-link models (M5)."""

from __future__ import annotations

from dataclasses import dataclass

from mensura.estimators.base import EstimationResult
from mensura.estimators.glmm import marginalize_logit_mean
from mensura.schema.records import OutcomeType


@dataclass(frozen=True)
class MarginalContrastResult:
    """Marginal probability-scale contrast from G-computation (separate from latent logit scale)."""

    system_a: str
    system_b: str
    latent_logit_a: float
    latent_logit_b: float
    latent_logit_diff: float
    marginal_prob_a: float
    marginal_prob_b: float
    marginal_prob_diff: float
    total_random_logit_var: float


def compute_marginal_binary_contrast(
    fit: EstimationResult,
    system_a: str,
    system_b: str,
    *,
    allow_experimental: bool = False,
) -> MarginalContrastResult:
    """Compute marginal probability-scale difference via Gauss-Hermite G-computation."""
    fit.assert_downstream_allowed(allow_experimental=allow_experimental)
    if fit.outcome_type != OutcomeType.BINARY.value:
        raise ValueError(f"Expected binary GLMM fit, got outcome_type={fit.outcome_type!r}.")

    b_a = float(fit.fixed_effects[system_a])
    b_b = float(fit.fixed_effects[system_b])
    total_var = float(sum(fit.variance_components.values()))
    p_a = marginalize_logit_mean(b_a, total_var)
    p_b = marginalize_logit_mean(b_b, total_var)
    return MarginalContrastResult(
        system_a=system_a,
        system_b=system_b,
        latent_logit_a=b_a,
        latent_logit_b=b_b,
        latent_logit_diff=b_a - b_b,
        marginal_prob_a=p_a,
        marginal_prob_b=p_b,
        marginal_prob_diff=p_a - p_b,
        total_random_logit_var=total_var,
    )
