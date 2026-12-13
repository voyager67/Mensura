"""Parametric bootstrap for MENSURA variance components and system contrasts.

Simulates synthetic datasets strictly from the fitted observation model (matching
the exact crossed + nested random-effect structure and outcome link), refits the
same estimator on each replicate, tracks convergence/failures explicitly, and
withholds confidence intervals whenever the convergence rate falls below threshold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import special

from mensura.core._pydantic import model_to_dict
from mensura.core.config import make_rng
from mensura.core.errors import EstimationError, FeatureUnavailableError
from mensura.design.incidence import DesignStructure, build_design_structure
from mensura.estimators.base import EstimationResult
from mensura.estimators.glmm import fit_binary_glmm
from mensura.estimators.moments import fit_balanced_mom
from mensura.estimators.reml import fit_crossed_reml
from mensura.schema.records import OutcomeType, ScoreRecord


@dataclass(frozen=True)
class BootstrapResult:
    """Parametric bootstrap summary with explicit failure accounting."""

    backend_name: str
    n_replicates: int
    n_converged: int
    n_failed: int
    success_rate: float
    min_success_rate: float
    intervals_withheld: bool
    variance_component_ci: dict[str, tuple[float, float]] | None
    fixed_effect_ci: dict[str, tuple[float, float]] | None
    contrast_ci: dict[tuple[str, str], tuple[float, float]] | None
    marginal_contrast_ci: dict[tuple[str, str], tuple[float, float]] | None
    warnings: tuple[str, ...]


def _simulate_from_fit(
    records: Sequence[ScoreRecord],
    structure: DesignStructure,
    fit: EstimationResult,
    rng: np.random.Generator,
) -> list[ScoreRecord]:
    """Generate one parametric bootstrap dataset matching the fitted observation model."""
    n = structure.n_obs
    eta = np.zeros(n, dtype=np.float64)

    # Fixed system effects
    for idx, sys_id in enumerate(structure.systems):
        eta += structure.fixed_X[:, idx] * fit.fixed_effects[sys_id]

    # Random effects (exact Z_k incidence structure)
    for comp, var_k in fit.variance_components.items():
        if comp == "e" or var_k <= 0.0:
            continue
        Z_k = structure.incidence[comp]
        u_k = rng.normal(0.0, np.sqrt(var_k), size=Z_k.shape[1])
        eta += Z_k @ u_k

    if fit.outcome_type == OutcomeType.CONTINUOUS.value:
        sigma_e = np.sqrt(max(fit.variance_components.get("e", 0.0), 0.0))
        y_sim = eta + rng.normal(0.0, sigma_e, size=n)
    elif fit.outcome_type == OutcomeType.BINARY.value:
        probs = special.expit(eta)
        y_sim = rng.binomial(1, probs).astype(np.float64)
    else:
        raise FeatureUnavailableError(
            f"Parametric bootstrap unavailable for outcome_type={fit.outcome_type!r}.",
            remedy="Bootstrap supports continuous Gaussian LMM and experimental binary GLMM only.",
        )

    sim_records: list[ScoreRecord] = []
    for rec, y_val in zip(records, y_sim, strict=True):
        d = model_to_dict(rec)
        d["score"] = float(y_val)
        sim_records.append(ScoreRecord(**d))
    return sim_records


def run_parametric_bootstrap(
    records: Sequence[ScoreRecord],
    fit: EstimationResult,
    *,
    n_replicates: int = 100,
    seed: int = 42,
    alpha: float = 0.05,
    min_success_rate: float = 0.90,
    allow_experimental_binary: bool = False,
) -> BootstrapResult:
    """Run parametric bootstrap with strict convergence accounting and interval withholding."""
    if fit.outcome_type == OutcomeType.ORDINAL.value:
        raise FeatureUnavailableError(
            "Parametric bootstrap is UNAVAILABLE for ordinal outcomes in v0.1.0.",
            remedy="Ordinal CLMM estimation is not supported in v0.1.0.",
        )
    if fit.outcome_type == OutcomeType.BINARY.value and not allow_experimental_binary:
        raise EstimationError(
            "Binary GLMM bootstrap requires explicit `allow_experimental_binary=True`.",
            remedy="Pass allow_experimental_binary=True for exploratory binary bootstrap.",
        )

    structure = build_design_structure(records)
    rng = make_rng(seed)
    comps = list(fit.variance_components.keys())
    systems = list(structure.systems)
    pairs = [
        (systems[a], systems[b]) for a in range(len(systems)) for b in range(a + 1, len(systems))
    ]

    vc_samples: dict[str, list[float]] = {c: [] for c in comps}
    fe_samples: dict[str, list[float]] = {s: [] for s in systems}
    contrast_samples: dict[tuple[str, str], list[float]] = {pair: [] for pair in pairs}
    marg_contrast_samples: dict[tuple[str, str], list[float]] = {pair: [] for pair in pairs}

    n_converged = 0
    n_failed = 0

    for _ in range(n_replicates):
        sim_recs = _simulate_from_fit(records, structure, fit, rng)
        try:
            if fit.backend_name == "balanced_mom":
                refit = fit_balanced_mom(sim_recs, components=comps)
            elif fit.backend_name == "crossed_reml":
                refit = fit_crossed_reml(sim_recs, components=comps)
            elif fit.backend_name == "binary_glmm_laplace":
                refit = fit_binary_glmm(sim_recs, components=comps)
            else:
                raise EstimationError(f"Unsupported bootstrap backend: {fit.backend_name!r}")
        except Exception:
            n_failed += 1
            continue

        if not refit.converged:
            n_failed += 1
            continue

        n_converged += 1
        for c in comps:
            vc_samples[c].append(refit.variance_components[c])
        for s in systems:
            fe_samples[s].append(refit.fixed_effects[s])
        for s1, s2 in pairs:
            contrast_samples[(s1, s2)].append(refit.fixed_effects[s1] - refit.fixed_effects[s2])
            if refit.marginal_system_means is not None:
                marg_contrast_samples[(s1, s2)].append(
                    refit.marginal_system_means[s1] - refit.marginal_system_means[s2]
                )

    success_rate = n_converged / float(n_replicates) if n_replicates > 0 else 0.0
    withheld = success_rate < min_success_rate or n_converged < 10
    warnings: list[str] = []

    if withheld:
        warnings.append(
            f"Bootstrap intervals WITHHELD: convergence rate {success_rate:.2%} < {min_success_rate:.2%} "
            f"({n_converged}/{n_replicates} converged)."
        )
        return BootstrapResult(
            backend_name=fit.backend_name,
            n_replicates=n_replicates,
            n_converged=n_converged,
            n_failed=n_failed,
            success_rate=success_rate,
            min_success_rate=min_success_rate,
            intervals_withheld=True,
            variance_component_ci=None,
            fixed_effect_ci=None,
            contrast_ci=None,
            marginal_contrast_ci=None,
            warnings=tuple(warnings),
        )

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    vc_ci = {
        c: (float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q)))
        for c, vals in vc_samples.items()
    }
    fe_ci = {
        s: (float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q)))
        for s, vals in fe_samples.items()
    }
    contrast_ci = {
        pair: (float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q)))
        for pair, vals in contrast_samples.items()
    }
    marg_ci = (
        {
            pair: (float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q)))
            for pair, vals in marg_contrast_samples.items()
        }
        if fit.marginal_system_means is not None
        else None
    )

    return BootstrapResult(
        backend_name=fit.backend_name,
        n_replicates=n_replicates,
        n_converged=n_converged,
        n_failed=n_failed,
        success_rate=success_rate,
        min_success_rate=min_success_rate,
        intervals_withheld=False,
        variance_component_ci=vc_ci,
        fixed_effect_ci=fe_ci,
        contrast_ci=contrast_ci,
        marginal_contrast_ci=marg_ci,
        warnings=tuple(warnings),
    )
