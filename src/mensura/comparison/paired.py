"""Paired system comparisons, G/Phi coefficients, and correlation sensitivity (M5)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats

from mensura.comparison.covariance import general_component_paired_variance
from mensura.estimators.base import EstimationResult


def paired_variance_divisors(*, n_i: int, n_t: int, n_r: int, n_j: int) -> dict[str, float]:
    """Return exact facet divisors q_f for the 9 paired-comparison components in M0."""
    return {
        "si": float(n_i),
        "st": float(n_t),
        "sj": float(n_j),
        "sit": float(n_i * n_t),
        "sij": float(n_i * n_j),
        "stj": float(n_t * n_j),
        "sitj": float(n_i * n_t * n_j),
        "run": float(n_i * n_t * n_r),
        "e": float(n_i * n_t * n_r * n_j),
    }


def compute_paired_contrast_variance(
    variance_components: Mapping[str, float],
    *,
    n_i: int,
    n_t: int = 1,
    n_r: int = 1,
    n_j: int = 1,
    rho_by_component: Mapping[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute Var(Delta_hat) and per-component contributions using M0 paired variance formula."""
    divs = paired_variance_divisors(n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j)
    rhos = rho_by_component or {}
    contributions: dict[str, float] = {}
    total_var = 0.0

    for comp, q_f in divs.items():
        s2 = float(variance_components.get(comp, 0.0))
        if s2 <= 0.0:
            contributions[comp] = 0.0
            continue
        rho_f = float(rhos.get(comp, 0.0))
        v_f = general_component_paired_variance(
            sigma2_s=s2,
            sigma2_s_prime=s2,
            rho=rho_f,
            divisor_q=q_f,
        )
        contributions[comp] = v_f
        total_var += v_f

    return float(total_var), contributions


@dataclass(frozen=True)
class PairedComparisonResult:
    """Paired system contrast with correlation sensitivity and floor disclosures."""

    system_a: str
    system_b: str
    scale: str
    delta_hat: float
    se_rho0: float
    ci_95_rho0: tuple[float, float]
    z_stat_rho0: float
    p_value_two_sided_rho0: float
    component_contributions_rho0: dict[str, float]
    rho_sensitivity_se: dict[str, float]
    unidentified_paired_components: tuple[str, ...]
    structural_floors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "system_a": self.system_a,
            "system_b": self.system_b,
            "scale": self.scale,
            "delta_hat": self.delta_hat,
            "se_rho0": self.se_rho0,
            "ci_95_rho0": list(self.ci_95_rho0),
            "z_stat_rho0": self.z_stat_rho0,
            "p_value_two_sided_rho0": self.p_value_two_sided_rho0,
            "component_contributions_rho0": dict(self.component_contributions_rho0),
            "rho_sensitivity_se": dict(self.rho_sensitivity_se),
            "unidentified_paired_components": list(self.unidentified_paired_components),
            "structural_floors": list(self.structural_floors),
            "warnings": list(self.warnings),
        }


def compare_systems_paired(
    fit: EstimationResult,
    system_a: str,
    system_b: str,
    *,
    alpha: float = 0.05,
    rho_grid: tuple[float, ...] = (-0.25, 0.0, 0.25, 0.50, 0.75),
    allow_experimental: bool = False,
) -> PairedComparisonResult:
    """Compare two named systems using M4-validated variance components.

    Strictly enforces the M4 -> M5 gate and reports cross-system correlation sensitivity
    rather than silently assuming rho = 0.
    """
    fit.assert_downstream_allowed(allow_experimental=allow_experimental)

    if system_a not in fit.fixed_effects or system_b not in fit.fixed_effects:
        raise ValueError(
            f"Systems ({system_a!r}, {system_b!r}) not found in fitted fixed_effects: "
            f"{sorted(fit.fixed_effects.keys())}."
        )

    fc = fit.design_report.facet_counts
    n_i = max(int(fc.get("items", 1)), 1)
    n_t = max(int(fc.get("templates", 1)), 1)
    n_r = max(int(fc.get("runs_per_cell_max", 1)), 1)
    n_j = max(int(fc.get("judges", 1)), 1)

    delta_hat = float(fit.fixed_effects[system_a] - fit.fixed_effects[system_b])
    var0, contrib0 = compute_paired_contrast_variance(
        fit.variance_components, n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j
    )
    se0 = float(np.sqrt(max(var0, 1e-18)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_95 = (delta_hat - z_crit * se0, delta_hat + z_crit * se0)
    z_stat = float(delta_hat / se0)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    # Cross-system correlation sensitivity across uniform rho_grid on system-specific terms
    rho_sens: dict[str, float] = {}
    for rho in rho_grid:
        rho_map = {c: rho for c in ("si", "st", "sj", "sit", "sij", "stj", "sitj")}
        v_r, _ = compute_paired_contrast_variance(
            fit.variance_components, n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j, rho_by_component=rho_map
        )
        rho_sens[f"rho={rho:+.2f}"] = float(np.sqrt(max(v_r, 0.0)))

    unidentified_paired = tuple(
        c
        for c in ("si", "st", "sj", "sit", "sij", "stj", "sitj", "run", "e")
        if c in fit.design_report.blocked_components
    )
    warnings: list[str] = []
    if not fit.design_report.is_balanced:
        warnings.append(
            "Design is unbalanced; balanced-grid Var(Delta_hat) is an approximation using max cell counts."
        )
    if unidentified_paired:
        warnings.append(
            f"Unidentified paired variance components omitted from SE (could not be estimated from this design): "
            f"{list(unidentified_paired)}."
        )

    return PairedComparisonResult(
        system_a=system_a,
        system_b=system_b,
        scale=fit.scale,
        delta_hat=delta_hat,
        se_rho0=se0,
        ci_95_rho0=ci_95,
        z_stat_rho0=z_stat,
        p_value_two_sided_rho0=p_val,
        component_contributions_rho0=contrib0,
        rho_sensitivity_se=rho_sens,
        unidentified_paired_components=unidentified_paired,
        structural_floors=fit.design_report.structural_floors,
        warnings=tuple(warnings),
    )


def compute_g_and_phi_coefficients(
    *,
    system_effect_var: float,
    variance_components: Mapping[str, float],
    n_i: int,
    n_t: int = 1,
    n_r: int = 1,
    n_j: int = 1,
) -> dict[str, float]:
    """Compute classical G-theory generalizability (E_rho2) and dependability (Phi) coefficients."""
    divs = paired_variance_divisors(n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j)
    # Relative error variance (interaction + nested + residual terms affecting rankings)
    rel_err = sum(float(variance_components.get(c, 0.0)) / q for c, q in divs.items())
    # Absolute error variance adds facet main-effect variances (i, t, j, it, ij, tj, itj)
    abs_extra_divs = {
        "i": float(n_i),
        "t": float(n_t),
        "j": float(n_j),
        "it": float(n_i * n_t),
        "ij": float(n_i * n_j),
        "tj": float(n_t * n_j),
        "itj": float(n_i * n_t * n_j),
    }
    abs_err = rel_err + sum(
        float(variance_components.get(c, 0.0)) / q for c, q in abs_extra_divs.items()
    )
    g_coeff = (
        system_effect_var / (system_effect_var + rel_err)
        if (system_effect_var + rel_err) > 0
        else 0.0
    )
    phi_coeff = (
        system_effect_var / (system_effect_var + abs_err)
        if (system_effect_var + abs_err) > 0
        else 0.0
    )
    return {
        "relative_error_var": float(rel_err),
        "absolute_error_var": float(abs_err),
        "g_coefficient": float(g_coeff),
        "phi_coefficient": float(phi_coeff),
    }
