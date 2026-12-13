"""Classical Generalizability-Theory D-Study evaluation and structural floor detection.

Attribution: Classical multi-facet D-study variance projection and budget-constrained
design follow established G-theory literature (Woodward & Joe 1973; Sanders, Theunissen
& Baas 1989, 1991; Sanders 1992; Marcoulides 1993, 1995). MENSURA makes no novelty claim
for D-study or optimal allocation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from mensura.allocation.cost import EvaluationCostModel
from mensura.comparison.paired import compute_paired_contrast_variance
from mensura.estimators.base import EstimationResult
from mensura.power.power import mde_exact


@dataclass(frozen=True)
class DStudyPoint:
    """Projected precision, MDE, and cost for a candidate (n_i, n_t, n_r, n_j) design."""

    n_i: int
    n_t: int
    n_r: int
    n_j: int
    paired_var: float
    se: float
    mde_exact: float
    total_cost: float
    irreducible_floor_at_nj: float

    def to_dict(self) -> dict[str, object]:
        return {
            "n_i": self.n_i,
            "n_t": self.n_t,
            "n_r": self.n_r,
            "n_j": self.n_j,
            "paired_var": self.paired_var,
            "se": self.se,
            "mde_exact": self.mde_exact,
            "total_cost": self.total_cost,
            "irreducible_floor_at_nj": self.irreducible_floor_at_nj,
        }


def compute_structural_variance_floor(
    variance_components: Mapping[str, float],
    *,
    max_t: int,
    max_j: int,
) -> float:
    """Lower bound on Var(Delta_hat) as n_i -> inf and n_r -> inf for bounded (max_t, max_j).

    Specifically: 2 * (sigma2_st / max_t + sigma2_sj / max_j + sigma2_stj / (max_t * max_j)).
    """
    s_st = float(variance_components.get("st", 0.0))
    s_sj = float(variance_components.get("sj", 0.0))
    s_stj = float(variance_components.get("stj", 0.0))
    return float(2.0 * (s_st / max_t + s_sj / max_j + s_stj / (max_t * max_j)))


def evaluate_dstudy_design(
    fit: EstimationResult,
    cost_model: EvaluationCostModel,
    *,
    n_i: int,
    n_t: int = 1,
    n_r: int = 1,
    n_j: int = 1,
    alpha: float = 0.05,
    power_target: float = 0.80,
    allow_experimental: bool = False,
) -> DStudyPoint:
    """Project paired SE, exact MDE, and cost for a candidate design from validated M4 fit."""
    fit.assert_downstream_allowed(allow_experimental=allow_experimental)
    var_d, _ = compute_paired_contrast_variance(
        fit.variance_components, n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j
    )
    se = float(np.sqrt(max(var_d, 1e-18)))
    mde = mde_exact(se, alpha=alpha, power_target=power_target)
    cost = cost_model.total_cost(n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j)
    floor_nj = float(2.0 * float(fit.variance_components.get("sj", 0.0)) / float(n_j))
    return DStudyPoint(
        n_i=n_i,
        n_t=n_t,
        n_r=n_r,
        n_j=n_j,
        paired_var=var_d,
        se=se,
        mde_exact=mde,
        total_cost=cost,
        irreducible_floor_at_nj=floor_nj,
    )
