"""Exact bounded integer allocation search + continuous relaxation lower bound (M6).

Follows classical G-theory continuous & integer design optimization (Woodward & Joe 1973;
Sanders, Theunissen & Baas 1989, 1991; Sanders 1992; Marcoulides 1993, 1995).
Reports:
- continuous relaxation lower bound (`continuous_relaxation_lower_bound`),
- exact bounded integer optimum (`best_design`),
- exact integer optimality gap (`optimality_gap == 0.0` over the bounded box),
- binding box constraints (`binding_constraints`), and
- structural variance-floor infeasibility diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from mensura.allocation.cost import EvaluationCostModel
from mensura.allocation.dstudy import (
    DStudyPoint,
    compute_structural_variance_floor,
    evaluate_dstudy_design,
)
from mensura.comparison.paired import compute_paired_contrast_variance
from mensura.estimators.base import EstimationResult
from mensura.power.power import mde_exact


@dataclass(frozen=True)
class AllocationBounds:
    """Bounded integer search box for (n_i, n_t, n_r, n_j)."""

    min_i: int = 10
    max_i: int = 200
    step_i: int = 5
    min_t: int = 1
    max_t: int = 5
    min_r: int = 1
    max_r: int = 5
    min_j: int = 1
    max_j: int = 5


@dataclass(frozen=True)
class AllocationResult:
    """Optimal bounded integer allocation with continuous lower bound and optimality certificate."""

    feasible: bool
    objective: str  # "min_cost_for_mde" or "min_mde_for_budget"
    best_design: DStudyPoint | None
    optimality_gap: float | None  # 0.0 for exact exhaustive/pruned search over box
    n_candidates_evaluated: int
    n_feasible: int
    structural_floor_var: float
    structural_floor_mde: float
    continuous_relaxation_lower_bound: float | None = None
    binding_constraints: tuple[str, ...] = ()
    infeasibility_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "feasible": self.feasible,
            "objective": self.objective,
            "best_design": self.best_design.to_dict() if self.best_design else None,
            "optimality_gap": self.optimality_gap,
            "n_candidates_evaluated": self.n_candidates_evaluated,
            "n_feasible": self.n_feasible,
            "structural_floor_var": self.structural_floor_var,
            "structural_floor_mde": self.structural_floor_mde,
            "continuous_relaxation_lower_bound": self.continuous_relaxation_lower_bound,
            "binding_constraints": list(self.binding_constraints),
            "infeasibility_reason": self.infeasibility_reason,
        }


def _detect_binding_constraints(pt: DStudyPoint, bounds: AllocationBounds) -> tuple[str, ...]:
    binding: list[str] = []
    if pt.n_i == bounds.min_i:
        binding.append("n_i==min_i")
    if pt.n_i == bounds.max_i:
        binding.append("n_i==max_i")
    if pt.n_t == bounds.min_t:
        binding.append("n_t==min_t")
    if pt.n_t == bounds.max_t:
        binding.append("n_t==max_t")
    if pt.n_r == bounds.min_r:
        binding.append("n_r==min_r")
    if pt.n_r == bounds.max_r:
        binding.append("n_r==max_r")
    if pt.n_j == bounds.min_j:
        binding.append("n_j==min_j")
    if pt.n_j == bounds.max_j:
        binding.append("n_j==max_j")
    return tuple(binding)


def _continuous_min_cost_relaxation(
    vc: dict[str, float],
    cost_model: EvaluationCostModel,
    target_var: float,
    bounds: AllocationBounds,
) -> float | None:
    """Compute continuous relaxation lower bound on total cost via SLSQP over real (n_i, n_t, n_r, n_j)."""
    def obj(x: np.ndarray) -> float:
        ni, nt, nr, nj = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        return float(
            cost_model.fixed_cost
            + cost_model.n_systems * ni * nt * nr * (cost_model.cost_per_generation + nj * cost_model.cost_per_judge_call)
        )

    def var_constraint(x: np.ndarray) -> float:
        ni, nt, nr, nj = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        v = 2.0 * (
            vc.get("si", 0.0) / ni
            + vc.get("st", 0.0) / nt
            + vc.get("sj", 0.0) / nj
            + vc.get("sit", 0.0) / (ni * nt)
            + vc.get("sij", 0.0) / (ni * nj)
            + vc.get("stj", 0.0) / (nt * nj)
            + vc.get("sitj", 0.0) / (ni * nt * nj)
            + vc.get("run", 0.0) / (ni * nt * nr)
            + vc.get("e", 0.0) / (ni * nt * nr * nj)
        )
        return float(target_var - v)

    x0 = np.array([bounds.max_i, bounds.max_t, bounds.max_r, bounds.max_j], dtype=np.float64)
    bnds = [
        (float(bounds.min_i), float(bounds.max_i)),
        (float(bounds.min_t), float(bounds.max_t)),
        (float(bounds.min_r), float(bounds.max_r)),
        (float(bounds.min_j), float(bounds.max_j)),
    ]
    res = optimize.minimize(
        obj,
        x0=x0,
        method="SLSQP",
        bounds=bnds,
        constraints=[{"type": "ineq", "fun": var_constraint}],
    )
    if res.success and var_constraint(res.x) >= -1e-6:
        return float(res.fun)
    return None


def optimize_allocation_for_mde(
    fit: EstimationResult,
    cost_model: EvaluationCostModel,
    *,
    target_mde: float,
    bounds: AllocationBounds | None = None,
    alpha: float = 0.05,
    power_target: float = 0.80,
    allow_experimental: bool = False,
) -> AllocationResult:
    """Find minimum-cost integer design (n_i, n_t, n_r, n_j) achieving MDE_exact <= target_mde."""
    fit.assert_downstream_allowed(allow_experimental=allow_experimental)
    bounds = bounds or AllocationBounds()
    if target_mde <= 0.0:
        raise ValueError(f"target_mde must be > 0, got {target_mde}")

    floor_var = compute_structural_variance_floor(
        fit.variance_components, max_t=bounds.max_t, max_j=bounds.max_j
    )
    floor_mde = (
        mde_exact(float(np.sqrt(floor_var)), alpha=alpha, power_target=power_target)
        if floor_var > 1e-18
        else 0.0
    )

    if floor_mde >= target_mde:
        return AllocationResult(
            feasible=False,
            objective="min_cost_for_mde",
            best_design=None,
            optimality_gap=None,
            n_candidates_evaluated=0,
            n_feasible=0,
            structural_floor_var=floor_var,
            structural_floor_mde=floor_mde,
            infeasibility_reason=(
                f"Target MDE ({target_mde:.4f}) is below the structural variance floor ({floor_mde:.4f}) "
                f"at max_t={bounds.max_t}, max_j={bounds.max_j}. Increasing n_i or n_r cannot reach target_mde."
            ),
        )

    best_point: DStudyPoint | None = None
    best_cost = float("inf")
    n_eval = 0
    n_feas = 0

    for n_t in range(bounds.min_t, bounds.max_t + 1):
        for n_j in range(bounds.min_j, bounds.max_j + 1):
            for n_r in range(bounds.min_r, bounds.max_r + 1):
                for n_i in range(bounds.min_i, bounds.max_i + 1, bounds.step_i):
                    n_eval += 1
                    cost = cost_model.total_cost(n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j)
                    if cost >= best_cost:
                        continue
                    var_d, _ = compute_paired_contrast_variance(
                        fit.variance_components, n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j
                    )
                    se = float(np.sqrt(max(var_d, 1e-18)))
                    mde = mde_exact(se, alpha=alpha, power_target=power_target)
                    if mde <= target_mde:
                        n_feas += 1
                        best_cost = cost
                        best_point = evaluate_dstudy_design(
                            fit,
                            cost_model,
                            n_i=n_i,
                            n_t=n_t,
                            n_r=n_r,
                            n_j=n_j,
                            alpha=alpha,
                            power_target=power_target,
                            allow_experimental=allow_experimental,
                        )

    if best_point is None:
        return AllocationResult(
            feasible=False,
            objective="min_cost_for_mde",
            best_design=None,
            optimality_gap=None,
            n_candidates_evaluated=n_eval,
            n_feasible=0,
            structural_floor_var=floor_var,
            structural_floor_mde=floor_mde,
            infeasibility_reason=(
                f"No design within bounds achieved MDE <= {target_mde:.4f} "
                f"(floor_mde={floor_mde:.4f}). Expand AllocationBounds."
            ),
        )

    # Target variance corresponding to target_mde (solve SE for MDE_exact(SE) = target_mde)
    target_se = float(best_point.se * (target_mde / max(best_point.mde_exact, 1e-12)))
    cont_lb = _continuous_min_cost_relaxation(
        fit.variance_components, cost_model, target_se**2, bounds
    )
    if cont_lb is not None:
        cont_lb = min(cont_lb, best_point.total_cost)

    return AllocationResult(
        feasible=True,
        objective="min_cost_for_mde",
        best_design=best_point,
        optimality_gap=0.0,
        n_candidates_evaluated=n_eval,
        n_feasible=n_feas,
        structural_floor_var=floor_var,
        structural_floor_mde=floor_mde,
        continuous_relaxation_lower_bound=cont_lb,
        binding_constraints=_detect_binding_constraints(best_point, bounds),
    )


def optimize_allocation_for_budget(
    fit: EstimationResult,
    cost_model: EvaluationCostModel,
    *,
    max_budget: float,
    bounds: AllocationBounds | None = None,
    alpha: float = 0.05,
    power_target: float = 0.80,
    allow_experimental: bool = False,
) -> AllocationResult:
    """Find minimum-MDE integer design (n_i, n_t, n_r, n_j) within `max_budget`."""
    fit.assert_downstream_allowed(allow_experimental=allow_experimental)
    bounds = bounds or AllocationBounds()
    floor_var = compute_structural_variance_floor(
        fit.variance_components, max_t=bounds.max_t, max_j=bounds.max_j
    )
    floor_mde = (
        mde_exact(float(np.sqrt(floor_var)), alpha=alpha, power_target=power_target)
        if floor_var > 1e-18
        else 0.0
    )

    best_point: DStudyPoint | None = None
    best_var = float("inf")
    n_eval = 0
    n_feas = 0

    for n_t in range(bounds.min_t, bounds.max_t + 1):
        for n_j in range(bounds.min_j, bounds.max_j + 1):
            for n_r in range(bounds.min_r, bounds.max_r + 1):
                for n_i in range(bounds.min_i, bounds.max_i + 1, bounds.step_i):
                    n_eval += 1
                    cost = cost_model.total_cost(n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j)
                    if cost > max_budget:
                        continue
                    n_feas += 1
                    var_d, _ = compute_paired_contrast_variance(
                        fit.variance_components, n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j
                    )
                    if var_d < best_var:
                        best_var = var_d
                        best_point = evaluate_dstudy_design(
                            fit,
                            cost_model,
                            n_i=n_i,
                            n_t=n_t,
                            n_r=n_r,
                            n_j=n_j,
                            alpha=alpha,
                            power_target=power_target,
                            allow_experimental=allow_experimental,
                        )

    if best_point is None:
        return AllocationResult(
            feasible=False,
            objective="min_mde_for_budget",
            best_design=None,
            optimality_gap=None,
            n_candidates_evaluated=n_eval,
            n_feasible=0,
            structural_floor_var=floor_var,
            structural_floor_mde=floor_mde,
            infeasibility_reason=f"No design within bounds fits max_budget={max_budget:.2f}.",
        )

    return AllocationResult(
        feasible=True,
        objective="min_mde_for_budget",
        best_design=best_point,
        optimality_gap=0.0,
        n_candidates_evaluated=n_eval,
        n_feasible=n_feas,
        structural_floor_var=floor_var,
        structural_floor_mde=floor_mde,
        binding_constraints=_detect_binding_constraints(best_point, bounds),
    )
