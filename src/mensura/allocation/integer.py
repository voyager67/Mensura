"""Exact bounded integer allocation search with global optimality certificates (M6).

Follows classical integer G-theory design search (Sanders, Theunissen & Baas 1989).
Exhaustively evaluates bounded integer boxes (with branch-and-bound pruning on cost)
so every returned solution carries an exact optimality gap (0.0) or explicit
infeasibility diagnosis citing structural variance floors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
    """Optimal bounded integer allocation with explicit certificate or infeasibility report."""

    feasible: bool
    objective: str  # "min_cost_for_mde" or "min_mde_for_budget"
    best_design: DStudyPoint | None
    optimality_gap: float | None  # 0.0 for exact exhaustive/pruned search over box
    n_candidates_evaluated: int
    n_feasible: int
    structural_floor_var: float
    structural_floor_mde: float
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
            "infeasibility_reason": self.infeasibility_reason,
        }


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
                        continue  # Exact cost lower-bound pruning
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

    return AllocationResult(
        feasible=True,
        objective="min_cost_for_mde",
        best_design=best_point,
        optimality_gap=0.0,
        n_candidates_evaluated=n_eval,
        n_feasible=n_feas,
        structural_floor_var=floor_var,
        structural_floor_mde=floor_mde,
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
    )
