"""Exact bounded integer allocation search + mathematically certified convex-GP lower bound (M6).

Follows classical G-theory continuous & integer design optimization (Woodward & Joe 1973;
Sanders, Theunissen & Baas 1989, 1991; Sanders 1992; Marcoulides 1993, 1995).

Global lower-bound certification:
Under log-variables u = (log n_i, log n_t, log n_r, log n_j) in [l, h], both
log(variable_cost(u)) and log(Var(Delta_hat)(u)) are log-sum-exp of affine functions,
hence globally CONVEX (a Geometric Program in convex form).
For any primal point u* in [l, h] and any dual multiplier lam >= 0, convexity of
L(u, lam) = f0(u) + lam * f1(u) guarantees the exact analytical weak-duality global lower bound:

    f0* >= f0(u*) + lam * f1(u*) + sum_d min(g_d * (l_d - u*_d), g_d * (h_d - u*_d))

where g = grad_u f0(u*) + lam * grad_u f1(u*). This proves a valid global lower bound
on the continuous relaxation (and every integer point in the box) independent of SLSQP
stopping tolerances.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

from mensura.allocation.cost import EvaluationCostModel
from mensura.allocation.dstudy import (
    DStudyPoint,
    compute_structural_variance_floor,
    evaluate_dstudy_design,
)
from mensura.comparison.paired import compute_paired_contrast_variance
from mensura.estimators.base import EstimationResult
from mensura.power.power import mde_exact

# Exponents of (n_i, n_t, n_r, n_j) in 1 / q_f for each paired component
_VAR_EXPONENTS: dict[str, tuple[float, float, float, float]] = {
    "si": (-1.0, 0.0, 0.0, 0.0),
    "st": (0.0, -1.0, 0.0, 0.0),
    "sj": (0.0, 0.0, 0.0, -1.0),
    "sit": (-1.0, -1.0, 0.0, 0.0),
    "sij": (-1.0, 0.0, 0.0, -1.0),
    "stj": (0.0, -1.0, 0.0, -1.0),
    "sitj": (-1.0, -1.0, 0.0, -1.0),
    "run": (-1.0, -1.0, -1.0, 0.0),
    "e": (-1.0, -1.0, -1.0, -1.0),
}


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
    """Optimal bounded integer allocation with certified convex-GP dual lower bound."""

    feasible: bool
    objective: str  # "min_cost_for_mde" or "min_mde_for_budget"
    best_design: DStudyPoint | None
    optimality_gap: float | None  # 0.0 for exact exhaustive/pruned search over integer box
    n_candidates_evaluated: int
    n_feasible: int
    structural_floor_var: float
    structural_floor_mde: float
    continuous_relaxation_lower_bound: float | None = None
    lower_bound_certified_by_duality: bool = False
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
            "lower_bound_certified_by_duality": self.lower_bound_certified_by_duality,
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


def certified_convex_gp_cost_lower_bound(
    vc: dict[str, float],
    cost_model: EvaluationCostModel,
    target_var: float,
    bounds: AllocationBounds,
) -> tuple[float | None, bool]:
    """Compute a mathematically certified global lower bound on min-cost via convex log-GP duality.

    Returns (certified_lower_bound_total_cost, is_certified_by_duality).
    """
    if target_var <= 0.0:
        return None, False

    # Build positive cost posynomial terms: c_k * exp(a_k^T u)
    cost_log_c: list[float] = []
    cost_exps: list[tuple[float, float, float, float]] = []
    if cost_model.cost_per_generation > 0.0:
        cost_log_c.append(float(np.log(cost_model.n_systems * cost_model.cost_per_generation)))
        cost_exps.append((1.0, 1.0, 1.0, 0.0))
    if cost_model.cost_per_judge_call > 0.0:
        cost_log_c.append(float(np.log(cost_model.n_systems * cost_model.cost_per_judge_call)))
        cost_exps.append((1.0, 1.0, 1.0, 1.0))

    if not cost_log_c:
        return float(cost_model.fixed_cost), True

    # Build positive variance posynomial terms: 2 * sigma2_f * exp(b_f^T u)
    var_log_c: list[float] = []
    var_exps: list[tuple[float, float, float, float]] = []
    for comp, exp_vec in _VAR_EXPONENTS.items():
        s2 = float(vc.get(comp, 0.0))
        if s2 > 0.0:
            var_log_c.append(float(np.log(2.0 * s2)))
            var_exps.append(exp_vec)

    if not var_log_c:
        # Zero variance -> minimum cost is at lower box corner
        min_var_cost = cost_model.total_cost(
            n_i=bounds.min_i, n_t=bounds.min_t, n_r=bounds.min_r, n_j=bounds.min_j
        )
        return float(min_var_cost), True

    A_cost = np.asarray(cost_exps, dtype=np.float64)  # (m_c, 4)
    c_log = np.asarray(cost_log_c, dtype=np.float64)
    A_var = np.asarray(var_exps, dtype=np.float64)  # (m_v, 4)
    v_log = np.asarray(var_log_c, dtype=np.float64)
    log_target_var = float(np.log(target_var))

    lo = np.log(
        np.array([bounds.min_i, bounds.min_t, bounds.min_r, bounds.min_j], dtype=np.float64)
    )
    hi = np.log(
        np.array([bounds.max_i, bounds.max_t, bounds.max_r, bounds.max_j], dtype=np.float64)
    )

    def f0_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        z = c_log + A_cost @ u
        val = float(special.logsumexp(z))
        w = np.exp(z - val)
        return val, w @ A_cost

    def f1_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        # Constraint: f1(u) = log(V(u)) - log(target_var) <= 0
        z = v_log + A_var @ u
        lse = float(special.logsumexp(z))
        w = np.exp(z - lse)
        return lse - log_target_var, w @ A_var

    # Solve the strictly convex log-GP to obtain a high-precision primal point u*
    u0 = 0.5 * (lo + hi)
    res = optimize.minimize(
        lambda u: f0_and_grad(u)[0],
        x0=u0,
        jac=lambda u: f0_and_grad(u)[1],
        method="SLSQP",
        bounds=list(zip(lo, hi, strict=True)),
        constraints=[
            {
                "type": "ineq",
                "fun": lambda u: -f1_and_grad(u)[0],
                "jac": lambda u: -f1_and_grad(u)[1],
            }
        ],
        options={"ftol": 1e-12, "maxiter": 200},
    )
    u_star = np.clip(res.x, lo, hi)
    f0_u, g0 = f0_and_grad(u_star)
    f1_u, g1 = f1_and_grad(u_star)

    # Exact Lagrangian dual certification over lam >= 0:
    # By global convexity of f0 + lam * f1, for ANY lam >= 0:
    #   dual_lb(lam) = f0(u*) + lam * f1(u*) + sum_d min(g_d*(lo_d - u*_d), g_d*(hi_d - u*_d))
    # is a 100% mathematically certified lower bound on the optimal log variable cost f0*.
    def dual_lb(lam: float) -> float:
        g = g0 + lam * g1
        box_min = float(np.sum(np.minimum(g * (lo - u_star), g * (hi - u_star))))
        return f0_u + lam * f1_u + box_min

    # Maximize the certified dual lower bound over lam >= 0 (1D concave maximization)
    # Candidate KKT multiplier from free coordinates where lo < u* < hi
    free_mask = (u_star > lo + 1e-7) & (u_star < hi - 1e-7) & (np.abs(g1) > 1e-12)
    cand_lams = [0.0]
    if np.any(free_mask):
        ratios = -g0[free_mask] / g1[free_mask]
        cand_lams.extend([float(r) for r in ratios if r >= 0.0 and np.isfinite(r)])

    opt_lam = optimize.minimize_scalar(
        lambda lam: -dual_lb(max(0.0, float(lam))),
        bounds=(0.0, max(100.0, max(cand_lams) * 4.0 + 1.0)),
        method="bounded",
    )
    best_lam = max(0.0, float(opt_lam.x))
    best_log_lb = max(dual_lb(best_lam), *(dual_lb(c) for c in cand_lams))
    certified_total_cost = float(cost_model.fixed_cost + np.exp(best_log_lb))
    return certified_total_cost, True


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

    # Exact SE corresponding to target_mde (since mde_exact is strictly proportional to SE)
    mde_per_unit_se = mde_exact(1.0, alpha=alpha, power_target=power_target)
    target_var = (target_mde / mde_per_unit_se) ** 2
    cont_lb, certified = certified_convex_gp_cost_lower_bound(
        fit.variance_components, cost_model, target_var, bounds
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
        continuous_relaxation_lower_bound=cont_lb,
        lower_bound_certified_by_duality=certified,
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
