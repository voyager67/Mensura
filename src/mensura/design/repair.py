"""Practical design-repair cost estimation for M3-blocked variance components.

Attribution: Connected-design and optimal variance-component augmentation are
established prior art (Eccleston & Hedayat 1974; Butz 1982; Mukerjee & Huda 1988).
MENSURA implements repair planning purely as engineering infrastructure (no novelty claim).
"""

from __future__ import annotations

from dataclasses import dataclass

from mensura.allocation.cost import EvaluationCostModel
from mensura.design.diagnostics import DesignDiagnosticsReport


@dataclass(frozen=True)
class RepairPlan:
    """Minimal facet-expansion plan to make target components identifiable under M3."""

    current_dims: dict[str, int]
    repaired_dims: dict[str, int]
    initially_blocked: tuple[str, ...]
    additional_generations: int
    additional_judge_calls: int
    incremental_cost: float
    total_repaired_cost: float
    repair_cost_ratio: float
    actions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "current_dims": dict(self.current_dims),
            "repaired_dims": dict(self.repaired_dims),
            "initially_blocked": list(self.initially_blocked),
            "additional_generations": self.additional_generations,
            "additional_judge_calls": self.additional_judge_calls,
            "incremental_cost": self.incremental_cost,
            "total_repaired_cost": self.total_repaired_cost,
            "repair_cost_ratio": self.repair_cost_ratio,
            "actions": list(self.actions),
        }


def plan_minimal_identifiability_repair(
    report: DesignDiagnosticsReport,
    cost_model: EvaluationCostModel,
    *,
    target_components: tuple[str, ...] = ("si", "st", "sj", "run", "e"),
) -> RepairPlan:
    """Compute minimal facet counts (n_i, n_t, n_r, n_j) needed to unblock target_components."""
    fc = report.facet_counts
    n_s = max(int(fc.get("systems", 2)), 2)
    cur_i = max(int(fc.get("items", 1)), 1)
    cur_t = max(int(fc.get("templates", 0)), 1)
    cur_r = max(int(fc.get("runs_per_cell_max", 1)), 1)
    cur_j = max(int(fc.get("judges", 0)), 1)

    req_i, req_t, req_r, req_j = cur_i, cur_t, cur_r, cur_j
    actions: list[str] = []
    blocked = tuple(c for c in target_components if c in report.blocked_components)

    if any("i" in c for c in blocked) and req_i < 2:
        req_i = 2
        actions.append("Expand items to n_i >= 2.")
    if any("t" in c for c in blocked) and req_t < 2:
        req_t = 2
        actions.append("Add a second prompt/template rendering (n_t >= 2) crossed with systems.")
    if any("j" in c for c in blocked) and req_j < 2:
        req_j = 2
        actions.append("Add a second judge/scorer (n_j >= 2) scoring shared generated outputs.")
    if "run" in blocked:
        if req_r < 2:
            req_r = 2
            actions.append("Collect >= 2 stochastic generation runs per (s, i, t) cell (n_r >= 2).")
        if req_j < 2:
            req_j = 2
            actions.append(
                "Score each generated output with >= 2 judges (n_j >= 2) to separate `run` from `e`."
            )
    if "sitj" in blocked and req_r < 2:
        req_r = 2
        actions.append("Collect >= 2 runs per cell (n_r >= 2) to separate `sitj` from `e`.")

    cur_gens = n_s * cur_i * cur_t * cur_r
    cur_jcalls = cur_gens * cur_j
    rep_gens = n_s * req_i * req_t * req_r
    rep_jcalls = rep_gens * req_j

    add_gens = max(0, rep_gens - cur_gens)
    add_jcalls = max(0, rep_jcalls - cur_jcalls)

    # Use cost_model with matched n_systems
    cm = EvaluationCostModel(
        cost_per_generation=cost_model.cost_per_generation,
        cost_per_judge_call=cost_model.cost_per_judge_call,
        fixed_cost=cost_model.fixed_cost,
        n_systems=n_s,
        currency=cost_model.currency,
    )
    cur_cost = cm.total_cost(n_i=cur_i, n_t=cur_t, n_r=cur_r, n_j=cur_j)
    rep_cost = cm.total_cost(n_i=req_i, n_t=req_t, n_r=req_r, n_j=req_j)
    inc_cost = max(0.0, rep_cost - cur_cost)
    ratio = (rep_cost / cur_cost) if cur_cost > 1e-12 else 1.0

    return RepairPlan(
        current_dims={"n_s": n_s, "n_i": cur_i, "n_t": cur_t, "n_r": cur_r, "n_j": cur_j},
        repaired_dims={"n_s": n_s, "n_i": req_i, "n_t": req_t, "n_r": req_r, "n_j": req_j},
        initially_blocked=blocked,
        additional_generations=add_gens,
        additional_judge_calls=add_jcalls,
        incremental_cost=float(inc_cost),
        total_repaired_cost=float(rep_cost),
        repair_cost_ratio=float(ratio),
        actions=tuple(actions),
    )
