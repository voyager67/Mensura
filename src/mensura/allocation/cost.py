"""Explicit evaluation cost model for D-study and budget-constrained allocation (M6)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationCostModel:
    """Linear-multiplicative cost model over (n_s, n_i, n_t, n_r, n_j).

    Total cost = fixed_cost + n_s * n_i * n_t * n_r * (cost_per_generation + n_j * cost_per_judge_call).
    """

    cost_per_generation: float
    cost_per_judge_call: float
    fixed_cost: float = 0.0
    n_systems: int = 2
    currency: str = "USD"

    def __post_init__(self) -> None:
        if (
            self.cost_per_generation < 0.0
            or self.cost_per_judge_call < 0.0
            or self.fixed_cost < 0.0
        ):
            raise ValueError("All cost parameters must be non-negative.")
        if self.n_systems < 1:
            raise ValueError("n_systems must be >= 1.")

    def total_cost(self, *, n_i: int, n_t: int, n_r: int, n_j: int) -> float:
        n_gens = self.n_systems * n_i * n_t * n_r
        return float(
            self.fixed_cost + n_gens * (self.cost_per_generation + n_j * self.cost_per_judge_call)
        )
