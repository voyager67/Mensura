"""Statistical & Monte Carlo validation tests for M6 Allocation, PPI overlap, and Sequential CS."""

from __future__ import annotations

import unittest

import numpy as np

from mensura.allocation import (
    AllocationBounds,
    EvaluationCostModel,
    optimize_allocation_for_budget,
    optimize_allocation_for_mde,
)
from mensura.core.config import make_rng
from mensura.core.errors import ValidationGateError
from mensura.estimators import fit_balanced_mom
from mensura.ppi import estimate_ppi_subset_mean
from mensura.sequential import SequentialAssumptions, compute_independent_block_cs
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestM6AllocationPPISequential(unittest.TestCase):
    def test_integer_allocation_optimality_and_structural_floor_infeasibility(self) -> None:
        # Include judge interaction sigma2_sj = 0.25 so n_j=1 creates a large irreducible floor
        true_vc = {"si": 0.20, "sj": 0.25, "run": 0.15, "e": 0.10}
        recs = simulate_crossed_dataset(
            seed=12, n_s=2, n_i=16, n_t=1, n_r=2, n_j=3, true_vc=true_vc
        )
        fit = fit_balanced_mom(recs, components=["si", "sj", "run", "e"])
        cost_model = EvaluationCostModel(cost_per_generation=0.05, cost_per_judge_call=0.02)

        # Cap max_j=1 and ask for tiny MDE -> must report structural floor infeasibility!
        infeas = optimize_allocation_for_mde(
            fit,
            cost_model,
            target_mde=0.10,
            bounds=AllocationBounds(
                min_i=10, max_i=200, step_i=10, min_t=1, max_t=1, min_r=1, max_r=2, min_j=1, max_j=1
            ),
        )
        self.assertFalse(infeas.feasible)
        self.assertIsNotNone(infeas.infeasibility_reason)
        self.assertIn("structural variance floor", infeas.infeasibility_reason or "")

        # Allow multiple judges -> feasible with exact optimality_gap == 0.0
        feas = optimize_allocation_for_mde(
            fit,
            cost_model,
            target_mde=1.20,
            bounds=AllocationBounds(
                min_i=10, max_i=60, step_i=10, min_t=1, max_t=1, min_r=1, max_r=3, min_j=1, max_j=4
            ),
        )
        self.assertTrue(feas.feasible)
        self.assertEqual(feas.optimality_gap, 0.0)
        assert feas.best_design is not None
        self.assertLessEqual(feas.best_design.mde_exact, 1.20)

        bud = optimize_allocation_for_budget(
            fit,
            cost_model,
            max_budget=25.0,
            bounds=AllocationBounds(
                min_i=10, max_i=60, step_i=10, min_t=1, max_t=1, min_r=1, max_r=3, min_j=1, max_j=4
            ),
        )
        self.assertTrue(bud.feasible)
        assert bud.best_design is not None
        self.assertLessEqual(bud.best_design.total_cost, 25.0)

    def test_ppi_overlap_covariance_matches_monte_carlo(self) -> None:
        # Verify exact overlap covariance variance formula against 5000 Monte Carlo replicates
        rng = make_rng(777)
        n_g, n_u = 40, 200
        lam = 0.8
        n_mc = 5000
        thetas = np.zeros(n_mc, dtype=np.float64)
        se_hats = np.zeros(n_mc, dtype=np.float64)
        overlap_covs = np.zeros(n_mc, dtype=np.float64)

        for k in range(n_mc):
            # Correlated (y, f) with corr ~ 0.85
            f_all = rng.normal(0.0, 1.0, size=n_g + n_u)
            y_all = 0.85 * f_all + rng.normal(0.0, np.sqrt(1.0 - 0.85**2), size=n_g + n_u)
            res = estimate_ppi_subset_mean(y_all[:n_g], f_all[:n_g], f_all[n_g:], lam=lam)
            thetas[k] = res.theta_hat
            se_hats[k] = res.se
            overlap_covs[k] = res.overlap_covariance

        mc_var = float(np.var(thetas, ddof=1))
        mean_est_var = float(np.mean(se_hats**2))
        self.assertLess(abs(mc_var - mean_est_var) / mc_var, 0.08)
        # Overlap covariance must be strictly negative when Cov(y, f) > 0
        self.assertLess(float(np.mean(overlap_covs)), 0.0)

    def test_sequential_cs_blocks_invalid_assumptions_and_maintains_coverage(self) -> None:
        rng = make_rng(505)
        with self.assertRaises(ValidationGateError):
            compute_independent_block_cs(
                np.array([0.1, 0.2]),
                assumptions=SequentialAssumptions(
                    independent_block_units=False,
                    fixed_non_adaptive_facets=True,
                    known_bounded_range=(-1.0, 1.0),
                ),
            )

        # Check time-uniform coverage across 400 independent trajectories of length 50
        n_traj = 400
        covered = 0
        assump = SequentialAssumptions(
            independent_block_units=True,
            fixed_non_adaptive_facets=True,
            known_bounded_range=(0.0, 1.0),
        )
        for _ in range(n_traj):
            xs = rng.binomial(1, 0.5, size=50).astype(np.float64)
            steps = compute_independent_block_cs(xs, assumptions=assump, alpha=0.05)
            if all(s.lower <= 0.5 <= s.upper for s in steps):
                covered += 1
        # Time-uniform coverage should be >= 95%
        self.assertGreaterEqual(covered / float(n_traj), 0.94)


if __name__ == "__main__":
    unittest.main()
