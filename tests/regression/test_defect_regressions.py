"""Regression tests locking in repaired M4 defects and design-repair invariants."""

from __future__ import annotations

import unittest

from mensura.allocation.cost import EvaluationCostModel
from mensura.design import diagnose_design
from mensura.design.repair import plan_minimal_identifiability_repair
from mensura.estimators import fit_binary_glmm
from mensura.schema import OutcomeType
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestRegressions(unittest.TestCase):
    def test_binary_glmm_never_adds_pi_squared_over_3_to_marginal_scale(self) -> None:
        # Marginal probability means must strictly lie in (0, 1) and no `e` component is fabricated
        recs = simulate_crossed_dataset(
            seed=404,
            n_s=2,
            n_i=18,
            n_t=1,
            n_r=2,
            n_j=1,
            fixed_means=(-0.5, 0.5),
            true_vc={"i": 0.3, "si": 0.2},
            outcome_type=OutcomeType.BINARY,
        )
        res = fit_binary_glmm(recs, components=["i", "si"])
        self.assertNotIn("e", res.variance_components)
        assert res.marginal_system_means is not None
        for prob in res.marginal_system_means.values():
            self.assertGreater(prob, 0.0)
            self.assertLess(prob, 1.0)

    def test_design_repair_cost_ratio_is_unity_when_already_identifiable(self) -> None:
        recs = simulate_crossed_dataset(seed=405, n_s=2, n_i=10, n_t=2, n_r=2, n_j=2)
        _, diag = diagnose_design(recs)
        cm = EvaluationCostModel(cost_per_generation=0.04, cost_per_judge_call=0.01)
        plan = plan_minimal_identifiability_repair(
            diag, cm, target_components=("si", "st", "sj", "run", "e")
        )
        self.assertEqual(plan.initially_blocked, ())
        self.assertEqual(plan.incremental_cost, 0.0)
        self.assertAlmostEqual(plan.repair_cost_ratio, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
