"""Regression tests for adversarial edge cases, archive traversal security, and continuous lower bounds."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from mensura.adapters import load_inspect_log
from mensura.allocation import AllocationBounds, EvaluationCostModel, optimize_allocation_for_mde
from mensura.comparison import compare_systems_paired
from mensura.core.errors import AdapterError
from mensura.design import diagnose_design
from mensura.estimators import fit_balanced_mom, fit_binary_glmm, fit_crossed_reml
from mensura.schema import OutcomeType, ScoreRecord
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestEdgeCasesAndSecurity(unittest.TestCase):
    def test_inspect_zip_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "evil.eval"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.json", '{"bad": true}')
            with self.assertRaises(AdapterError):
                load_inspect_log(bad_zip, system_id="s0", benchmark_id="b0")

    def test_constant_scores_and_single_system_and_flat_lmeval_do_not_crash(self) -> None:
        const_recs = [
            ScoreRecord(
                benchmark_id="b",
                metric_name="m",
                system_id=f"s{s}",
                item_id=f"i{i}",
                template_id="t0",
                run_id=f"r{r}",
                judge_id=f"j{j}",
                score=1.0,
                outcome_type=OutcomeType.CONTINUOUS,
            )
            for s in range(2)
            for i in range(6)
            for r in range(2)
            for j in range(2)
        ]
        mom = fit_balanced_mom(const_recs, components=["i", "si", "run", "e"])
        reml = fit_crossed_reml(const_recs, components=["i", "si", "run", "e"])
        self.assertTrue(mom.converged)
        self.assertTrue(reml.converged)

        flat_recs = [
            ScoreRecord(
                benchmark_id="b",
                metric_name="m",
                system_id=f"s{s}",
                item_id=f"i{i}",
                score=float((i + s) % 2),
                outcome_type=OutcomeType.CONTINUOUS,
            )
            for s in range(2)
            for i in range(10)
        ]
        _, diag = diagnose_design(flat_recs)
        fit_flat = fit_crossed_reml(flat_recs)
        comp_flat = compare_systems_paired(fit_flat, "s1", "s0")
        self.assertIn("i", diag.estimable_components)
        self.assertGreater(comp_flat.se_rho0, 0.0)

        bin_ones = [
            ScoreRecord(
                benchmark_id="b",
                metric_name="m",
                system_id=f"s{s}",
                item_id=f"i{i}",
                run_id=f"r{r}",
                score=1.0,
                outcome_type=OutcomeType.BINARY,
            )
            for s in range(2)
            for i in range(6)
            for r in range(2)
        ]
        res_bin = fit_binary_glmm(bin_ones, components=["i", "si"])
        assert res_bin.marginal_system_means is not None
        self.assertGreater(res_bin.marginal_system_means["s0"], 0.99)

    def test_continuous_relaxation_lower_bound_le_integer_optimum(self) -> None:
        recs = simulate_crossed_dataset(seed=808, n_s=2, n_i=16, n_t=1, n_r=2, n_j=2)
        fit = fit_balanced_mom(recs, components=["i", "si", "run", "e"])
        cm = EvaluationCostModel(cost_per_generation=0.05, cost_per_judge_call=0.02)
        res = optimize_allocation_for_mde(
            fit,
            cm,
            target_mde=0.70,
            bounds=AllocationBounds(
                min_i=10, max_i=120, step_i=10, min_t=1, max_t=1, min_r=1, max_r=3, min_j=1, max_j=3
            ),
        )
        self.assertTrue(res.feasible)
        assert res.best_design is not None
        self.assertTrue(res.lower_bound_certified_by_duality)
        self.assertIsNotNone(res.continuous_relaxation_lower_bound)
        assert res.continuous_relaxation_lower_bound is not None
        self.assertGreater(res.continuous_relaxation_lower_bound, 0.0)
        self.assertLessEqual(
            res.continuous_relaxation_lower_bound, res.best_design.total_cost + 1e-6
        )


if __name__ == "__main__":
    unittest.main()
