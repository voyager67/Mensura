"""Unit tests for M3 Design Diagnostics & Identifiability Gate."""

from __future__ import annotations

import unittest

from mensura.core.errors import DesignIdentifiabilityError, FeatureUnavailableError
from mensura.design import ALL_VARIANCE_COMPONENTS, diagnose_design, run_design_gate
from mensura.schema.records import OutcomeType, ScoreRecord


def _make_full_balanced(
    n_s: int = 2,
    n_i: int = 4,
    n_t: int = 2,
    n_r: int = 2,
    n_j: int = 2,
    outcome_type: OutcomeType = OutcomeType.CONTINUOUS,
) -> list[ScoreRecord]:
    recs: list[ScoreRecord] = []
    for s in range(n_s):
        for i in range(n_i):
            for t in range(n_t):
                for r in range(n_r):
                    for j in range(n_j):
                        recs.append(
                            ScoreRecord(
                                benchmark_id="b1",
                                metric_name="m1",
                                system_id=f"s{s}",
                                item_id=f"i{i}",
                                template_id=f"t{t}" if n_t > 0 else None,
                                run_id=f"r{r}" if n_r > 0 else None,
                                judge_id=f"j{j}" if n_j > 0 else None,
                                score=1.0 if outcome_type == OutcomeType.ORDINAL else 0.5,
                                outcome_type=outcome_type,
                                ordinal_levels=5 if outcome_type == OutcomeType.ORDINAL else None,
                            )
                        )
    return recs


class TestM3DesignDiagnostics(unittest.TestCase):
    def test_full_crossed_balanced_identifies_all_16_components(self) -> None:
        recs = _make_full_balanced(n_s=2, n_i=4, n_t=2, n_r=2, n_j=2)
        structure, report = diagnose_design(recs)
        self.assertTrue(structure.is_balanced)
        self.assertEqual(report.blocked_components, ())
        self.assertEqual(set(report.estimable_components), set(ALL_VARIANCE_COMPONENTS))
        self.assertEqual(report.gram_rank, len(ALL_VARIANCE_COMPONENTS))
        self.assertEqual(report.structural_floors, ())

    def test_single_judge_blocks_judge_components_and_run_confounded_with_e(self) -> None:
        # With n_j=1, judge components are structurally unidentifiable AND run is collinear with e!
        recs = _make_full_balanced(n_s=2, n_i=4, n_t=2, n_r=2, n_j=1)
        _, report = diagnose_design(recs)
        self.assertIn("sj", report.blocked_components)
        self.assertIn("run", report.blocked_components)
        self.assertIn("e", report.estimable_components)
        self.assertTrue(any("Single-judge" in f for f in report.structural_floors))
        with self.assertRaises(DesignIdentifiabilityError):
            run_design_gate(recs, requested_components=["si", "run", "e"])

    def test_single_run_confounds_sitj_with_e(self) -> None:
        recs = _make_full_balanced(n_s=2, n_i=4, n_t=2, n_r=1, n_j=2)
        _, report = diagnose_design(recs)
        self.assertIn("run", report.blocked_components)
        self.assertIn("sitj", report.blocked_components)
        self.assertIn("si", report.estimable_components)
        self.assertIn("sj", report.estimable_components)

    def test_unbalanced_design_rejected_when_balanced_required(self) -> None:
        recs = _make_full_balanced(n_s=2, n_i=4, n_t=2, n_r=2, n_j=2)[:-1]
        _, report = diagnose_design(recs)
        self.assertFalse(report.is_balanced)
        with self.assertRaises(DesignIdentifiabilityError):
            run_design_gate(recs, require_balanced=True)

    def test_disconnected_systems_flagged(self) -> None:
        # s0 evaluated only on i0,i1; s1 evaluated only on i2,i3
        recs = [
            ScoreRecord(benchmark_id="b", metric_name="m", system_id="s0", item_id="i0", score=0.5),
            ScoreRecord(benchmark_id="b", metric_name="m", system_id="s0", item_id="i1", score=0.6),
            ScoreRecord(benchmark_id="b", metric_name="m", system_id="s1", item_id="i2", score=0.7),
            ScoreRecord(benchmark_id="b", metric_name="m", system_id="s1", item_id="i3", score=0.8),
        ]
        _, report = diagnose_design(recs)
        self.assertEqual(report.connected_components["s-i"], 2)
        self.assertTrue(any("Disconnected" in w for w in report.warnings))

    def test_ordinal_blocked_as_unavailable(self) -> None:
        recs = _make_full_balanced(
            n_s=2, n_i=3, n_t=1, n_r=1, n_j=1, outcome_type=OutcomeType.ORDINAL
        )
        with self.assertRaises(FeatureUnavailableError):
            run_design_gate(recs)


if __name__ == "__main__":
    unittest.main()
