"""Property-based mathematical invariant tests for MENSURA (M4, M5, M6)."""

from __future__ import annotations

import unittest

import numpy as np

from mensura.comparison import compute_paired_contrast_variance
from mensura.comparison.metrics import compute_paired_win_rate
from mensura.core._pydantic import model_to_dict
from mensura.core.config import make_rng
from mensura.estimators import fit_balanced_mom, fit_crossed_reml
from mensura.power import mde_exact
from mensura.ppi import estimate_ppi_subset_mean
from mensura.schema import ScoreRecord
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestMathematicalInvariants(unittest.TestCase):
    def test_variance_scale_equivariance_and_shift_invariance(self) -> None:
        recs = simulate_crossed_dataset(seed=71, n_s=2, n_i=14, n_t=1, n_r=2, n_j=2)
        comps = ["i", "si", "run", "e"]
        base_mom = fit_balanced_mom(recs, components=comps)
        base_reml = fit_crossed_reml(recs, components=comps)

        scale = 3.5
        shift = -12.0
        transformed = []
        for r in recs:
            d = model_to_dict(r)
            d["score"] = scale * float(r.score) + shift
            transformed.append(ScoreRecord(**d))

        tr_mom = fit_balanced_mom(transformed, components=comps)
        tr_reml = fit_crossed_reml(transformed, components=comps)

        for c in comps:
            self.assertAlmostEqual(
                tr_mom.variance_components[c],
                (scale**2) * base_mom.variance_components[c],
                places=5,
            )
            self.assertAlmostEqual(
                tr_reml.variance_components[c],
                (scale**2) * base_reml.variance_components[c],
                places=3,
            )

    def test_row_permutation_invariance(self) -> None:
        recs = simulate_crossed_dataset(seed=72, n_s=2, n_i=12, n_t=1, n_r=2, n_j=2)
        rng = make_rng(999)
        perm_idx = rng.permutation(len(recs))
        shuffled = [recs[int(i)] for i in perm_idx]

        comps = ["i", "si", "run", "e"]
        r1 = fit_crossed_reml(recs, components=comps)
        r2 = fit_crossed_reml(shuffled, components=comps)
        for c in comps:
            self.assertAlmostEqual(r1.variance_components[c], r2.variance_components[c], places=6)

    def test_mde_monotonicity_in_sample_counts(self) -> None:
        vc = {"si": 0.2, "st": 0.1, "sj": 0.1, "run": 0.15, "e": 0.1}
        v_base, _ = compute_paired_contrast_variance(vc, n_i=20, n_t=2, n_r=2, n_j=2)
        m_base = mde_exact(float(np.sqrt(v_base)))
        for kwargs in (
            {"n_i": 40, "n_t": 2, "n_r": 2, "n_j": 2},
            {"n_i": 20, "n_t": 4, "n_r": 2, "n_j": 2},
            {"n_i": 20, "n_t": 2, "n_r": 4, "n_j": 2},
            {"n_i": 20, "n_t": 2, "n_r": 2, "n_j": 4},
        ):
            v_new, _ = compute_paired_contrast_variance(vc, **kwargs)
            self.assertLess(mde_exact(float(np.sqrt(v_new))), m_base)

    def test_ppi_optimal_lambda_never_exceeds_naive_variance(self) -> None:
        rng = make_rng(1234)
        for corr in (0.0, 0.4, 0.85, -0.6):
            f_all = rng.normal(0.0, 1.0, size=300)
            y_all = corr * f_all + rng.normal(0.0, np.sqrt(max(1.0 - corr**2, 1e-6)), size=300)
            res = estimate_ppi_subset_mean(y_all[:50], f_all[:50], f_all[50:], lam=None)
            self.assertLessEqual(res.se, res.naive_gold_se + 1e-6)

    def test_paired_win_rate_antisymmetry(self) -> None:
        recs = simulate_crossed_dataset(seed=73, n_s=2, n_i=15, n_t=1, n_r=2, n_j=2)
        ab = compute_paired_win_rate(recs, "sys_1", "sys_0")
        ba = compute_paired_win_rate(recs, "sys_0", "sys_1")
        self.assertAlmostEqual(ab.win_rate_a, ba.win_rate_b, places=10)
        self.assertAlmostEqual(ab.mean_item_diff, -ba.mean_item_diff, places=10)
        self.assertAlmostEqual(ab.win_rate_a + ab.win_rate_b + ab.tie_rate, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
