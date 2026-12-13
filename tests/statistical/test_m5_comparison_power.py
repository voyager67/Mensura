"""Statistical & Monte Carlo verification tests for M5 Comparison, Power, MDE, and P_correct_sign."""

from __future__ import annotations

import unittest

import numpy as np

from mensura.comparison import (
    compare_systems_paired,
    compute_g_and_phi_coefficients,
    compute_paired_contrast_variance,
    estimate_empirical_item_correlation,
)
from mensura.core.config import make_rng
from mensura.estimators import fit_balanced_mom
from mensura.power import (
    mde_approx,
    mde_exact,
    summarize_power,
    two_sided_power,
)
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestM5ComparisonAndPower(unittest.TestCase):
    def test_m0_paired_variance_formula_matches_monte_carlo(self) -> None:
        # Numerically validate M0's 9-component balanced paired-variance formula against 4000 MC draws!
        true_vc = {
            "si": 0.20,
            "st": 0.15,
            "sj": 0.10,
            "sit": 0.12,
            "sij": 0.08,
            "stj": 0.06,
            "sitj": 0.05,
            "run": 0.18,
            "e": 0.25,
        }
        n_i, n_t, n_r, n_j = 8, 3, 2, 2
        analytic_var, _ = compute_paired_contrast_variance(
            true_vc, n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j
        )

        # Direct Monte Carlo of Delta_hat = mean(y[1,...]) - mean(y[0,...]) across 4000 draws
        rng = make_rng(2026)
        n_mc = 4000
        deltas = np.zeros(n_mc, dtype=np.float64)
        for k in range(n_mc):
            # Main effects (i, t, j, it, ij, tj, itj) cancel identically in paired contrast!
            # Only the 9 system-specific/nested/residual components contribute:
            d = 0.0
            d += np.mean(rng.normal(0, np.sqrt(true_vc["si"]), size=n_i)) - np.mean(
                rng.normal(0, np.sqrt(true_vc["si"]), size=n_i)
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["st"]), size=n_t)) - np.mean(
                rng.normal(0, np.sqrt(true_vc["st"]), size=n_t)
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["sj"]), size=n_j)) - np.mean(
                rng.normal(0, np.sqrt(true_vc["sj"]), size=n_j)
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["sit"]), size=(n_i, n_t))) - np.mean(
                rng.normal(0, np.sqrt(true_vc["sit"]), size=(n_i, n_t))
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["sij"]), size=(n_i, n_j))) - np.mean(
                rng.normal(0, np.sqrt(true_vc["sij"]), size=(n_i, n_j))
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["stj"]), size=(n_t, n_j))) - np.mean(
                rng.normal(0, np.sqrt(true_vc["stj"]), size=(n_t, n_j))
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["sitj"]), size=(n_i, n_t, n_j))) - np.mean(
                rng.normal(0, np.sqrt(true_vc["sitj"]), size=(n_i, n_t, n_j))
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["run"]), size=(n_i, n_t, n_r))) - np.mean(
                rng.normal(0, np.sqrt(true_vc["run"]), size=(n_i, n_t, n_r))
            )
            d += np.mean(rng.normal(0, np.sqrt(true_vc["e"]), size=(n_i, n_t, n_r, n_j))) - np.mean(
                rng.normal(0, np.sqrt(true_vc["e"]), size=(n_i, n_t, n_r, n_j))
            )
            deltas[k] = d

        mc_var = float(np.var(deltas, ddof=1))
        rel_diff = abs(mc_var - analytic_var) / analytic_var
        self.assertLess(rel_diff, 0.06, f"MC var {mc_var:.5f} vs analytic {analytic_var:.5f}")

    def test_power_mde_and_p_correct_sign_against_monte_carlo(self) -> None:
        se = 0.12
        alpha = 0.05
        target_power = 0.80

        m_approx = mde_approx(se, alpha=alpha, power_target=target_power)
        m_exact = mde_exact(se, alpha=alpha, power_target=target_power)
        self.assertAlmostEqual(two_sided_power(m_exact, se, alpha=alpha), target_power, places=10)
        # Exact MDE is slightly <= approx MDE because two-sided lower tail adds tiny probability
        self.assertLessEqual(m_exact, m_approx + 1e-12)

        # Verify power and P_correct_sign against 50,000 normal draws at delta = 0.25
        delta = 0.25
        rng = make_rng(314)
        draws = rng.normal(delta, se, size=50000)
        z_crit = 1.959963984540054
        mc_power = float(np.mean(np.abs(draws / se) > z_crit))
        mc_pcs = float(np.mean(draws > 0.0))

        summary = summarize_power(se, alpha=alpha, power_target=target_power, delta=delta)
        assert summary.power_at_delta is not None
        assert summary.p_correct_sign_at_delta is not None
        self.assertAlmostEqual(summary.power_at_delta, mc_power, places=2)
        self.assertAlmostEqual(summary.p_correct_sign_at_delta, mc_pcs, places=2)
        # Power and P_correct_sign must be distinct quantities!
        self.assertNotAlmostEqual(summary.power_at_delta, summary.p_correct_sign_at_delta, places=2)

    def test_paired_comparison_end_to_end_and_g_phi(self) -> None:
        true_vc = {"i": 0.40, "si": 0.20, "run": 0.15, "e": 0.10}
        recs = simulate_crossed_dataset(
            seed=42, n_s=2, n_i=20, n_t=1, n_r=2, n_j=2, fixed_means=(0.2, 0.7), true_vc=true_vc
        )
        fit = fit_balanced_mom(recs, components=["i", "si", "run", "e"])
        comp = compare_systems_paired(fit, "sys_1", "sys_0")
        self.assertGreater(comp.delta_hat, 0.0)
        self.assertIn("rho=+0.50", comp.rho_sensitivity_se)
        self.assertLess(comp.rho_sensitivity_se["rho=+0.50"], comp.rho_sensitivity_se["rho=+0.00"])

        corr = estimate_empirical_item_correlation(recs, "sys_0", "sys_1")
        self.assertIsNotNone(corr)

        g_phi = compute_g_and_phi_coefficients(
            system_effect_var=0.25,
            variance_components=fit.variance_components,
            n_i=20,
            n_r=2,
            n_j=2,
        )
        self.assertGreater(g_phi["g_coefficient"], g_phi["phi_coefficient"])


if __name__ == "__main__":
    unittest.main()
