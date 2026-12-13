"""Numerical verification tests for M4: production REML finite-difference gradients, 21-pt GH quadrature, bootstrap withholding."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import special

from mensura.core.config import make_rng
from mensura.design import build_design_structure
from mensura.estimators import fit_balanced_mom, marginalize_logit_mean, run_parametric_bootstrap
from mensura.estimators.reml import evaluate_reml_objective_and_grad
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestM4NumericalChecks(unittest.TestCase):
    def test_reml_analytical_gradient_matches_central_finite_differences(self) -> None:
        # Directly exercises the production `evaluate_reml_objective_and_grad` function in reml.py!
        recs = simulate_crossed_dataset(seed=601, n_s=2, n_i=12, n_t=1, n_r=2, n_j=2)
        structure = build_design_structure(recs)
        y = np.array([float(r.score) for r in recs], dtype=np.float64)
        X = structure.fixed_X
        comps = ["i", "si", "run"]
        Z_list = [structure.incidence[c].toarray() for c in comps]
        K_list = [Z @ Z.T for Z in Z_list]

        gamma0 = np.array([1.5, 0.8, 0.6], dtype=np.float64)
        _, analytic_grad, _, _ = evaluate_reml_objective_and_grad(gamma0, y, X, Z_list, K_list)
        eps = 1e-6
        fd_grad = np.zeros_like(gamma0)
        for k in range(len(gamma0)):
            gp = gamma0.copy()
            gm = gamma0.copy()
            gp[k] += eps
            gm[k] -= eps
            fp = evaluate_reml_objective_and_grad(gp, y, X, Z_list, K_list)[0]
            fm = evaluate_reml_objective_and_grad(gm, y, X, Z_list, K_list)[0]
            fd_grad[k] = (fp - fm) / (2.0 * eps)

        rel_err = np.max(np.abs(analytic_grad - fd_grad) / np.maximum(np.abs(fd_grad), 1.0))
        self.assertLess(float(rel_err), 1e-6, f"Analytic {analytic_grad} vs FD {fd_grad}")

    def test_21pt_gauss_hermite_matches_61pt_and_monte_carlo(self) -> None:
        rng = make_rng(602)
        nodes61, weights61 = np.polynomial.hermite.hermgauss(61)
        for beta_s in (-1.2, 0.0, 0.9):
            for total_var in (0.0, 0.25, 1.0, 4.0):
                gh21 = marginalize_logit_mean(beta_s, total_var)
                if total_var == 0.0:
                    gh61 = float(special.expit(beta_s))
                else:
                    sd = np.sqrt(total_var)
                    gh61 = float(
                        np.sum(weights61 * special.expit(beta_s + np.sqrt(2.0) * sd * nodes61))
                        / np.sqrt(np.pi)
                    )
                self.assertAlmostEqual(gh21, gh61, places=5)

                if total_var > 0.0:
                    mc = float(
                        np.mean(
                            special.expit(beta_s + rng.normal(0.0, np.sqrt(total_var), size=100000))
                        )
                    )
                    self.assertAlmostEqual(gh21, mc, places=2)

    def test_bootstrap_withholds_intervals_when_threshold_unmet(self) -> None:
        recs = simulate_crossed_dataset(seed=603, n_s=2, n_i=8, n_t=1, n_r=2, n_j=2)
        fit = fit_balanced_mom(recs, components=["i", "si", "run", "e"])
        boot_small = run_parametric_bootstrap(
            recs, fit, n_replicates=5, seed=10, min_success_rate=0.90
        )
        self.assertTrue(boot_small.intervals_withheld)
        self.assertIsNone(boot_small.contrast_ci)
        self.assertIsNone(boot_small.variance_component_ci)


if __name__ == "__main__":
    unittest.main()
