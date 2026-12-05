"""Numerical verification tests for M4: REML finite-difference gradients, 21-pt GH quadrature, bootstrap withholding."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import linalg, special

from mensura.core.config import make_rng
from mensura.design import build_design_structure
from mensura.estimators import fit_balanced_mom, marginalize_logit_mean, run_parametric_bootstrap
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestM4NumericalChecks(unittest.TestCase):
    def test_reml_analytical_gradient_matches_central_finite_differences(self) -> None:
        # Independently evaluate -2 * l_REML(gamma) and its analytical gradient from reml.py formula
        recs = simulate_crossed_dataset(seed=601, n_s=2, n_i=12, n_t=1, n_r=2, n_j=2)
        structure = build_design_structure(recs)
        y = np.array([float(r.score) for r in recs], dtype=np.float64)
        X = structure.fixed_X
        n, p = X.shape
        comps = ["i", "si", "run"]
        Z_list = [structure.incidence[c].toarray() for c in comps]
        K_list = [Z @ Z.T for Z in Z_list]
        eye_n = np.eye(n, dtype=np.float64)

        def eval_obj_and_grad(gamma: np.ndarray) -> tuple[float, np.ndarray]:
            H = eye_n.copy()
            for g_k, K_k in zip(gamma, K_list):
                H += g_k * K_k
            cho_H = linalg.cho_factor(H, lower=True, check_finite=False)
            logdet_H = 2.0 * float(np.sum(np.log(np.diag(cho_H[0]))))
            H_inv_X = linalg.cho_solve(cho_H, X, check_finite=False)
            H_inv_y = linalg.cho_solve(cho_H, y, check_finite=False)
            Xt_Hinv_X = X.T @ H_inv_X
            cho_Xt = linalg.cho_factor(Xt_Hinv_X, lower=True, check_finite=False)
            logdet_Xt = 2.0 * float(np.sum(np.log(np.diag(cho_Xt[0]))))
            beta = linalg.cho_solve(cho_Xt, X.T @ H_inv_y, check_finite=False)
            r = y - X @ beta
            H_inv_r = H_inv_y - H_inv_X @ beta
            sigma2_e = float(r @ H_inv_r) / float(n - p)
            neg2 = logdet_H + logdet_Xt + float(n - p) * (1.0 + np.log(2.0 * np.pi * sigma2_e))

            grad = np.zeros(len(comps), dtype=np.float64)
            for idx, Z_k in enumerate(Z_list):
                H_inv_Zk = linalg.cho_solve(cho_H, Z_k, check_finite=False)
                tr_Hinv_K = float(np.sum(Z_k * H_inv_Zk))
                Xt_Hinv_Zk = H_inv_X.T @ Z_k
                W_k = linalg.cho_solve(cho_Xt, Xt_Hinv_Zk, check_finite=False)
                tr_PH_K = tr_Hinv_K - float(np.sum(Xt_Hinv_Zk * W_k))
                z_hr = Z_k.T @ H_inv_r
                grad[idx] = tr_PH_K - float(z_hr @ z_hr) / sigma2_e
            return neg2, grad

        gamma0 = np.array([1.5, 0.8, 0.6], dtype=np.float64)
        _, analytic_grad = eval_obj_and_grad(gamma0)
        eps = 1e-6
        fd_grad = np.zeros_like(gamma0)
        for k in range(len(gamma0)):
            gp = gamma0.copy()
            gm = gamma0.copy()
            gp[k] += eps
            gm[k] -= eps
            fd_grad[k] = (eval_obj_and_grad(gp)[0] - eval_obj_and_grad(gm)[0]) / (2.0 * eps)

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
                    gh61 = float(np.sum(weights61 * special.expit(beta_s + np.sqrt(2.0) * sd * nodes61)) / np.sqrt(np.pi))
                self.assertAlmostEqual(gh21, gh61, places=5)

                if total_var > 0.0:
                    mc = float(np.mean(special.expit(beta_s + rng.normal(0.0, np.sqrt(total_var), size=100000))))
                    self.assertAlmostEqual(gh21, mc, places=2)

    def test_bootstrap_withholds_intervals_when_threshold_unmet(self) -> None:
        recs = simulate_crossed_dataset(seed=603, n_s=2, n_i=8, n_t=1, n_r=2, n_j=2)
        fit = fit_balanced_mom(recs, components=["i", "si", "run", "e"])
        # Request fewer than 10 replicates -> withholding trigger fires cleanly
        boot_small = run_parametric_bootstrap(recs, fit, n_replicates=5, seed=10, min_success_rate=0.90)
        self.assertTrue(boot_small.intervals_withheld)
        self.assertIsNone(boot_small.contrast_ci)
        self.assertIsNone(boot_small.variance_component_ci)


if __name__ == "__main__":
    unittest.main()
