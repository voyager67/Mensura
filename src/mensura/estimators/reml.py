"""Exact Crossed Random-Effects Restricted Maximum Likelihood (REML) estimator.

Replaces the rejected M4 `statsmodels.MixedLM` draft.
Directly optimizes the exact profiled REML log-likelihood (Patterson & Thompson 1971)
with analytical gradients for arbitrary crossed and nested linear mixed models:

    y = X beta + sum_{k=1}^K Z_k u_k + e,   u_k ~ N(0, sigma_k^2 I),   e ~ N(0, sigma_e^2 I)
    H(gamma) = I + sum_k gamma_k Z_k Z_k^T,  gamma_k = sigma_k^2 / sigma_e^2 >= 0

Exposes `evaluate_reml_objective_and_grad` directly so numerical finite-difference
tests exercise the exact production objective and gradient implementation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import linalg, optimize

from mensura.core.errors import EstimationError
from mensura.core.registry import EvidenceStatus
from mensura.design.pipeline import run_design_gate
from mensura.estimators.base import EstimationResult
from mensura.schema.records import OutcomeType, ScoreRecord


def evaluate_reml_objective_and_grad(
    gamma: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    Z_list: Sequence[np.ndarray],
    K_list: Sequence[np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Evaluate exact profiled -2 * l_REML(gamma), its analytical gradient, beta_hat, and sigma2_e."""
    n, p = X.shape
    H = np.eye(n, dtype=np.float64)
    for g_k, K_k in zip(gamma, K_list, strict=True):
        if g_k > 0.0:
            H += g_k * K_k
    try:
        cho_H = linalg.cho_factor(H, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return 1e30, np.zeros_like(gamma), np.zeros(p, dtype=np.float64), 1.0

    logdet_H = 2.0 * float(np.sum(np.log(np.diag(cho_H[0]))))
    H_inv_X = linalg.cho_solve(cho_H, X, check_finite=False)
    H_inv_y = linalg.cho_solve(cho_H, y, check_finite=False)

    Xt_Hinv_X = X.T @ H_inv_X
    try:
        cho_Xt = linalg.cho_factor(Xt_Hinv_X, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return 1e30, np.zeros_like(gamma), np.zeros(p, dtype=np.float64), 1.0

    logdet_Xt = 2.0 * float(np.sum(np.log(np.diag(cho_Xt[0]))))
    beta = linalg.cho_solve(cho_Xt, X.T @ H_inv_y, check_finite=False)
    r = y - X @ beta
    H_inv_r = H_inv_y - H_inv_X @ beta
    quad = float(r @ H_inv_r)
    sigma2_e = max(quad / float(n - p), 1e-12)

    neg2_reml = logdet_H + logdet_Xt + float(n - p) * (1.0 + np.log(2.0 * np.pi * sigma2_e))

    # Analytical gradient: d(-2 l_REML)/d(gamma_k) = tr(P_H K_k) - (1/sigma2_e) ||Z_k^T H^{-1} r||^2
    grad = np.zeros(len(Z_list), dtype=np.float64)
    for idx, Z_k in enumerate(Z_list):
        H_inv_Zk = linalg.cho_solve(cho_H, Z_k, check_finite=False)
        tr_Hinv_K = float(np.sum(Z_k * H_inv_Zk))
        Xt_Hinv_Zk = H_inv_X.T @ Z_k
        W_k = linalg.cho_solve(cho_Xt, Xt_Hinv_Zk, check_finite=False)
        tr_proj = float(np.sum(Xt_Hinv_Zk * W_k))
        tr_PH_K = tr_Hinv_K - tr_proj

        z_hr = Z_k.T @ H_inv_r
        quad_k = float(z_hr @ z_hr) / sigma2_e
        grad[idx] = tr_PH_K - quad_k

    return float(neg2_reml), grad, beta, float(sigma2_e)


def fit_crossed_reml(
    records: Sequence[ScoreRecord],
    *,
    components: Sequence[str] | None = None,
    max_iter: int = 200,
    gtol: float = 1e-8,
) -> EstimationResult:
    """Fit exact crossed random-effects REML for continuous outcomes (balanced or unbalanced)."""
    structure, diag, estimable = run_design_gate(
        records,
        requested_components=components,
        require_balanced=False,
        allow_ordinal=False,
    )
    outcome_type = diag.outcome_types[0]
    if outcome_type != OutcomeType.CONTINUOUS.value:
        raise EstimationError(
            f"Crossed Gaussian REML requires continuous outcomes, got {outcome_type!r}.",
            remedy="Use `fit_binary_glmm` for binary outcomes.",
        )

    active = list(components) if components is not None else list(estimable)
    if "e" not in active:
        active.append("e")
    random_comps = [c for c in active if c != "e"]

    y = np.array([float(r.score) for r in records], dtype=np.float64)
    X = structure.fixed_X
    n, p = X.shape
    if n <= p:
        raise EstimationError(
            f"Insufficient observations (n={n}) relative to fixed system count (p={p}).",
            remedy="Collect more items/replicates before fitting REML.",
        )

    Z_list = [structure.incidence[c].toarray() for c in random_comps]
    K_list = [Z @ Z.T for Z in Z_list]

    def _obj_and_grad(gamma: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad, _, _ = evaluate_reml_objective_and_grad(gamma, y, X, Z_list, K_list)
        return val, grad

    if not random_comps:
        neg2, _, beta_hat, sigma2_e_hat = evaluate_reml_objective_and_grad(
            np.array([], dtype=np.float64), y, X, Z_list, K_list
        )
        gamma_hat = np.array([], dtype=np.float64)
        converged = True
    else:
        init_candidates = [
            np.full(len(random_comps), 0.25, dtype=np.float64),
            np.full(len(random_comps), 1.0, dtype=np.float64),
        ]
        bounds = [(0.0, 1e6)] * len(random_comps)
        best_res = None
        for x0 in init_candidates:
            res = optimize.minimize(
                _obj_and_grad,
                x0=x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": max_iter, "ftol": 1e-12, "gtol": gtol},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        assert best_res is not None
        gamma_hat = np.maximum(best_res.x, 0.0)
        neg2, _, beta_hat, sigma2_e_hat = evaluate_reml_objective_and_grad(
            gamma_hat, y, X, Z_list, K_list
        )
        converged = bool(best_res.success)

    vc: dict[str, float] = {
        comp: float(g_k * sigma2_e_hat) for comp, g_k in zip(random_comps, gamma_hat, strict=True)
    }
    vc["e"] = float(sigma2_e_hat)
    fixed_effects = {s: float(b) for s, b in zip(structure.systems, beta_hat, strict=True)}

    warnings: list[str] = []
    boundary_comps = [c for c in random_comps if vc[c] <= 1e-9]
    if boundary_comps:
        warnings.append(f"Boundary variance estimate (~0) for components: {boundary_comps}.")
    if not converged:
        warnings.append("REML optimizer did not report full convergence; inspect conditioning.")

    return EstimationResult(
        backend_name="crossed_reml",
        evidence_status=EvidenceStatus.STABLE,
        validated_for_downstream=converged,
        outcome_type=outcome_type,
        scale="identity",
        n_obs=structure.n_obs,
        converged=converged,
        fixed_effects=fixed_effects,
        variance_components=vc,
        raw_unconstrained_variance_components=None,
        log_likelihood=float(-0.5 * neg2),
        design_report=diag,
        warnings=tuple(warnings),
    )
