"""Binary Crossed Generalized Linear Mixed Model (logit-link Laplace approximation).

Models binary evaluation scores y_m in {0, 1} as:
    eta = X beta + sum_k Z_k u_k,   u_k ~ N(0, sigma_k^2 I_{q_k})
    P(y_m = 1 | u) = sigmoid(eta_m)

Strictly separates:
- Latent logit scale: fixed system effects beta_s and variance components sigma_k^2.
- Marginal probability scale: E[sigmoid(beta_s + Z_s u)] via 21-point Gauss-Hermite
  quadrature (NEVER adds pi^2/3 as an outcome-scale residual variance).

Status: EXPERIMENTAL until externally cross-checked against R `lme4::glmer()`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import linalg, optimize, special

from mensura.core.errors import EstimationError
from mensura.core.registry import EvidenceStatus
from mensura.design.pipeline import run_design_gate
from mensura.estimators.base import EstimationResult
from mensura.schema.records import OutcomeType, ScoreRecord


def marginalize_logit_mean(beta_s: float, total_random_var: float) -> float:
    """Compute E[sigmoid(beta_s + Z)], Z ~ N(0, total_random_var) via Gauss-Hermite quadrature."""
    if total_random_var <= 1e-12:
        return float(special.expit(beta_s))
    nodes, weights = np.polynomial.hermite.hermgauss(21)
    sd = np.sqrt(total_random_var)
    z_vals = np.sqrt(2.0) * sd * nodes
    probs = special.expit(beta_s + z_vals)
    return float(np.sum(weights * probs) / np.sqrt(np.pi))


def fit_binary_glmm(
    records: Sequence[ScoreRecord],
    *,
    components: Sequence[str] | None = None,
    max_outer_iter: int = 120,
    max_inner_iter: int = 30,
) -> EstimationResult:
    """Fit a logit-link crossed binary GLMM via Laplace approximation."""
    structure, diag, estimable = run_design_gate(
        records,
        requested_components=components,
        require_balanced=False,
        allow_ordinal=False,
    )
    outcome_type = diag.outcome_types[0]
    if outcome_type != OutcomeType.BINARY.value:
        raise EstimationError(
            f"Binary GLMM requires binary outcomes (0/1), got {outcome_type!r}.",
            remedy="Use `fit_crossed_reml` or `fit_balanced_mom` for continuous outcomes.",
        )

    active = [c for c in (components if components is not None else estimable) if c != "e"]
    y = np.array([float(r.score) for r in records], dtype=np.float64)
    X = structure.fixed_X
    n, p = X.shape

    Z_blocks = [structure.incidence[c].toarray() for c in active]
    block_sizes = [Z.shape[1] for Z in Z_blocks]
    Z_all = np.hstack(Z_blocks) if Z_blocks else np.zeros((n, 0), dtype=np.float64)
    q_total = Z_all.shape[1]

    # Precompute block slices for fast scaled Z_theta = Z * sd
    slices: list[slice] = []
    offset = 0
    for sz in block_sizes:
        slices.append(slice(offset, offset + sz))
        offset += sz

    def _laplace_neg_loglik(params: np.ndarray) -> float:
        beta = params[:p]
        sds = np.exp(np.clip(params[p:], -8.0, 4.0)) if active else np.array([], dtype=np.float64)
        eta_fixed = X @ beta

        if q_total == 0:
            # Standard logistic regression (no random effects)
            log_lik = float(np.sum(y * eta_fixed - np.logaddexp(0.0, eta_fixed)))
            return -log_lik

        # Reparameterize u = diag(sd) * b, b ~ N(0, I_q) for numerical stability near sd -> 0
        sd_vec = np.empty(q_total, dtype=np.float64)
        for sl, sd_k in zip(slices, sds, strict=True):
            sd_vec[sl] = sd_k
        Z_scaled = Z_all * sd_vec[None, :]

        # Inner Newton-Raphson / PIRLS for conditional mode b_hat
        b = np.zeros(q_total, dtype=np.float64)
        eye_q = np.eye(q_total, dtype=np.float64)
        for _ in range(max_inner_iter):
            eta = eta_fixed + Z_scaled @ b
            mu = special.expit(eta)
            w = np.clip(mu * (1.0 - mu), 1e-9, 0.25)
            grad_b = Z_scaled.T @ (y - mu) - b
            hess = eye_q + (Z_scaled.T * w[None, :]) @ Z_scaled
            try:
                cho = linalg.cho_factor(hess, lower=True, check_finite=False)
                step = linalg.cho_solve(cho, grad_b, check_finite=False)
            except linalg.LinAlgError:
                return 1e30
            b_new = b + step
            if float(np.max(np.abs(step))) < 1e-7:
                b = b_new
                break
            b = b_new

        eta = eta_fixed + Z_scaled @ b
        mu = special.expit(eta)
        w = np.clip(mu * (1.0 - mu), 1e-9, 0.25)
        hess = eye_q + (Z_scaled.T * w[None, :]) @ Z_scaled
        try:
            cho = linalg.cho_factor(hess, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return 1e30

        logdet_hess = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
        cond_ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        laplace_ll = cond_ll - 0.5 * float(b @ b) - 0.5 * logdet_hess
        return -laplace_ll

    # Initialize beta from smoothed empirical logits
    beta_init = np.zeros(p, dtype=np.float64)
    for j in range(p):
        mask = X[:, j] > 0.5
        p_emp = float(np.clip((np.sum(y[mask]) + 0.5) / (np.sum(mask) + 1.0), 1e-3, 1.0 - 1e-3))
        beta_init[j] = float(special.logit(p_emp))
    log_sd_init = np.full(len(active), np.log(0.4), dtype=np.float64)
    x0 = np.concatenate([beta_init, log_sd_init])
    bounds = [(-12.0, 12.0)] * p + [(-8.0, 3.5)] * len(active)

    res = optimize.minimize(
        _laplace_neg_loglik,
        x0=x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_outer_iter, "ftol": 1e-9},
    )

    beta_hat = res.x[:p]
    sd_hat = np.exp(res.x[p:]) if active else np.array([], dtype=np.float64)
    vc_latent: dict[str, float] = {
        comp: (0.0 if sd < 1e-3 else float(sd * sd))
        for comp, sd in zip(active, sd_hat, strict=True)
    }
    total_re_var = float(sum(vc_latent.values()))
    fixed_logit = {s: float(b) for s, b in zip(structure.systems, beta_hat, strict=True)}
    marginal_means = {s: marginalize_logit_mean(b, total_re_var) for s, b in fixed_logit.items()}

    warnings = [
        "Binary GLMM Laplace backend is EXPERIMENTAL pending external cross-check against R lme4::glmer().",
        "Variance components are reported on the latent logit scale; marginal_system_means are on the probability scale (no pi^2/3 outcome-scale residual added).",
    ]
    if not res.success:
        warnings.append(f"Laplace outer optimizer warning: {res.message}")

    return EstimationResult(
        backend_name="binary_glmm_laplace",
        evidence_status=EvidenceStatus.EXPERIMENTAL,
        validated_for_downstream=False,
        outcome_type=outcome_type,
        scale="logit",
        n_obs=structure.n_obs,
        converged=bool(res.success),
        fixed_effects=fixed_logit,
        variance_components=vc_latent,
        raw_unconstrained_variance_components=None,
        log_likelihood=float(-res.fun),
        design_report=diag,
        marginal_system_means=marginal_means,
        warnings=tuple(warnings),
    )
