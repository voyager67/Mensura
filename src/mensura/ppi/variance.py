"""Prediction-Powered Inference (PPI) with exact overlap covariance (M6).

Implements exact finite-sample overlap covariance when the gold-labelled subset G
is a subset of the proxy-scored population N (M0 Section 5.1):

    theta_hat(lambda) = mean_G(y) + lambda * (mean_N(f) - mean_G(f))
    Var(theta_hat) = Var(mean_G(y))
                   + lambda^2 * Var(mean_N(f) - mean_G(f))
                   + 2 * lambda * Cov(mean_G(y), mean_N(f) - mean_G(f))

Attribution: Prediction-Powered Inference (Angelopoulos et al. 2023) and PPI++
power tuning. MENSURA claims no novelty for PPI.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PPIEstimate:
    """PPI mean estimate with explicit decomposition including overlap covariance."""

    theta_hat: float
    se: float
    ci_95: tuple[float, float]
    lambda_used: float
    lambda_optimal: float
    n_gold: int
    n_total: int
    var_gold_mean: float
    var_proxy_diff: float
    overlap_covariance: float
    naive_gold_se: float
    variance_reduction_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "theta_hat": self.theta_hat,
            "se": self.se,
            "ci_95": list(self.ci_95),
            "lambda_used": self.lambda_used,
            "lambda_optimal": self.lambda_optimal,
            "n_gold": self.n_gold,
            "n_total": self.n_total,
            "var_gold_mean": self.var_gold_mean,
            "var_proxy_diff": self.var_proxy_diff,
            "overlap_covariance": self.overlap_covariance,
            "naive_gold_se": self.naive_gold_se,
            "variance_reduction_ratio": self.variance_reduction_ratio,
        }


def estimate_ppi_subset_mean(
    y_gold: np.ndarray,
    f_gold: np.ndarray,
    f_unlabelled: np.ndarray,
    *,
    lam: float | None = None,
    alpha: float = 0.05,
) -> PPIEstimate:
    """Estimate E[Y] using PPI when gold subset G is inside full proxy sample N = G U U.

    Parameters
    ----------
    y_gold: 1D array of gold labels on subset G (size n_G >= 2).
    f_gold: 1D array of proxy predictions on subset G (size n_G).
    f_unlabelled: 1D array of proxy predictions on disjoint unlabelled set U = N \\ G (size n_U >= 1).
    lam: Optional power-tuning weight; if None, uses plug-in optimal lambda* = Cov(y, f) / Var(f).
    """
    yg = np.asarray(y_gold, dtype=np.float64)
    fg = np.asarray(f_gold, dtype=np.float64)
    fu = np.asarray(f_unlabelled, dtype=np.float64)

    n_g = yg.size
    n_u = fu.size
    n_n = n_g + n_u
    if n_g < 2 or fg.size != n_g or n_u < 1:
        raise ValueError("Require len(y_gold) == len(f_gold) >= 2 and len(f_unlabelled) >= 1.")

    f_all = np.concatenate([fg, fu])
    mean_yg = float(np.mean(yg))
    mean_fg = float(np.mean(fg))
    mean_fn = float(np.mean(f_all))

    var_y = float(np.var(yg, ddof=1))
    var_f_g = float(np.var(fg, ddof=1))
    var_f_all = float(np.var(f_all, ddof=1))
    cov_yf = float(np.cov(yg, fg, ddof=1)[0, 1])

    lam_opt = float(cov_yf / var_f_g) if var_f_g > 1e-12 else 0.0
    lam_used = lam_opt if lam is None else float(lam)

    theta_hat = mean_yg + lam_used * (mean_fn - mean_fg)

    # Exact variance decomposition under G subset N (N = G union U, G indep U):
    # mean_N(f) - mean_G(f) = (n_U / n_N) * (mean_U(f) - mean_G(f))
    # Var(mean_N(f) - mean_G(f)) = (1/n_G - 1/n_N) * sigma_f^2
    # Cov(mean_G(y), mean_N(f) - mean_G(f)) = -(1/n_G - 1/n_N) * Cov(y, f)
    overlap_factor = (1.0 / float(n_g)) - (1.0 / float(n_n))
    var_gold_mean = var_y / float(n_g)
    var_proxy_diff = overlap_factor * var_f_all
    overlap_cov = -overlap_factor * cov_yf

    total_var = max(
        0.0,
        var_gold_mean + (lam_used**2) * var_proxy_diff + 2.0 * lam_used * overlap_cov,
    )
    se = float(np.sqrt(total_var))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_95 = (theta_hat - z_crit * se, theta_hat + z_crit * se)
    naive_se = float(np.sqrt(var_gold_mean))
    vrr = (total_var / var_gold_mean) if var_gold_mean > 1e-18 else 1.0

    return PPIEstimate(
        theta_hat=float(theta_hat),
        se=se,
        ci_95=ci_95,
        lambda_used=lam_used,
        lambda_optimal=lam_opt,
        n_gold=n_g,
        n_total=n_n,
        var_gold_mean=var_gold_mean,
        var_proxy_diff=var_proxy_diff,
        overlap_covariance=overlap_cov,
        naive_gold_se=naive_se,
        variance_reduction_ratio=float(vrr),
    )
