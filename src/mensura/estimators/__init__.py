"""Statistical estimation backends (M4)."""

from mensura.estimators.base import EstimationResult
from mensura.estimators.bayesian import fit_bayesian_numpyro, is_bayesian_backend_available
from mensura.estimators.bootstrap import BootstrapResult, run_parametric_bootstrap
from mensura.estimators.glmm import fit_binary_glmm, marginalize_logit_mean
from mensura.estimators.moments import compute_balanced_ems_matrix, fit_balanced_mom
from mensura.estimators.reml import fit_crossed_reml

__all__ = [
    "BootstrapResult",
    "EstimationResult",
    "compute_balanced_ems_matrix",
    "fit_balanced_mom",
    "fit_bayesian_numpyro",
    "fit_binary_glmm",
    "fit_crossed_reml",
    "is_bayesian_backend_available",
    "marginalize_logit_mean",
    "run_parametric_bootstrap",
]
