"""Lazy-loaded NumPyro NUTS & SVI backend (EXPERIMENTAL / optional dependency).

Uses the exact same crossed+nested random-effects hierarchy and likelihood as the
frequentist REML (continuous) and binary GLMM (logit-link) estimators.
Requires optional dependencies `jax` and `numpyro` (`pip install "mensura[bayesian]"`).
Marked EXPERIMENTAL and blocked from downstream STABLE gates until reduced-model
Simulation-Based Calibration (SBC) and posterior predictive checks (PPC) pass.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from mensura.core.errors import FeatureUnavailableError
from mensura.core.registry import EvidenceStatus
from mensura.design.pipeline import run_design_gate
from mensura.estimators.base import EstimationResult
from mensura.schema.records import OutcomeType, ScoreRecord


def is_bayesian_backend_available() -> bool:
    """Return True iff both `jax` and `numpyro` are importable."""
    try:
        import jax  # noqa: F401
        import numpyro  # noqa: F401

        return True
    except ImportError:
        return False


def fit_bayesian_numpyro(
    records: Sequence[ScoreRecord],
    *,
    method: str = "nuts",
    components: Sequence[str] | None = None,
    seed: int = 42,
    num_warmup: int = 300,
    num_samples: int = 500,
    svi_steps: int = 1500,
) -> EstimationResult:
    """Fit crossed random-effects model using NumPyro NUTS or SVI (EXPERIMENTAL)."""
    if not is_bayesian_backend_available():
        raise FeatureUnavailableError(
            "NumPyro/JAX Bayesian backend is UNAVAILABLE in this environment (`jax`/`numpyro` not installed).",
            remedy='Install optional dependencies with `pip install "mensura[bayesian]"` on a supported host.',
        )

    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, autoguide

    structure, diag, estimable = run_design_gate(
        records,
        requested_components=components,
        require_balanced=False,
        allow_ordinal=False,
    )
    outcome_type = diag.outcome_types[0]
    active = [c for c in (components if components is not None else estimable) if c != "e"]

    y_np = np.array([float(r.score) for r in records], dtype=np.float64)
    X_np = structure.fixed_X
    Z_map = {c: structure.incidence[c].toarray() for c in active}

    def model() -> None:
        beta = numpyro.sample("beta", dist.Normal(0.0, 5.0).expand([X_np.shape[1]]))
        eta = jnp.dot(jnp.asarray(X_np), beta)
        for comp in active:
            Z_k = jnp.asarray(Z_map[comp])
            sd_k = numpyro.sample(f"sd_{comp}", dist.HalfNormal(1.0))
            z_raw = numpyro.sample(f"z_{comp}", dist.Normal(0.0, 1.0).expand([Z_k.shape[1]]))
            eta = eta + jnp.dot(Z_k, sd_k * z_raw)

        if outcome_type == OutcomeType.CONTINUOUS.value:
            sd_e = numpyro.sample("sd_e", dist.HalfNormal(1.0))
            numpyro.sample("obs", dist.Normal(eta, sd_e), obs=jnp.asarray(y_np))
        else:
            numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=jnp.asarray(y_np))

    rng_key = jax.random.PRNGKey(seed)
    samples: dict[str, Any]
    if method == "nuts":
        kernel = NUTS(model)
        mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False)
        mcmc.run(rng_key)
        samples = mcmc.get_samples()
    elif method == "svi":
        guide = autoguide.AutoNormal(model)
        svi = SVI(model, guide, numpyro.optim.Adam(1e-2), loss=Trace_ELBO())
        svi_res = svi.run(rng_key, svi_steps, progress_bar=False)
        samples = guide.sample_posterior(jax.random.PRNGKey(seed + 1), svi_res.params, sample_shape=(num_samples,))
    else:
        raise ValueError(f"Unknown Bayesian method {method!r}; expected 'nuts' or 'svi'.")

    beta_mean = np.mean(np.asarray(samples["beta"]), axis=0)
    vc: dict[str, float] = {
        comp: float(np.mean(np.asarray(samples[f"sd_{comp}"]) ** 2)) for comp in active
    }
    if outcome_type == OutcomeType.CONTINUOUS.value:
        vc["e"] = float(np.mean(np.asarray(samples["sd_e"]) ** 2))

    return EstimationResult(
        backend_name=f"numpyro_{method}",
        evidence_status=EvidenceStatus.EXPERIMENTAL,
        validated_for_downstream=False,
        outcome_type=outcome_type,
        scale="identity" if outcome_type == OutcomeType.CONTINUOUS.value else "logit",
        n_obs=structure.n_obs,
        converged=True,
        fixed_effects={s: float(b) for s, b in zip(structure.systems, beta_mean)},
        variance_components=vc,
        raw_unconstrained_variance_components=None,
        log_likelihood=None,
        design_report=diag,
        warnings=(
            "NumPyro NUTS/SVI backend is EXPERIMENTAL until reduced-model SBC and PPC pass on target environment.",
        ),
    )
