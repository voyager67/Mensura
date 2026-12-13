"""Lazy-loaded NumPyro NUTS & SVI backend (EXPERIMENTAL / optional dependency).

Uses the exact same crossed+nested random-effects hierarchy and likelihood as the
frequentist REML (continuous) and binary GLMM (logit-link) estimators.
Computes actual convergence diagnostics (R-hat, bulk ESS, divergences for NUTS;
finite ELBO convergence for SVI) rather than hard-coding `converged=True`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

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
    num_chains: int = 2,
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
    from numpyro.diagnostics import effective_sample_size, gelman_rubin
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
    warnings: list[str] = [
        "NumPyro NUTS/SVI backend is EXPERIMENTAL until reduced-model SBC and PPC pass on target environment."
    ]
    converged = False

    if method == "nuts":
        kernel = NUTS(model, target_accept_prob=0.95)
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            progress_bar=False,
        )
        mcmc.run(rng_key)
        samples = mcmc.get_samples()
        by_chain = mcmc.get_samples(group_by_chain=True)
        extra = mcmc.get_extra_fields()
        divergences = int(np.sum(np.asarray(extra["diverging"]))) if "diverging" in extra else 0

        rhats = []
        esses = []
        check_keys = [f"sd_{c}" for c in active] + (
            ["sd_e"] if outcome_type == OutcomeType.CONTINUOUS.value else []
        )
        for k in check_keys:
            arr = np.asarray(by_chain[k])
            if num_chains >= 2:
                rhats.append(float(gelman_rubin(arr)))
            esses.append(float(effective_sample_size(arr)))

        max_rhat = max(rhats) if rhats else 1.0
        min_ess = min(esses) if esses else float(num_samples)
        converged = bool(max_rhat <= 1.05 and min_ess >= 100.0 and divergences == 0)
        if not converged:
            warnings.append(
                f"NUTS convergence check failed: max_rhat={max_rhat:.3f}, min_ess={min_ess:.1f}, divergences={divergences}."
            )
    elif method == "svi":
        guide = autoguide.AutoMultivariateNormal(model, init_loc_fn=autoguide.init_to_median)
        svi = SVI(model, guide, numpyro.optim.ClippedAdam(1e-2), loss=Trace_ELBO(num_particles=4))
        svi_res = svi.run(rng_key, svi_steps, progress_bar=False)
        losses = np.asarray(svi_res.losses, dtype=np.float64)
        finite_losses = bool(np.all(np.isfinite(losses)))
        converged = bool(
            finite_losses and losses.size >= 20 and np.mean(losses[-10:]) <= np.mean(losses[:10])
        )
        if not converged:
            warnings.append("SVI ELBO did not decrease finitely across optimization steps.")
        samples = guide.sample_posterior(
            jax.random.PRNGKey(seed + 1), svi_res.params, sample_shape=(num_samples,)
        )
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
        converged=converged,
        fixed_effects={s: float(b) for s, b in zip(structure.systems, beta_mean, strict=True)},
        variance_components=vc,
        raw_unconstrained_variance_components=None,
        log_likelihood=None,
        design_report=diag,
        warnings=tuple(warnings),
    )
