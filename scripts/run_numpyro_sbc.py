#!/usr/bin/env python3
"""Reduced-model Simulation-Based Calibration (SBC), PPC & convergence diagnostics for NumPyro NUTS & SVI.

Implements Talts et al. (2018) rank-statistic SBC, posterior predictive checks (PPC mean & variance
Bayesian p-values), and MCMC diagnostics (R-hat, bulk ESS, divergences) for `numpyro_nuts` and `numpyro_svi`.

Execute on a host with `pip install -e ".[bayesian]"`:
    PYTHONPATH=src python3 scripts/run_numpyro_sbc.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mensura.core.config import make_rng
from mensura.estimators import is_bayesian_backend_available


def main() -> int:
    if not is_bayesian_backend_available():
        print(
            'ERROR: jax/numpyro not installed. Install with `pip install -e ".[bayesian]"` first.',
            file=sys.stderr,
        )
        return 2

    import jax
    import jax.numpy as jnp
    import numpyro

    numpyro.set_host_device_count(2)
    import numpyro.distributions as dist
    from numpyro.diagnostics import effective_sample_size, gelman_rubin
    from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO, autoguide

    rng = make_rng(4242)
    n_sbc = 30
    n_s, n_i, n_r, n_j = 2, 10, 2, 2
    n_samples = 800
    n_chains = 2

    ranks_nuts_si: list[int] = []
    ranks_svi_si: list[int] = []
    max_rhats: list[float] = []
    min_ess_vals: list[float] = []
    total_divergences = 0
    ppc_mean_pvals: list[float] = []
    ppc_var_pvals: list[float] = []

    # Fixed design matrices for reduced model (si + e)
    X_rows = []
    Z_si_rows = []
    for s in range(n_s):
        for i in range(n_i):
            for _r in range(n_r):
                for _j in range(n_j):
                    x_row = [0.0, 0.0]
                    x_row[s] = 1.0
                    X_rows.append(x_row)
                    z_row = [0.0] * (n_s * n_i)
                    z_row[s * n_i + i] = 1.0
                    Z_si_rows.append(z_row)
    X_jnp = jnp.asarray(X_rows, dtype=jnp.float32)
    Z_jnp = jnp.asarray(Z_si_rows, dtype=jnp.float32)

    def model(y_obs=None) -> None:
        beta = numpyro.sample("beta", dist.Normal(0.0, 2.0).expand([n_s]))
        sd_si = numpyro.sample("sd_si", dist.HalfNormal(0.8))
        sd_e = numpyro.sample("sd_e", dist.HalfNormal(0.8))
        z_si = numpyro.sample("z_si", dist.Normal(0.0, 1.0).expand([n_s * n_i]))
        eta = jnp.dot(X_jnp, beta) + jnp.dot(Z_jnp, sd_si * z_si)
        numpyro.sample("obs", dist.Normal(eta, sd_e), obs=y_obs)

    for rep in range(n_sbc):
        # 1. Prior draw (exact match to model priors!)
        beta_true = rng.normal(0.0, 2.0, size=(n_s,))
        sd_si_true = float(abs(rng.normal(0.0, 0.8)))
        sd_e_true = float(abs(rng.normal(0.0, 0.8)))
        z_si_true = rng.normal(0.0, 1.0, size=(n_s * n_i,))
        y_sim = (
            np.asarray(X_rows) @ beta_true
            + np.asarray(Z_si_rows) @ (sd_si_true * z_si_true)
            + rng.normal(0.0, sd_e_true, size=len(X_rows))
        )
        y_jnp = jnp.asarray(y_sim, dtype=jnp.float32)

        # 2. NUTS fit with 2 chains + convergence diagnostics + PPC
        mcmc = MCMC(
            NUTS(model, target_accept_prob=0.95),
            num_warmup=500,
            num_samples=n_samples,
            num_chains=n_chains,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(1000 + rep), y_obs=y_jnp)
        samples_by_chain = mcmc.get_samples(group_by_chain=True)
        sd_si_chains = np.asarray(samples_by_chain["sd_si"])
        max_rhats.append(float(gelman_rubin(sd_si_chains)))
        min_ess_vals.append(float(effective_sample_size(sd_si_chains)))
        extra = mcmc.get_extra_fields()
        if "diverging" in extra:
            total_divergences += int(np.sum(np.asarray(extra["diverging"])))

        sd_si_flat = np.asarray(mcmc.get_samples()["sd_si"])
        ranks_nuts_si.append(int(np.sum(sd_si_flat < sd_si_true)))

        # Posterior Predictive Check (PPC) on mean and variance
        pred = Predictive(model, posterior_samples=mcmc.get_samples())
        y_rep = np.asarray(pred(jax.random.PRNGKey(2000 + rep))["obs"])
        ppc_mean_pvals.append(float(np.mean(np.mean(y_rep, axis=1) >= np.mean(y_sim))))
        ppc_var_pvals.append(float(np.mean(np.var(y_rep, axis=1) >= np.var(y_sim))))

        # 3. SVI fit on identical model & data
        guide = autoguide.AutoMultivariateNormal(model, init_loc_fn=autoguide.init_to_median)
        svi = SVI(model, guide, numpyro.optim.ClippedAdam(1e-2), loss=Trace_ELBO(num_particles=4))
        svi_res = svi.run(jax.random.PRNGKey(3000 + rep), 6000, y_obs=y_jnp, progress_bar=False)
        svi_draws = np.asarray(
            guide.sample_posterior(
                jax.random.PRNGKey(4000 + rep), svi_res.params, sample_shape=(n_samples * n_chains,)
            )["sd_si"]
        )
        ranks_svi_si.append(int(np.sum(svi_draws < sd_si_true)))

    total_draws = n_samples * n_chains
    u_nuts = np.asarray(ranks_nuts_si, dtype=np.float64) / float(total_draws)
    u_svi = np.asarray(ranks_svi_si, dtype=np.float64) / float(total_draws)
    ks_nuts_p = float(stats.kstest(u_nuts, "uniform").pvalue)
    ks_svi_p = float(stats.kstest(u_svi, "uniform").pvalue)

    report = {
        "n_sbc_replicates": n_sbc,
        "nuts_sbc_ks_uniform_pvalue": ks_nuts_p,
        "svi_sbc_ks_uniform_pvalue": ks_svi_p,
        "nuts_max_rhat": float(max(max_rhats)),
        "nuts_min_ess": float(min(min_ess_vals)),
        "nuts_total_divergences": total_divergences,
        "ppc_mean_pvalue_median": float(np.median(ppc_mean_pvals)),
        "ppc_var_pvalue_median": float(np.median(ppc_var_pvals)),
        "nuts_sbc_passed": bool(
            ks_nuts_p >= 0.05 and max(max_rhats) <= 1.05 and min(min_ess_vals) >= 100.0
        ),
    }
    out_path = REPO_ROOT / "docs" / "release_audit" / "numpyro_sbc_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
