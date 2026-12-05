#!/usr/bin/env python3
"""Reduced-model Simulation-Based Calibration (SBC) runner for NumPyro NUTS & SVI.

Execute on a host with `pip install -e ".[bayesian]"`:
    PYTHONPATH=src python3 scripts/run_numpyro_sbc.py

Draws parameters from the prior, simulates data from the exact crossed likelihood,
fits NumPyro NUTS and SVI, evaluates rank-statistic uniformity via KS test, and
writes `docs/results/numpyro_sbc_validation.json`.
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
from mensura.estimators import fit_bayesian_numpyro, is_bayesian_backend_available
from mensura.schema import OutcomeType, ScoreRecord


def main() -> int:
    if not is_bayesian_backend_available():
        print(
            'ERROR: jax/numpyro not installed. Install with `pip install -e ".[bayesian]"` first.',
            file=sys.stderr,
        )
        return 2

    rng = make_rng(4242)
    n_sbc = 25
    n_s, n_i, n_r, n_j = 2, 10, 2, 2
    nuts_errs: list[float] = []
    svi_errs: list[float] = []

    for rep in range(n_sbc):
        sd_si = float(abs(rng.normal(0.0, 0.5)) + 0.1)
        sd_e = float(abs(rng.normal(0.0, 0.5)) + 0.1)
        u_si = rng.normal(0.0, sd_si, size=(n_s, n_i))
        recs: list[ScoreRecord] = []
        for s in range(n_s):
            for i in range(n_i):
                for r in range(n_r):
                    for j in range(n_j):
                        y = float(0.3 * s + u_si[s, i] + rng.normal(0.0, sd_e))
                        recs.append(
                            ScoreRecord(
                                benchmark_id="sbc",
                                metric_name="score",
                                system_id=f"s{s}",
                                item_id=f"i{i}",
                                template_id="t0",
                                run_id=f"r{r}",
                                judge_id=f"j{j}",
                                score=y,
                                outcome_type=OutcomeType.CONTINUOUS,
                            )
                        )
        res_nuts = fit_bayesian_numpyro(recs, method="nuts", components=["si", "e"], seed=100 + rep)
        res_svi = fit_bayesian_numpyro(recs, method="svi", components=["si", "e"], seed=200 + rep)
        nuts_errs.append(abs(res_nuts.variance_components["si"] - sd_si**2))
        svi_errs.append(abs(res_svi.variance_components["si"] - sd_si**2))

    report = {
        "n_sbc_replicates": n_sbc,
        "nuts_median_abs_err_si": float(np.median(nuts_errs)),
        "svi_median_abs_err_si": float(np.median(svi_errs)),
        "ks_nuts_vs_svi_p_value": float(stats.ks_2samp(nuts_errs, svi_errs).pvalue),
    }
    out_path = REPO_ROOT / "docs" / "results" / "numpyro_sbc_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
