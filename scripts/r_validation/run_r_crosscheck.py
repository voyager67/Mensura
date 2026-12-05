#!/usr/bin/env python3
"""Turnkey external R lme4::lmer() and lme4::glmer() cross-validation runner.

Execute on any machine with R, `lme4`, and `jsonlite` installed:
    PYTHONPATH=src python3 scripts/r_validation/run_r_crosscheck.py

Writes `docs/results/r_lme4_validation.json`, which `scripts/verify_release.py`
checks to close the external R validation gate for M4.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mensura.core.config import make_rng
from mensura.estimators import fit_binary_glmm, fit_crossed_reml
from mensura.ingestion import records_to_dataframe
from mensura.schema import OutcomeType, ScoreRecord


def _simulate_dataset(seed: int, *, binary: bool) -> list[ScoreRecord]:
    rng = make_rng(seed)
    n_s, n_i, n_t, n_r, n_j = 2, 24, 1, 2, (1 if binary else 2)
    fixed = (-0.2, 0.7) if binary else (0.2, 0.7)
    u_i = rng.normal(0.0, np.sqrt(0.50), size=(n_i,))
    u_si = rng.normal(0.0, np.sqrt(0.30), size=(n_s, n_i))
    u_run = rng.normal(0.0, np.sqrt(0.20), size=(n_s, n_i, n_t, n_r)) if not binary else np.zeros((n_s, n_i, n_t, n_r))
    eps = rng.normal(0.0, np.sqrt(0.15), size=(n_s, n_i, n_t, n_r, n_j)) if not binary else np.zeros((n_s, n_i, n_t, n_r, n_j))

    recs: list[ScoreRecord] = []
    for s in range(n_s):
        for i in range(n_i):
            for t in range(n_t):
                for r in range(n_r):
                    for j in range(n_j):
                        eta = fixed[s] + u_i[i] + u_si[s, i] + u_run[s, i, t, r]
                        if binary:
                            p = 1.0 / (1.0 + np.exp(-eta))
                            y = float(rng.binomial(1, p))
                        else:
                            y = float(eta + eps[s, i, t, r, j])
                        recs.append(
                            ScoreRecord(
                                benchmark_id="r_crosscheck",
                                metric_name="score",
                                system_id=f"sys_{s}",
                                item_id=f"item_{i:03d}",
                                template_id="tpl_0",
                                run_id=f"run_{r}",
                                judge_id=f"jdg_{j}",
                                score=y,
                                outcome_type=OutcomeType.BINARY if binary else OutcomeType.CONTINUOUS,
                            )
                        )
    return recs


def main() -> int:
    if shutil.which("Rscript") is None:
        print("ERROR: Rscript not found in PATH. Run this script on a host with R + lme4 + jsonlite.", file=sys.stderr)
        return 2

    r_script = REPO_ROOT / "scripts" / "r_validation" / "validate_against_lme4.R"
    continuous_diffs: list[dict[str, float]] = []
    binary_diffs: list[dict[str, float]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for seed in range(2000, 2020):
            # Continuous REML vs lme4::lmer()
            recs = _simulate_dataset(seed, binary=False)
            csv_p = tmp_dir / f"cont_{seed}.csv"
            json_p = tmp_dir / f"cont_{seed}.json"
            records_to_dataframe(recs).to_csv(csv_p, index=False)
            subprocess.run(["Rscript", str(r_script), str(csv_p), str(json_p), "continuous"], check=True)
            r_out = json.loads(json_p.read_text(encoding="utf-8"))
            py_out = fit_crossed_reml(recs, components=["i", "si", "run", "e"])
            r_vc = r_out["variance_components"]
            continuous_diffs.append(
                {
                    "seed": float(seed),
                    "abs_diff_i": abs(py_out.variance_components["i"] - float(r_vc.get("item_id", 0.0))),
                    "abs_diff_si": abs(py_out.variance_components["si"] - float(r_vc.get("si", 0.0))),
                    "abs_diff_run": abs(py_out.variance_components["run"] - float(r_vc.get("run_key", 0.0))),
                    "abs_diff_e": abs(py_out.variance_components["e"] - float(r_vc.get("Residual", 0.0))),
                }
            )

        for seed in range(3000, 3005):
            # Binary GLMM vs lme4::glmer()
            recs_b = _simulate_dataset(seed, binary=True)
            csv_b = tmp_dir / f"bin_{seed}.csv"
            json_b = tmp_dir / f"bin_{seed}.json"
            records_to_dataframe(recs_b).to_csv(csv_b, index=False)
            subprocess.run(["Rscript", str(r_script), str(csv_b), str(json_b), "binary"], check=True)
            r_out = json.loads(json_b.read_text(encoding="utf-8"))
            py_out = fit_binary_glmm(recs_b, components=["i", "si"])
            r_vc = r_out["variance_components"]
            binary_diffs.append(
                {
                    "seed": float(seed),
                    "abs_diff_i": abs(py_out.variance_components["i"] - float(r_vc.get("item_id", 0.0))),
                    "abs_diff_si": abs(py_out.variance_components["si"] - float(r_vc.get("si", 0.0))),
                }
            )

    max_cont_diff = max(
        max(d["abs_diff_i"], d["abs_diff_si"], d["abs_diff_run"], d["abs_diff_e"]) for d in continuous_diffs
    )
    max_bin_diff = max(max(d["abs_diff_i"], d["abs_diff_si"]) for d in binary_diffs)

    report = {
        "n_continuous_seeds": len(continuous_diffs),
        "n_binary_seeds": len(binary_diffs),
        "max_abs_diff_continuous_vc": max_cont_diff,
        "max_abs_diff_binary_vc": max_bin_diff,
        "continuous_passed_tol_1e_3": max_cont_diff <= 1e-3,
        "binary_passed_tol_5e_2": max_bin_diff <= 5e-2,
        "continuous_details": continuous_diffs,
        "binary_details": binary_diffs,
    }
    out_path = REPO_ROOT / "docs" / "results" / "r_lme4_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
