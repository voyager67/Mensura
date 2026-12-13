#!/usr/bin/env python3
"""Turnkey external R lme4::lmer() and lme4::glmer() cross-validation runner.

Covers:
1. 20-seed continuous balanced multi-facet hierarchy (`i, t, j, si, st, sj, run, e`).
2. 5-seed continuous unbalanced multi-facet hierarchy (`i, t, si, st, run, e`).
3. 5-seed binary crossed multi-facet hierarchy (`i, t, si, st`) against `lme4::glmer()`.

Execute on any host with R, `lme4`, and `jsonlite` installed:
    PYTHONPATH=src python3 scripts/r_validation/run_r_crosscheck.py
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


def _simulate(
    seed: int,
    *,
    n_i: int = 16,
    n_t: int = 2,
    n_r: int = 2,
    n_j: int = 2,
    binary: bool = False,
    drop_frac: float = 0.0,
) -> list[ScoreRecord]:
    rng = make_rng(seed)
    fixed = (-0.2, 0.7) if binary else (0.2, 0.7)
    u_i = rng.normal(0.0, np.sqrt(0.45), size=(n_i,))
    u_t = rng.normal(0.0, np.sqrt(0.15), size=(n_t,))
    u_j = rng.normal(0.0, np.sqrt(0.10), size=(n_j,)) if n_j > 1 else np.zeros((1,))
    u_si = rng.normal(0.0, np.sqrt(0.25), size=(2, n_i))
    u_st = rng.normal(0.0, np.sqrt(0.12), size=(2, n_t))
    u_sj = rng.normal(0.0, np.sqrt(0.10), size=(2, n_j)) if n_j > 1 else np.zeros((2, 1))
    u_run = (
        rng.normal(0.0, np.sqrt(0.20), size=(2, n_i, n_t, n_r))
        if not binary
        else np.zeros((2, n_i, n_t, n_r))
    )
    eps = (
        rng.normal(0.0, np.sqrt(0.15), size=(2, n_i, n_t, n_r, n_j))
        if not binary
        else np.zeros((2, n_i, n_t, n_r, n_j))
    )

    recs: list[ScoreRecord] = []
    for s in range(2):
        for i in range(n_i):
            for t in range(n_t):
                for r in range(n_r):
                    for j in range(n_j):
                        if drop_frac > 0.0 and rng.random() < drop_frac:
                            continue
                        eta = (
                            fixed[s]
                            + u_i[i]
                            + u_t[t]
                            + u_j[j]
                            + u_si[s, i]
                            + u_st[s, t]
                            + u_sj[s, j]
                            + u_run[s, i, t, r]
                        )
                        if binary:
                            y = float(rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))))
                        else:
                            y = float(eta + eps[s, i, t, r, j])
                        recs.append(
                            ScoreRecord(
                                benchmark_id="r_crosscheck",
                                metric_name="score",
                                system_id=f"sys_{s}",
                                item_id=f"item_{i:03d}",
                                template_id=f"tpl_{t}",
                                run_id=f"run_{r}",
                                judge_id=f"jdg_{j}",
                                score=y,
                                outcome_type=OutcomeType.BINARY
                                if binary
                                else OutcomeType.CONTINUOUS,
                            )
                        )
    return recs


def _run_case(
    tmp_dir: Path,
    r_script: Path,
    tag: str,
    recs: list[ScoreRecord],
    comps: list[str],
    outcome_type: str,
) -> dict[str, object]:
    csv_p = tmp_dir / f"{tag}.csv"
    json_p = tmp_dir / f"{tag}.json"
    records_to_dataframe(recs).to_csv(csv_p, index=False)
    subprocess.run(
        ["Rscript", str(r_script), str(csv_p), str(json_p), outcome_type, ",".join(comps)],
        check=True,
    )
    r_out = json.loads(json_p.read_text(encoding="utf-8"))
    py_out = (
        fit_crossed_reml(recs, components=comps)
        if outcome_type == "continuous"
        else fit_binary_glmm(recs, components=comps)
    )
    r_vc = r_out["variance_components"]
    vc_diffs = {c: abs(py_out.variance_components[c] - float(r_vc.get(c, 0.0))) for c in comps}
    fe_diffs = {
        s: abs(py_out.fixed_effects[s] - float(r_out["fixed_effects"].get(f"system_id{s}", 0.0)))
        for s in py_out.fixed_effects
    }
    ll_diff = abs((py_out.log_likelihood or 0.0) - float(r_out["logLik"]))
    return {
        "tag": tag,
        "max_vc_abs_diff": max(vc_diffs.values()),
        "max_fe_abs_diff": max(fe_diffs.values()),
        "loglik_abs_diff": ll_diff,
        "vc_diffs": vc_diffs,
    }


def main() -> int:
    if shutil.which("Rscript") is None:
        print(
            "ERROR: Rscript not found in PATH. Run on a host with R + lme4 + jsonlite.",
            file=sys.stderr,
        )
        return 2

    r_script = REPO_ROOT / "scripts" / "r_validation" / "validate_against_lme4.R"
    balanced_results: list[dict[str, object]] = []
    unbalanced_results: list[dict[str, object]] = []
    binary_results: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        for seed in range(2000, 2020):
            recs = _simulate(seed, n_i=16, n_t=2, n_r=2, n_j=2, binary=False)
            balanced_results.append(
                _run_case(
                    td,
                    r_script,
                    f"bal_{seed}",
                    recs,
                    ["i", "t", "j", "si", "st", "sj", "run", "e"],
                    "continuous",
                )
            )
        for seed in range(2500, 2505):
            recs = _simulate(seed, n_i=16, n_t=2, n_r=2, n_j=2, binary=False, drop_frac=0.10)
            unbalanced_results.append(
                _run_case(
                    td,
                    r_script,
                    f"unbal_{seed}",
                    recs,
                    ["i", "t", "si", "st", "run", "e"],
                    "continuous",
                )
            )
        for seed in range(3000, 3005):
            recs = _simulate(seed, n_i=20, n_t=2, n_r=2, n_j=1, binary=True)
            binary_results.append(
                _run_case(td, r_script, f"bin_{seed}", recs, ["i", "t", "si", "st"], "binary")
            )

    max_bal = max(float(r["max_vc_abs_diff"]) for r in balanced_results)  # type: ignore[arg-type]
    max_unbal = max(float(r["max_vc_abs_diff"]) for r in unbalanced_results)  # type: ignore[arg-type]
    max_bin = max(float(r["max_vc_abs_diff"]) for r in binary_results)  # type: ignore[arg-type]

    report = {
        "n_balanced_continuous_seeds": len(balanced_results),
        "n_unbalanced_continuous_seeds": len(unbalanced_results),
        "n_binary_seeds": len(binary_results),
        "max_vc_abs_diff_balanced_continuous": max_bal,
        "max_vc_abs_diff_unbalanced_continuous": max_unbal,
        "max_vc_abs_diff_binary": max_bin,
        "continuous_passed_tol_1e_3": max(max_bal, max_unbal) <= 1e-3,
        "binary_passed_tol_5e_2": max_bin <= 5e-2,
        "balanced_details": balanced_results,
        "unbalanced_details": unbalanced_results,
        "binary_details": binary_results,
    }
    out_path = REPO_ROOT / "docs" / "release_audit" / "r_lme4_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
