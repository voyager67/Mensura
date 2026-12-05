#!/usr/bin/env python3
"""H-R2 Empirical Audit Harness: Cross-Family Variance-Component Transfer.

Fits M4 REML on >=3 disjoint model-family pairs evaluated on a common (i, t, r, j) grid,
projects MDE from every source pair to every target pair, and records relative MDE transfer
error and pass/fail against the preregistered tolerance (retaining negative/inconclusive results).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mensura.comparison import compute_paired_contrast_variance
from mensura.core.config import make_rng
from mensura.estimators import fit_crossed_reml
from mensura.power import mde_exact
from mensura.schema import OutcomeType, ScoreRecord


def _sim_pair(
    seed: int,
    n_i: int,
    n_t: int,
    n_r: int,
    n_j: int,
    vc: dict[str, float],
) -> list[ScoreRecord]:
    rng = make_rng(seed)
    u_i = rng.normal(0.0, np.sqrt(vc["i"]), size=(n_i,))
    u_si = rng.normal(0.0, np.sqrt(vc["si"]), size=(2, n_i))
    u_st = rng.normal(0.0, np.sqrt(vc["st"]), size=(2, n_t))
    u_sj = rng.normal(0.0, np.sqrt(vc["sj"]), size=(2, n_j))
    u_run = rng.normal(0.0, np.sqrt(vc["run"]), size=(2, n_i, n_t, n_r))
    eps = rng.normal(0.0, np.sqrt(vc["e"]), size=(2, n_i, n_t, n_r, n_j))
    recs: list[ScoreRecord] = []
    for s in range(2):
        for i in range(n_i):
            for t in range(n_t):
                for r in range(n_r):
                    for j in range(n_j):
                        y = float(
                            0.2 * s
                            + u_i[i]
                            + u_si[s, i]
                            + u_st[s, t]
                            + u_sj[s, j]
                            + u_run[s, i, t, r]
                            + eps[s, i, t, r, j]
                        )
                        recs.append(
                            ScoreRecord(
                                benchmark_id="hr2_synthetic_grid",
                                metric_name="score",
                                system_id=f"sys_{s}",
                                item_id=f"item_{i:03d}",
                                template_id=f"tpl_{t}",
                                run_id=f"run_{r}",
                                judge_id=f"jdg_{j}",
                                score=y,
                                outcome_type=OutcomeType.CONTINUOUS,
                            )
                        )
    return recs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run H-R2 Cross-Family Variance-Transfer Audit")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "experiments/configs/hr2_variance_transfer.yaml"),
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(REPO_ROOT / "experiments/H-R2/hr2_synthetic_results.json"),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    grid = cfg["common_grid"]
    n_i, n_t, n_r, n_j = int(grid["n_i"]), int(grid["n_t"]), int(grid["n_r"]), int(grid["n_j"])
    alpha = float(cfg["alpha"])
    power_target = float(cfg["power_target"])
    tol = float(cfg["transfer_tolerance_rel_mde"])
    comps = ["i", "si", "st", "sj", "run", "e"]

    fitted: dict[str, dict[str, object]] = {}
    for idx, fam in enumerate(cfg["synthetic_family_pairs"]):
        recs = _sim_pair(int(cfg["seed"]) + idx * 17, n_i, n_t, n_r, n_j, fam["true_vc"])
        fit = fit_crossed_reml(recs, components=comps)
        est_var, _ = compute_paired_contrast_variance(
            fit.variance_components, n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j
        )
        true_var, _ = compute_paired_contrast_variance(
            fam["true_vc"], n_i=n_i, n_t=n_t, n_r=n_r, n_j=n_j
        )
        fitted[fam["name"]] = {
            "estimated_vc": fit.variance_components,
            "estimated_mde": mde_exact(float(np.sqrt(est_var)), alpha=alpha, power_target=power_target),
            "true_mde": mde_exact(float(np.sqrt(true_var)), alpha=alpha, power_target=power_target),
        }

    names = list(fitted.keys())
    transfers: list[dict[str, object]] = []
    n_pass = 0
    for src in names:
        for dst in names:
            if src == dst:
                continue
            pred_mde = float(fitted[src]["estimated_mde"])  # type: ignore[arg-type]
            true_dst_mde = float(fitted[dst]["true_mde"])  # type: ignore[arg-type]
            rel_err = abs(pred_mde - true_dst_mde) / true_dst_mde
            passed = rel_err <= tol
            if passed:
                n_pass += 1
            transfers.append(
                {
                    "source_pair": src,
                    "target_pair": dst,
                    "predicted_mde": pred_mde,
                    "target_true_mde": true_dst_mde,
                    "relative_mde_error": rel_err,
                    "within_preregistered_tolerance": passed,
                }
            )

    payload = {
        "study_id": cfg["study_id"],
        "data_source": "synthetic_stress_test_only (not real LLM logs)",
        "common_grid": grid,
        "preregistered_tolerance_rel_mde": tol,
        "n_directed_transfers": len(transfers),
        "n_within_tolerance": n_pass,
        "transfer_pass_rate": n_pass / float(len(transfers)),
        "family_fits": fitted,
        "transfers": transfers,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
