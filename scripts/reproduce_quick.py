#!/usr/bin/env python3
"""Deterministic CPU quick-reproduction pipeline for MENSURA (no GPU or gated data required)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Allow running directly without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mensura.allocation import AllocationBounds, EvaluationCostModel, optimize_allocation_for_mde
from mensura.comparison import compare_systems_paired
from mensura.core.config import make_rng
from mensura.estimators import fit_balanced_mom, fit_crossed_reml, run_parametric_bootstrap
from mensura.ingestion import build_manifest, verify_manifest, write_parquet
from mensura.power import summarize_power
from mensura.ppi import estimate_ppi_subset_mean
from mensura.reporting import EvalCard, plot_rho_sensitivity, plot_variance_decomposition
from mensura.schema import OutcomeType, ScoreRecord, export_json_schema


def generate_quick_fixture(seed: int = 2026) -> list[ScoreRecord]:
    """Generate a reproducible balanced crossed+nested synthetic dataset (n_s=2, n_i=24, n_t=2, n_r=2, n_j=2)."""
    rng = make_rng(seed)
    n_s, n_i, n_t, n_r, n_j = 2, 24, 2, 2, 2
    fixed = (0.55, 0.78)
    u_i = rng.normal(0.0, np.sqrt(0.30), size=(n_i,))
    u_si = rng.normal(0.0, np.sqrt(0.18), size=(n_s, n_i))
    u_st = rng.normal(0.0, np.sqrt(0.04), size=(n_s, n_t))
    u_sj = rng.normal(0.0, np.sqrt(0.05), size=(n_s, n_j))
    u_run = rng.normal(0.0, np.sqrt(0.12), size=(n_s, n_i, n_t, n_r))
    eps = rng.normal(0.0, np.sqrt(0.08), size=(n_s, n_i, n_t, n_r, n_j))

    recs: list[ScoreRecord] = []
    for s in range(n_s):
        for i in range(n_i):
            for t in range(n_t):
                for r in range(n_r):
                    for j in range(n_j):
                        y = float(
                            fixed[s]
                            + u_i[i]
                            + u_si[s, i]
                            + u_st[s, t]
                            + u_sj[s, j]
                            + u_run[s, i, t, r]
                            + eps[s, i, t, r, j]
                        )
                        recs.append(
                            ScoreRecord(
                                benchmark_id="mensura_synth_crossed_v1",
                                metric_name="rubric_score",
                                system_id=f"model_{s}",
                                item_id=f"item_{i:03d}",
                                template_id=f"tpl_{t}",
                                run_id=f"run_{r}",
                                judge_id=f"judge_{j}",
                                score=y,
                                outcome_type=OutcomeType.CONTINUOUS,
                                source_harness="synthetic_generator_v1",
                            )
                        )
    return recs


def main() -> int:
    parser = argparse.ArgumentParser(description="MENSURA CPU Quick Reproduction")
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "repro_quick_output"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Schema export & synthetic fixture + immutable manifest
    export_json_schema(out / "schema_v1.json")
    recs = generate_quick_fixture(seed=args.seed)
    pq_path = write_parquet(recs, out / "synth_crossed_v1.parquet")
    manifest = build_manifest(
        name="mensura_synth_crossed_v1",
        license_id="Apache-2.0",
        source_description="Deterministic CPU synthetic crossed+nested benchmark fixture (no external item text).",
        root_dir=out,
        file_paths=[pq_path],
        record_count=len(recs),
        contains_item_text=False,
        gated_source=False,
    )
    manifest_path = manifest.write(out / "synth_crossed_v1.manifest.json")
    m_errors = verify_manifest(manifest, out)
    if m_errors:
        raise RuntimeError(f"Manifest verification failed: {m_errors}")

    # 2. M3 + M4 Estimation (Balanced MoM + Crossed REML)
    comps = ["i", "t", "j", "si", "st", "sj", "run", "e"]
    mom = fit_balanced_mom(recs, components=comps)
    reml = fit_crossed_reml(recs, components=comps)
    boot = run_parametric_bootstrap(recs, mom, n_replicates=40, seed=args.seed + 1)

    # 3. M5 Paired Comparison & Power/MDE
    comp = compare_systems_paired(reml, "model_1", "model_0")
    pw = summarize_power(comp.se_rho0, delta=comp.delta_hat)

    # 4. M6 Classical Bounded Integer Allocation & PPI overlap example
    cost_model = EvaluationCostModel(cost_per_generation=0.04, cost_per_judge_call=0.01)
    alloc = optimize_allocation_for_mde(
        reml,
        cost_model,
        target_mde=0.50,
        bounds=AllocationBounds(
            min_i=20, max_i=120, step_i=20, min_t=1, max_t=4, min_r=1, max_r=3, min_j=1, max_j=4
        ),
    )

    rng_ppi = make_rng(args.seed + 2)
    f_all = rng_ppi.normal(0.65, 0.25, size=240)
    y_gold = 0.85 * f_all[:40] + rng_ppi.normal(0.10, 0.12, size=40)
    ppi_res = estimate_ppi_subset_mean(y_gold, f_all[:40], f_all[40:])

    # 5. M7 EvalCard JSON, Markdown & Plots
    card = EvalCard(
        title="MENSURA Quick Reproduction (Synthetic Crossed Fixture)",
        benchmark_id="mensura_synth_crossed_v1",
        metric_name="rubric_score",
        design_report=reml.design_report,
        estimation=reml,
        comparison=comp,
        power=pw,
        allocation=alloc,
        notes=(
            f"Balanced MoM and Crossed REML executed on n={len(recs)} records (seed={args.seed}).",
            f"Parametric bootstrap (MoM): {boot.n_converged}/{boot.n_replicates} converged.",
            f"PPI overlap demo: theta_hat={ppi_res.theta_hat:.4f}, SE={ppi_res.se:.4f}, overlap_cov={ppi_res.overlap_covariance:.6f}.",
            "Ordinal CLMM is UNAVAILABLE in v0.1.0; Binary GLMM and NumPyro/SVI are EXPERIMENTAL/UNAVAILABLE.",
        ),
    )
    card.write_json(out / "evalcard.json")
    card.write_markdown(out / "evalcard.md")
    plot_variance_decomposition(reml, out / "variance_decomposition.png")
    plot_rho_sensitivity(comp, out / "rho_sensitivity.png")

    summary = {
        "n_records": len(recs),
        "manifest_verified": True,
        "mom_vc": mom.variance_components,
        "reml_vc": reml.variance_components,
        "delta_hat": comp.delta_hat,
        "se_rho0": comp.se_rho0,
        "mde_exact": pw.mde_exact,
        "p_correct_sign": pw.p_correct_sign_at_delta,
        "allocation_feasible": alloc.feasible,
        "ppi_variance_reduction_ratio": ppi_res.variance_reduction_ratio,
        "manifest_file": manifest_path.name,
    }
    (out / "quick_repro_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
