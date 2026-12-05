#!/usr/bin/env python3
"""H-R1 Empirical Audit Harness: Design-Repair Cost Distribution.

Evaluates M3 identifiability blockers and minimal repair-cost multipliers across
common evaluation-log design archetypes (or a user-supplied real Parquet dataset).
Clearly distinguishes synthetic archetype audits from real-benchmark measurements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mensura.allocation.cost import EvaluationCostModel
from mensura.design import diagnose_design
from mensura.design.repair import plan_minimal_identifiability_repair
from mensura.ingestion import read_parquet
from mensura.schema import OutcomeType, ScoreRecord


def _build_archetype_records(n_s: int, n_i: int, n_t: int, n_r: int, n_j: int) -> list[ScoreRecord]:
    recs: list[ScoreRecord] = []
    for s in range(n_s):
        for i in range(n_i):
            for t in range(n_t):
                for r in range(n_r):
                    for j in range(n_j):
                        recs.append(
                            ScoreRecord(
                                benchmark_id="hr1_synthetic_archetype",
                                metric_name="score",
                                system_id=f"s{s}",
                                item_id=f"i{i:03d}",
                                template_id=f"t{t}" if n_t > 1 else None,
                                run_id=f"r{r}" if n_r > 1 else None,
                                judge_id=f"j{j}" if n_j > 1 else None,
                                score=0.5,
                                outcome_type=OutcomeType.CONTINUOUS,
                            )
                        )
    return recs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run H-R1 Design-Repair Cost Audit")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "experiments/configs/hr1_repair_cost.yaml"),
    )
    parser.add_argument("--input-parquet", type=str, default=None)
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(REPO_ROOT / "experiments/H-R1/hr1_synthetic_results.json"),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cm_cfg = cfg["cost_model"]
    cost_model = EvaluationCostModel(
        cost_per_generation=float(cm_cfg["cost_per_generation"]),
        cost_per_judge_call=float(cm_cfg["cost_per_judge_call"]),
        fixed_cost=float(cm_cfg.get("fixed_cost", 0.0)),
    )
    target_comps = tuple(cfg["target_components"])

    results: list[dict[str, object]] = []
    data_source = "real_parquet" if args.input_parquet else "synthetic_archetypes_only"

    if args.input_parquet:
        recs = read_parquet(args.input_parquet)
        _, diag = diagnose_design(recs)
        plan = plan_minimal_identifiability_repair(diag, cost_model, target_components=target_comps)
        results.append({"name": Path(args.input_parquet).stem, "repair_plan": plan.to_dict()})
    else:
        for arch in cfg["synthetic_archetypes"]:
            recs = _build_archetype_records(
                int(arch["n_s"]),
                int(arch["n_i"]),
                int(arch["n_t"]),
                int(arch["n_r"]),
                int(arch["n_j"]),
            )
            _, diag = diagnose_design(recs)
            plan = plan_minimal_identifiability_repair(
                diag, cost_model, target_components=target_comps
            )
            results.append({"name": arch["name"], "repair_plan": plan.to_dict()})

    payload = {
        "study_id": cfg["study_id"],
        "data_source": data_source,
        "target_components": list(target_comps),
        "results": results,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
