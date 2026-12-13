"""MENSURA Command-Line Interface (Click) — Core + Platform Expansion."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click

from mensura import __version__
from mensura.agents import (
    AgentStep,
    AgentTrajectory,
    EnvironmentVersion,
    ToolCallRecord,
    summarize_agent_runs,
)
from mensura.allocation import (
    AllocationBounds,
    EvaluationCostModel,
    optimize_allocation_for_mde,
)
from mensura.annotation import AnnotationTask, AnnotationWorkspace
from mensura.ci import EvalCIConfig, evaluate_ci_gate
from mensura.comparison import compare_systems_paired
from mensura.core.errors import MensuraError
from mensura.core.registry import EvidenceStatus
from mensura.design import diagnose_design
from mensura.drift import MonitoringWindow, create_monitor
from mensura.efficiency import (
    PriceSheet,
    ResourceObservation,
    compute_pareto_frontier,
    summarize_efficiency,
)
from mensura.estimators import (
    fit_balanced_mom,
    fit_binary_glmm,
    fit_crossed_reml,
    is_bayesian_backend_available,
)
from mensura.ingestion import read_jsonl, read_parquet, write_jsonl
from mensura.integrity import build_benchmark_integrity_card
from mensura.judges import (
    PairwiseJudgment,
    calibrate_judge_against_gold,
    compute_cohens_kappa,
    estimate_position_bias,
)
from mensura.multimodal import score_temporal_iou, score_word_error_rate
from mensura.power import summarize_power
from mensura.reporting import EvalCard, plot_rho_sensitivity, plot_variance_decomposition
from mensura.schema import OutcomeType, ScoreRecord
from mensura.slices import analyze_slices
from mensura.traces import get_trace_tree, import_traces, trace_to_dataset
from mensura.workbench import (
    ExperimentRun,
    build_reproduction_bundle,
    verify_reproduction_bundle,
)


def _load_records(path: str) -> list[ScoreRecord]:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return read_parquet(p)
    return read_jsonl(p)


def _handle_error(exc: MensuraError) -> None:
    click.echo(exc.format_user_message(), err=True)
    sys.exit(exc.exit_code)


@click.group()
@click.version_option(version=__version__, prog_name="mensura")
def cli() -> None:
    """MENSURA: Measurement-theoretic AI evaluation & research-infrastructure CLI."""


# =============================================================================
# Core Baseline Commands (M1-M8 — Preserved Unchanged)
# =============================================================================


@cli.command()
def status() -> None:
    """Print evidence maturity labels for all MENSURA backends and subsystems."""
    table = {
        "schema_v1_and_io": EvidenceStatus.STABLE.value,
        "adapters_lm_eval_inspect_olmes_generic": EvidenceStatus.STABLE.value,
        "design_identifiability_diagnostics": EvidenceStatus.STABLE.value,
        "estimator_balanced_mom": EvidenceStatus.STABLE.value,
        "estimator_crossed_reml": EvidenceStatus.STABLE.value,
        "estimator_parametric_bootstrap_gaussian": EvidenceStatus.STABLE.value,
        "estimator_binary_glmm_laplace": EvidenceStatus.EXPERIMENTAL.value,
        "estimator_ordinal_clmm": EvidenceStatus.UNAVAILABLE.value,
        "estimator_numpyro_nuts_svi": (
            EvidenceStatus.EXPERIMENTAL.value
            if is_bayesian_backend_available()
            else EvidenceStatus.UNAVAILABLE.value
        ),
        "comparison_power_mde_p_correct_sign": EvidenceStatus.STABLE.value,
        "allocation_classical_dstudy_integer": EvidenceStatus.STABLE.value,
        "ppi_overlap_covariance": EvidenceStatus.STABLE.value,
        "sequential_independent_block_cs": EvidenceStatus.STABLE.value,
        "reporting_evalcard": EvidenceStatus.STABLE.value,
        # Platform Expansion Subsystems (B1-B12)
        "platform_metadata_store_rbac_jobs": EvidenceStatus.STABLE.value,
        "b1_trace_intelligence_otel_mlflow": EvidenceStatus.STABLE.value,
        "b2_driftwatch_monitoring": EvidenceStatus.STABLE.value,
        "b3_evalci_regression_gate": EvidenceStatus.STABLE.value,
        "b4_judgelab_reliability_calibration": EvidenceStatus.STABLE.value,
        "b5_benchmarkguard_integrity_leakage": EvidenceStatus.STABLE.value,
        "b6_humanreview_blind_annotation": EvidenceStatus.STABLE.value,
        "b7_agenteval_trajectory_sandbox": EvidenceStatus.STABLE.value,
        "b8_multimodal_artifacts_robustness": EvidenceStatus.STABLE.value,
        "b9_efficiency_cost_pareto": EvidenceStatus.STABLE.value,
        "b10_fairness_slices_multiplicity": EvidenceStatus.STABLE.value,
        "b11_b12_research_workbench_reports": EvidenceStatus.STABLE.value,
    }
    click.echo(json.dumps(table, indent=2, sort_keys=True))


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
def diagnose(input_path: str) -> None:
    """Run M3 design identifiability and structural-floor diagnostics."""
    try:
        recs = _load_records(input_path)
        _, report = diagnose_design(recs)
        click.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--backend", type=click.Choice(["reml", "mom", "glmm"]), default="reml")
@click.option("--components", type=str, default=None, help="Comma-separated variance components.")
def estimate(input_path: str, backend: str, components: str | None) -> None:
    """Run M3 gate + M4 variance-component estimation."""
    try:
        recs = _load_records(input_path)
        comp_list = [c.strip() for c in components.split(",") if c.strip()] if components else None
        if backend == "mom":
            res = fit_balanced_mom(recs, components=comp_list)
        elif backend == "reml":
            res = fit_crossed_reml(recs, components=comp_list)
        else:
            res = fit_binary_glmm(recs, components=comp_list)
        click.echo(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--system-a", required=True, type=str)
@click.option("--system-b", required=True, type=str)
@click.option("--backend", type=click.Choice(["reml", "mom"]), default="reml")
@click.option("--components", type=str, default=None)
@click.option("--output-dir", type=click.Path(), default=None)
def compare(
    input_path: str,
    system_a: str,
    system_b: str,
    backend: str,
    components: str | None,
    output_dir: str | None,
) -> None:
    """Run M3 -> M4 -> M5 paired comparison and optionally write an EvalCard."""
    try:
        recs = _load_records(input_path)
        comp_list = [c.strip() for c in components.split(",") if c.strip()] if components else None
        fit = (
            fit_balanced_mom(recs, components=comp_list)
            if backend == "mom"
            else fit_crossed_reml(recs, components=comp_list)
        )
        comp = compare_systems_paired(fit, system_a, system_b)
        pw = summarize_power(comp.se_rho0, delta=comp.delta_hat)
        card = EvalCard(
            title=f"{system_a} vs {system_b}",
            benchmark_id=recs[0].benchmark_id,
            metric_name=recs[0].metric_name,
            design_report=fit.design_report,
            estimation=fit,
            comparison=comp,
            power=pw,
        )
        if output_dir is not None:
            out = Path(output_dir)
            card.write_json(out / "evalcard.json")
            card.write_markdown(out / "evalcard.md")
            plot_variance_decomposition(fit, out / "variance_decomposition.png")
            plot_rho_sensitivity(comp, out / "rho_sensitivity.png")
        click.echo(json.dumps(card.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--target-mde", required=True, type=float)
@click.option("--cost-gen", default=0.05, type=float)
@click.option("--cost-judge", default=0.02, type=float)
@click.option("--max-items", default=100, type=int)
@click.option("--max-judges", default=4, type=int)
@click.option("--components", type=str, default=None)
def allocate(
    input_path: str,
    target_mde: float,
    cost_gen: float,
    cost_judge: float,
    max_items: int,
    max_judges: int,
    components: str | None,
) -> None:
    """Run M3 -> M4 -> M6 classical bounded integer D-study allocation."""
    try:
        recs = _load_records(input_path)
        comp_list = [c.strip() for c in components.split(",") if c.strip()] if components else None
        fit = fit_crossed_reml(recs, components=comp_list)
        cost = EvaluationCostModel(cost_per_generation=cost_gen, cost_per_judge_call=cost_judge)
        bounds = AllocationBounds(
            min_i=10, max_i=max_items, step_i=10, max_t=1, max_r=3, max_j=max_judges
        )
        alloc = optimize_allocation_for_mde(fit, cost, target_mde=target_mde, bounds=bounds)
        click.echo(json.dumps(alloc.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@cli.command()
@click.option("--host", default="127.0.0.1", type=str, help="Bind host (default localhost).")
@click.option("--port", default=8000, type=int, help="Bind port.")
def serve(host: str, port: int) -> None:
    """Launch the MENSURA FastAPI service and multi-view research dashboard."""
    try:
        import uvicorn
    except ImportError:
        click.echo('Install API extras first: pip install "mensura[api]"', err=True)
        sys.exit(7)
    from mensura.api.service import create_app

    uvicorn.run(create_app(), host=host, port=port)


# =============================================================================
# B1: Trace Intelligence CLI (`mensura traces ...`)
# =============================================================================


@cli.group()
def traces() -> None:
    """B1: OpenTelemetry GenAI / MLflow trace import, inspection, and dataset conversion."""


@traces.command("import")
@click.argument("source_path", type=click.Path(exists=True))
@click.option(
    "--payload-policy",
    type=click.Choice(["metadata_only", "redacted", "full"]),
    default="redacted",
)
def traces_import(source_path: str, payload_policy: str) -> None:
    """Import OTLP JSON, MLflow trace export, or JSONL spans."""
    try:
        spans = import_traces(source_path, payload_policy=payload_policy)
        click.echo(
            json.dumps(
                {
                    "n_spans": len(spans),
                    "trace_ids": sorted({s.trace_id for s in spans}),
                    "payload_policy": payload_policy,
                    "spans": [s.to_dict() for s in spans[:20]],
                },
                indent=2,
                sort_keys=True,
            )
        )
    except MensuraError as exc:
        _handle_error(exc)


@traces.command("inspect")
@click.argument("source_path", type=click.Path(exists=True))
@click.option("--trace-id", required=True, type=str)
def traces_inspect(source_path: str, trace_id: str) -> None:
    """Reconstruct trace tree, critical path, token/cost totals, and error waterfall."""
    try:
        spans = import_traces(source_path, payload_policy="redacted")
        tree = get_trace_tree(spans, trace_id)
        click.echo(json.dumps(tree.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@traces.command("to-dataset")
@click.argument("source_path", type=click.Path(exists=True))
@click.option("--benchmark-id", required=True, type=str)
@click.option("--metric-name", default="trace_ok_score", type=str)
@click.option("--output", required=True, type=click.Path())
def traces_to_dataset_cmd(
    source_path: str, benchmark_id: str, metric_name: str, output: str
) -> None:
    """Convert imported traces into ScoreRecord v1 JSONL with reversible provenance."""
    try:
        spans = import_traces(source_path, payload_policy="redacted")
        recs = trace_to_dataset(
            spans,
            benchmark_id=benchmark_id,
            metric_name=metric_name,
            scorer_fn=lambda sp: 1.0 if sp.status == "ok" else 0.0,
            outcome_type=OutcomeType.BINARY,
        )
        write_jsonl(recs, output)
        click.echo(json.dumps({"n_records": len(recs), "output": str(output)}, indent=2))
    except MensuraError as exc:
        _handle_error(exc)


# =============================================================================
# B2: DriftWatch Monitoring CLI (`mensura monitor ...`)
# =============================================================================


@cli.group()
def monitor() -> None:
    """B2: Longitudinal drift monitoring and alert evaluation."""


@monitor.command("check")
@click.argument("baseline_json", type=click.Path(exists=True))
@click.argument("current_json", type=click.Path(exists=True))
@click.option("--monitor-id", default="default_monitor", type=str)
@click.option("--min-samples", default=20, type=int)
def monitor_check(baseline_json: str, current_json: str, monitor_id: str, min_samples: int) -> None:
    """Evaluate a current monitoring window against a baseline window JSON."""
    b = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
    c = json.loads(Path(current_json).read_text(encoding="utf-8"))
    base_win = MonitoringWindow(
        window_id=b["window_id"],
        start_utc=b["start_utc"],
        end_utc=b["end_utc"],
        model_version=b["model_version"],
        benchmark_version=b["benchmark_version"],
        metric_name=b["metric_name"],
        scores=tuple(float(x) for x in b["scores"]),
        higher_is_better=bool(b.get("higher_is_better", True)),
    )
    curr_win = MonitoringWindow(
        window_id=c["window_id"],
        start_utc=c["start_utc"],
        end_utc=c["end_utc"],
        model_version=c["model_version"],
        benchmark_version=c["benchmark_version"],
        metric_name=c["metric_name"],
        scores=tuple(float(x) for x in c["scores"]),
        higher_is_better=bool(c.get("higher_is_better", True)),
    )
    mon = create_monitor(monitor_id, base_win, min_samples=min_samples)
    mon.ingest_window(curr_win)
    out = mon.run_drift_checks()
    click.echo(json.dumps(out, indent=2, sort_keys=True))


# =============================================================================
# B3: EvalCI Regression Gate CLI (`mensura ci ...`)
# =============================================================================


@cli.group("ci")
def ci_group() -> None:
    """B3: Power-aware CI/CD regression gate with deterministic exit codes."""


@ci_group.command("run")
@click.option("--baseline", required=True, type=click.Path(exists=True))
@click.option("--candidate", required=True, type=click.Path(exists=True))
@click.option("--metric", required=True, type=str)
@click.option("--margin", default=0.05, type=float)
@click.option("--alpha", default=0.05, type=float)
@click.option("--min-items", default=15, type=int)
@click.option("--output-dir", default=None, type=click.Path())
def ci_run(
    baseline: str,
    candidate: str,
    metric: str,
    margin: float,
    alpha: float,
    min_items: int,
    output_dir: str | None,
) -> None:
    """Evaluate baseline vs candidate ScoreRecords and exit with deterministic gate code."""
    base_recs = _load_records(baseline)
    cand_recs = _load_records(candidate)
    cfg = EvalCIConfig(
        primary_metric=metric,
        non_inferiority_margin=margin,
        alpha=alpha,
        min_paired_items=min_items,
    )
    res = evaluate_ci_gate(base_recs, cand_recs, cfg, output_dir=output_dir)
    click.echo(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    sys.exit(res.exit_code)


# =============================================================================
# B4: JudgeLab CLI (`mensura judge ...`)
# =============================================================================


@cli.group()
def judge() -> None:
    """B4: Judge reliability, position-bias audit, and held-out calibration."""


@judge.command("audit")
@click.argument("input_json", type=click.Path(exists=True))
def judge_audit(input_json: str) -> None:
    """Run Cohen's kappa, position-bias audit, and/or held-out calibration from JSON."""
    payload = json.loads(Path(input_json).read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    if "rater_a" in payload and "rater_b" in payload:
        out["cohens_kappa"] = compute_cohens_kappa(payload["rater_a"], payload["rater_b"])
    if "judgments" in payload:
        judgments = [PairwiseJudgment(**j) for j in payload["judgments"]]
        out["position_bias"] = estimate_position_bias(judgments)
    if "judge_probs" in payload and "gold_labels" in payload:
        out["calibration"] = calibrate_judge_against_gold(
            payload["judge_probs"], payload["gold_labels"]
        )
    click.echo(json.dumps(out, indent=2, sort_keys=True))


# =============================================================================
# B5: BenchmarkGuard CLI (`mensura benchmark ...`)
# =============================================================================


@cli.group()
def benchmark() -> None:
    """B5: Benchmark deduplication, split leakage, and contamination integrity cards."""


@benchmark.command("audit")
@click.argument("items_json", type=click.Path(exists=True))
@click.option("--benchmark-id", required=True, type=str)
@click.option("--version", default="1.0", type=str)
@click.option("--license-id", default="Apache-2.0", type=str)
def benchmark_audit(items_json: str, benchmark_id: str, version: str, license_id: str) -> None:
    """Build a BenchmarkIntegrityCard (fingerprints only, zero raw item text)."""
    items = json.loads(Path(items_json).read_text(encoding="utf-8"))
    card = build_benchmark_integrity_card(
        benchmark_id=benchmark_id, version=version, license_id=license_id, items=items
    )
    click.echo(json.dumps(card.to_dict(), indent=2, sort_keys=True))


# =============================================================================
# B6: HumanReview CLI (`mensura human-review ...`)
# =============================================================================


@cli.group("human-review")
def human_review() -> None:
    """B6: Blind human annotation, disagreement queue, adjudication, and export."""


@human_review.command("summary")
@click.argument("tasks_json", type=click.Path(exists=True))
@click.option("--project-id", default="proj_default", type=str)
def human_review_summary(tasks_json: str, project_id: str) -> None:
    """Load annotation tasks into a blind workspace and inspect assignment plan."""
    data = json.loads(Path(tasks_json).read_text(encoding="utf-8"))
    ws = AnnotationWorkspace(
        project_id=project_id,
        benchmark_id=data.get("benchmark_id", "bench"),
        metric_name=data.get("metric_name", "human_score"),
        rubric_version=data.get("rubric_version", "v1"),
    )
    ws.add_tasks([AnnotationTask(**t) for t in data.get("tasks", [])])
    annotators = data.get("annotators", ["ann_1", "ann_2"])
    assignments = ws.create_balanced_assignments(
        annotators, overlap_per_task=min(2, len(annotators))
    )
    click.echo(
        json.dumps(
            {
                "project_id": project_id,
                "n_tasks": len(ws.tasks),
                "n_assignments": len(assignments),
            },
            indent=2,
            sort_keys=True,
        )
    )


# =============================================================================
# B7: AgentEval CLI (`mensura agent ...`)
# =============================================================================


@cli.group()
def agent() -> None:
    """B7: Agent trajectory evaluation, failure taxonomy, and sandbox execution."""


@agent.command("evaluate")
@click.argument("trajectories_json", type=click.Path(exists=True))
def agent_evaluate(trajectories_json: str) -> None:
    """Evaluate agent trajectories JSON and output summary + failure taxonomy."""
    raw = json.loads(Path(trajectories_json).read_text(encoding="utf-8"))
    trajs: list[AgentTrajectory] = []
    for t in raw:
        env = EnvironmentVersion(**t["environment"])
        steps = tuple(
            AgentStep(
                step_index=s["step_index"],
                action_type=s["action_type"],
                tool_call=ToolCallRecord(**s["tool_call"]) if s.get("tool_call") else None,
                constraint_violated=bool(s.get("constraint_violated", False)),
                recovered_from_error=bool(s.get("recovered_from_error", False)),
                tokens=int(s.get("tokens", 0)),
                cost_usd=float(s.get("cost_usd", 0.0)),
                latency_ms=float(s.get("latency_ms", 0.0)),
            )
            for s in t["steps"]
        )
        trajs.append(
            AgentTrajectory(
                run_id=t["run_id"],
                agent_id=t["agent_id"],
                task_id=t["task_id"],
                environment=env,
                steps=steps,
                task_completed=bool(t["task_completed"]),
                partial_score=float(t.get("partial_score", 0.0)),
                timed_out=bool(t.get("timed_out", False)),
                loop_detected=bool(t.get("loop_detected", False)),
            )
        )
    click.echo(json.dumps(summarize_agent_runs(trajs), indent=2, sort_keys=True))


# =============================================================================
# B8: Multimodal CLI (`mensura multimodal ...`)
# =============================================================================


@cli.group()
def multimodal() -> None:
    """B8: Multimodal evaluation metrics (WER, temporal IoU, cross-modal checks)."""


@multimodal.command("wer")
@click.option("--reference", required=True, type=str)
@click.option("--hypothesis", required=True, type=str)
def multimodal_wer(reference: str, hypothesis: str) -> None:
    """Compute Word Error Rate (WER) between reference and hypothesis strings."""
    click.echo(json.dumps({"wer": score_word_error_rate(reference, hypothesis)}, indent=2))


@multimodal.command("temporal-iou")
@click.option("--pred", required=True, nargs=2, type=float)
@click.option("--true", "true_iv", required=True, nargs=2, type=float)
def multimodal_tiou(pred: tuple[float, float], true_iv: tuple[float, float]) -> None:
    """Compute temporal IoU between predicted and ground-truth intervals."""
    click.echo(json.dumps({"temporal_iou": score_temporal_iou(pred, true_iv)}, indent=2))


# =============================================================================
# B9: Efficiency & Pareto CLI (`mensura efficiency ...`)
# =============================================================================


@cli.group()
def efficiency() -> None:
    """B9: Latency/throughput/cost summaries and quality-cost-latency Pareto frontier."""


@efficiency.command("summarize")
@click.argument("observations_json", type=click.Path(exists=True))
def efficiency_summarize(observations_json: str) -> None:
    """Summarize resource observations and compute Pareto frontier."""
    raw = json.loads(Path(observations_json).read_text(encoding="utf-8"))
    price_sheet = PriceSheet(**raw["price_sheet"]) if raw.get("price_sheet") else None
    obs = [ResourceObservation(**o) for o in raw["observations"]]
    summary = summarize_efficiency(obs, price_sheet=price_sheet)
    if raw.get("pareto_points"):
        summary["pareto_frontier"] = compute_pareto_frontier(raw["pareto_points"])
    click.echo(json.dumps(summary, indent=2, sort_keys=True))


# =============================================================================
# B10: Fairness & Slices CLI (`mensura slices ...`)
# =============================================================================


@cli.group("slices")
def slices_group() -> None:
    """B10: Stratified slice analysis with small-cell suppression & multiplicity control."""


@slices_group.command("analyze")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--columns", required=True, type=str, help="Comma-separated metadata keys.")
@click.option("--min-cell", default=10, type=int)
@click.option("--multiplicity", type=click.Choice(["bh", "bonferroni"]), default="bh")
def slices_analyze(input_path: str, columns: str, min_cell: int, multiplicity: str) -> None:
    """Run stratified subgroup/slice analysis on ScoreRecords."""
    recs = _load_records(input_path)
    cols = [c.strip() for c in columns.split(",") if c.strip()]
    out = analyze_slices(
        recs, slice_columns=cols, min_cell_count=min_cell, multiplicity=multiplicity
    )
    click.echo(json.dumps(out, indent=2, sort_keys=True))


# =============================================================================
# B11 & B12: Experiment Workbench & Reports CLI (`mensura experiment`, `mensura report`)
# =============================================================================


@cli.group()
def experiment() -> None:
    """B11: Immutable experiment tracking and reproduction bundle verification."""


@experiment.command("verify-bundle")
@click.argument("bundle_json", type=click.Path(exists=True))
@click.option("--input-root", required=True, type=click.Path(exists=True))
def experiment_verify_bundle(bundle_json: str, input_root: str) -> None:
    """Verify SHA-256 integrity of a MENSURA reproduction bundle."""
    errors = verify_reproduction_bundle(bundle_json, input_root)
    click.echo(json.dumps({"valid": len(errors) == 0, "errors": errors}, indent=2))
    if errors:
        sys.exit(2)


@cli.group()
def report() -> None:
    """B12: HTML/JSON reproduction and evaluation report generation."""


@report.command("bundle")
@click.option("--run-id", required=True, type=str)
@click.option("--name", required=True, type=str)
@click.option("--model-id", required=True, type=str)
@click.option("--benchmark-id", required=True, type=str)
@click.option("--metric", default="score", type=str)
@click.option("--output-dir", required=True, type=click.Path())
def report_bundle(
    run_id: str, name: str, model_id: str, benchmark_id: str, metric: str, output_dir: str
) -> None:
    """Build a standalone JSON + HTML reproduction bundle for an experiment run."""
    exp = ExperimentRun(
        run_id=run_id,
        name=name,
        model_id=model_id,
        benchmark_id=benchmark_id,
        config={"primary_metric": metric},
        preregistered_primary_metric=metric,
        seed=42,
        data_hash="unspecified",
        code_commit="local",
        status="completed",
    )
    bundle = build_reproduction_bundle(
        bundle_dir=output_dir,
        experiment=exp,
        input_files=[],
        commands=[f"mensura report bundle --run-id {run_id}"],
    )
    click.echo(json.dumps(bundle, indent=2, sort_keys=True))


if __name__ == "__main__":
    cli()
