"""Secure FastAPI service and multi-view research dashboard backend for MENSURA (M7 + Expansion).

Security & sandboxing invariants:
- No arbitrary server-side filesystem path reads or writes. All datasets/traces are uploaded
  in-memory via validated JSON/JSONL payloads or the built-in synthetic fixture loader.
- Strict payload size cap (`MAX_UPLOAD_BYTES`, default 5 MiB) and record count cap.
- Automatic secret and absolute local path redaction on all responses and EvalCards.
- Enforces M3 identifiability gates, M4->M5 validation gates, ordinal UNAVAILABLE errors,
  and RBAC + audit trail logging via SQLite MetadataStore.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from mensura import __version__
from mensura.agents import (
    AgentStep,
    AgentTrajectory,
    EnvironmentVersion,
    ToolCallRecord,
    summarize_agent_runs,
)
from mensura.allocation import AllocationBounds, EvaluationCostModel, optimize_allocation_for_mde
from mensura.ci import EvalCIConfig, evaluate_ci_gate
from mensura.comparison import compare_systems_paired
from mensura.core.errors import (
    DesignIdentifiabilityError,
    FeatureUnavailableError,
    MensuraError,
    ValidationGateError,
)
from mensura.core.logging import redact_text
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
from mensura.integrity import build_benchmark_integrity_card
from mensura.judges import (
    PairwiseJudgment,
    calibrate_judge_against_gold,
    compute_cohens_kappa,
    estimate_position_bias,
)
from mensura.platform import (
    DEFAULT_PLUGIN_REGISTRY,
    Actor,
    MetadataStore,
    PermissionErrorMensura,
    Role,
    require_permission,
)
from mensura.power import summarize_power
from mensura.reporting import EvalCard, plot_rho_sensitivity, plot_variance_decomposition
from mensura.schema import OutcomeType, ScoreRecord, validate_records
from mensura.slices import analyze_slices
from mensura.traces import SpanRecord, get_trace_tree, import_traces

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB hard cap
MAX_RECORDS = 10_000
_DASHBOARD_PATH = Path(__file__).parent / "dashboard.html"


def _redact_payload(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {str(k): _redact_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_redact_payload(v) for v in obj]
    return obj


def _render_plot_b64(plot_fn: Any, arg: Any) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "plot.png"
        plot_fn(arg, p)
        return base64.b64encode(p.read_bytes()).decode("ascii")


def _extract_actor(request: Request) -> Actor:
    raw_role = request.headers.get("X-Mensura-Role", "researcher").strip().lower()
    actor_id = request.headers.get("X-Mensura-Actor", "local_user").strip() or "local_user"
    try:
        role = Role(raw_role)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid X-Mensura-Role header: {raw_role!r}. Expected one of {[r.value for r in Role]}.",
        ) from exc
    return Actor(actor_id=actor_id, role=role)


def create_app(*, db_path: str | Path | None = None) -> FastAPI:
    """Create a configured, self-contained MENSURA FastAPI application."""
    app = FastAPI(
        title="MENSURA Evaluation Measurement & Platform API",
        version=__version__,
        description="Measurement-theoretic evaluation infrastructure API & multi-view research dashboard.",
    )

    resolved_db = db_path if db_path is not None else os.environ.get("MENSURA_DB_PATH", ":memory:")
    @app.exception_handler(PermissionErrorMensura)
    async def _perm_err(_request: Request, exc: PermissionErrorMensura) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": redact_text(exc.format_user_message())})

    @app.exception_handler(FeatureUnavailableError)
    async def _unavail_err(_request: Request, exc: FeatureUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=501, content={"detail": redact_text(exc.format_user_message())})

    @app.exception_handler(DesignIdentifiabilityError)
    async def _design_err(_request: Request, exc: DesignIdentifiabilityError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": redact_text(exc.format_user_message())})

    @app.exception_handler(ValidationGateError)
    async def _gate_err(_request: Request, exc: ValidationGateError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": redact_text(exc.format_user_message())})

    @app.exception_handler(MensuraError)
    async def _mensura_err(_request: Request, exc: MensuraError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": redact_text(exc.format_user_message())})

    @app.exception_handler(json.JSONDecodeError)
    async def _json_err(_request: Request, exc: json.JSONDecodeError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": redact_text(f"Invalid JSON payload: {exc}")})

    @app.exception_handler(KeyError)
    async def _key_err(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": redact_text(f"Missing required field: {exc}")})

    @app.exception_handler(ValueError)
    async def _val_err(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": redact_text(str(exc))})

    @app.exception_handler(TypeError)
    async def _type_err(_request: Request, exc: TypeError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": redact_text(str(exc))})

    store = MetadataStore(db_path=resolved_db)
    store.migrate_up()
    if store._conn.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0] == 0:
        store.create_workspace("Default Research Workspace", "system")

    # In-memory session stores (no arbitrary filesystem persistence)
    datasets: dict[str, dict[str, Any]] = {}
    experiments: list[dict[str, Any]] = []
    trace_spans: list[SpanRecord] = []

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        if not _DASHBOARD_PATH.exists():
            return HTMLResponse("<h1>MENSURA Dashboard asset missing</h1>", status_code=500)
        return HTMLResponse(_DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "schema_version": store.current_schema_version(),
            "backends": {
                "balanced_mom": EvidenceStatus.STABLE.value,
                "crossed_reml": EvidenceStatus.STABLE.value,
                "binary_glmm_laplace": EvidenceStatus.EXPERIMENTAL.value,
                "ordinal_clmm": EvidenceStatus.UNAVAILABLE.value,
                "numpyro_nuts_svi": (
                    EvidenceStatus.EXPERIMENTAL.value
                    if is_bayesian_backend_available()
                    else EvidenceStatus.UNAVAILABLE.value
                ),
            },
            "platform_modules": [
                "traces",
                "drift",
                "ci",
                "judges",
                "integrity",
                "annotation",
                "agents",
                "multimodal",
                "efficiency",
                "slices",
                "workbench",
            ],
        }

    # -------------------------------------------------------------------------
    # Core Baseline Endpoints (Preserved 100% Compatible)
    # -------------------------------------------------------------------------

    @app.post("/api/datasets/import")
    async def import_dataset(request: Request) -> JSONResponse:
        body = await request.body()
        if len(body) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Payload exceeds maximum upload limit ({MAX_UPLOAD_BYTES} bytes).",
            )
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
            raise HTTPException(
                status_code=400,
                detail="Request body must be a JSON object with a `records` list.",
            )
        raw_records = payload["records"]
        if len(raw_records) == 0 or len(raw_records) > MAX_RECORDS:
            raise HTTPException(
                status_code=400,
                detail=f"Record count must be between 1 and {MAX_RECORDS}, got {len(raw_records)}.",
            )

        try:
            validated = validate_records(raw_records)
        except MensuraError as exc:
            raise HTTPException(status_code=422, detail=redact_text(exc.format_user_message())) from exc

        dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
        name = redact_text(str(payload.get("name") or dataset_id))
        _, diag = diagnose_design(validated)

        lossy_flags = sorted({flag for r in validated for flag in r.lossy_source_flags})
        datasets[dataset_id] = {
            "dataset_id": dataset_id,
            "name": name,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "records": validated,
            "diagnostics": diag,
            "lossy_source_flags": lossy_flags,
        }
        return JSONResponse(
            _redact_payload(
                {
                    "dataset_id": dataset_id,
                    "name": name,
                    "n_records": len(validated),
                    "outcome_types": list(diag.outcome_types),
                    "missing_facets": list(diag.missing_facets),
                    "lossy_source_flags": lossy_flags,
                    "design_diagnostics": diag.to_dict(),
                }
            )
        )

    @app.post("/api/datasets/sample")
    def load_sample_dataset() -> JSONResponse:
        """Load deterministic CPU synthetic fixture into memory for immediate dashboard exploration."""
        import numpy as np

        from mensura.core.config import make_rng

        rng = make_rng(2026)
        n_s, n_i, n_t, n_r, n_j = 2, 16, 2, 2, 2
        u_i = rng.normal(0.0, np.sqrt(0.30), size=(n_i,))
        u_si = rng.normal(0.0, np.sqrt(0.18), size=(n_s, n_i))
        u_st = rng.normal(0.0, np.sqrt(0.04), size=(n_s, n_t))
        u_sj = rng.normal(0.0, np.sqrt(0.05), size=(n_s, n_j))
        u_run = rng.normal(0.0, np.sqrt(0.12), size=(n_s, n_i, n_t, n_r))
        eps = rng.normal(0.0, np.sqrt(0.08), size=(n_s, n_i, n_t, n_r, n_j))
        recs: list[ScoreRecord] = []
        domains = ("coding", "reasoning", "math", "writing")
        for s in range(n_s):
            for i in range(n_i):
                for t in range(n_t):
                    for r in range(n_r):
                        for j in range(n_j):
                            recs.append(
                                ScoreRecord(
                                    benchmark_id="mensura_dashboard_sample",
                                    metric_name="rubric_score",
                                    system_id=f"model_{s}",
                                    item_id=f"item_{i:03d}",
                                    template_id=f"tpl_{t}",
                                    run_id=f"run_{r}",
                                    judge_id=f"judge_{j}",
                                    score=float(
                                        (0.55 if s == 0 else 0.78)
                                        + u_i[i]
                                        + u_si[s, i]
                                        + u_st[s, t]
                                        + u_sj[s, j]
                                        + u_run[s, i, t, r]
                                        + eps[s, i, t, r, j]
                                    ),
                                    outcome_type=OutcomeType.CONTINUOUS,
                                    source_harness="synthetic_sample",
                                    metadata={"domain": domains[i % len(domains)]},
                                )
                            )
        dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
        _, diag = diagnose_design(recs)
        datasets[dataset_id] = {
            "dataset_id": dataset_id,
            "name": "Synthetic Crossed Sample (seed=2026)",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "records": recs,
            "diagnostics": diag,
            "lossy_source_flags": [],
        }
        return JSONResponse(
            {
                "dataset_id": dataset_id,
                "name": datasets[dataset_id]["name"],
                "n_records": len(recs),
                "design_diagnostics": diag.to_dict(),
            }
        )

    @app.get("/api/datasets/{dataset_id}/diagnose")
    def get_diagnostics(dataset_id: str) -> JSONResponse:
        entry = datasets.get(dataset_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")
        return JSONResponse(_redact_payload(entry["diagnostics"].to_dict()))

    @app.post("/api/analyze")
    async def run_analysis(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

        dataset_id = str(body.get("dataset_id", ""))
        entry = datasets.get(dataset_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")

        recs: list[ScoreRecord] = entry["records"]
        backend = str(body.get("backend", "reml"))
        components = body.get("components")
        system_a = body.get("system_a")
        system_b = body.get("system_b")
        target_mde = body.get("target_mde")
        allow_exp = bool(body.get("allow_experimental", False))

        try:
            if backend == "mom":
                fit = fit_balanced_mom(recs, components=components)
            elif backend == "reml":
                fit = fit_crossed_reml(recs, components=components)
            elif backend == "glmm":
                fit = fit_binary_glmm(recs, components=components)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported backend: {backend!r}")

            systems = sorted(fit.fixed_effects.keys())
            sa = str(system_a or (systems[1] if len(systems) > 1 else systems[0]))
            sb = str(system_b or systems[0])

            comp = None
            pw = None
            alloc = None
            rho_plot_b64 = None
            if len(systems) >= 2 and sa != sb:
                comp = compare_systems_paired(fit, sa, sb, allow_experimental=allow_exp)
                pw = summarize_power(comp.se_rho0, delta=comp.delta_hat)
                rho_plot_b64 = _render_plot_b64(plot_rho_sensitivity, comp)

            if target_mde is not None:
                cm = EvaluationCostModel(
                    cost_per_generation=float(body.get("cost_per_generation", 0.04)),
                    cost_per_judge_call=float(body.get("cost_per_judge_call", 0.01)),
                )
                alloc = optimize_allocation_for_mde(
                    fit,
                    cm,
                    target_mde=float(target_mde),
                    bounds=AllocationBounds(min_i=10, max_i=120, step_i=10, max_t=4, max_r=3, max_j=4),
                    allow_experimental=allow_exp,
                )

            card = EvalCard(
                title=f"{entry['name']} ({sa} vs {sb})",
                benchmark_id=recs[0].benchmark_id,
                metric_name=recs[0].metric_name,
                design_report=fit.design_report,
                estimation=fit,
                comparison=comp,
                power=pw,
                allocation=alloc,
            )
            vc_plot_b64 = _render_plot_b64(plot_variance_decomposition, fit)
            exp_id = f"exp_{uuid.uuid4().hex[:10]}"
            exp_record = {
                "experiment_id": exp_id,
                "dataset_id": dataset_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "backend": fit.backend_name,
                "evidence_status": fit.evidence_status.value,
                "n_obs": fit.n_obs,
                "evalcard": card.to_dict(),
                "evalcard_markdown": card.render_markdown(),
                "plots_png_base64": {
                    "variance_decomposition": vc_plot_b64,
                    "rho_sensitivity": rho_plot_b64,
                },
            }
            experiments.append(exp_record)
            return JSONResponse(_redact_payload(exp_record))

        except FeatureUnavailableError as exc:
            raise HTTPException(status_code=501, detail=redact_text(exc.format_user_message())) from exc
        except (DesignIdentifiabilityError, ValidationGateError) as exc:
            raise HTTPException(status_code=422, detail=redact_text(exc.format_user_message())) from exc
        except MensuraError as exc:
            raise HTTPException(status_code=400, detail=redact_text(exc.format_user_message())) from exc

    @app.get("/api/experiments")
    def list_experiments() -> JSONResponse:
        summary = [
            {
                "experiment_id": e["experiment_id"],
                "dataset_id": e["dataset_id"],
                "timestamp_utc": e["timestamp_utc"],
                "backend": e["backend"],
                "evidence_status": e["evidence_status"],
                "n_obs": e["n_obs"],
            }
            for e in experiments
        ]
        return JSONResponse({"experiments": summary})

    # -------------------------------------------------------------------------
    # Platform Expansion Endpoints (RBAC, Audit, B1-B12)
    # -------------------------------------------------------------------------

    @app.get("/api/audit")
    def get_audit_log(request: Request, limit: int = 50) -> JSONResponse:
        actor = _extract_actor(request)
        try:
            require_permission(
                actor, "audit:read", resource_type="audit_log", audit_store=store
            )
        except PermissionErrorMensura as exc:
            raise HTTPException(status_code=403, detail=exc.format_user_message()) from exc
        return JSONResponse({"events": store.list_audit_events(limit=min(limit, 200))})

    @app.post("/api/workspaces")
    async def create_workspace_endpoint(request: Request) -> JSONResponse:
        actor = _extract_actor(request)
        try:
            require_permission(
                actor, "workspace:manage", resource_type="workspace", audit_store=store
            )
        except PermissionErrorMensura as exc:
            raise HTTPException(status_code=403, detail=exc.format_user_message()) from exc
        body = await request.json()
        name = redact_text(str(body.get("name") or f"Workspace {uuid.uuid4().hex[:6]}"))
        created = store.create_workspace(name, actor.actor_id)
        return JSONResponse(created)

    @app.get("/api/plugins")
    def list_plugins() -> JSONResponse:
        return JSONResponse({"plugins": DEFAULT_PLUGIN_REGISTRY.list_all()})

    @app.post("/api/traces/import")
    async def import_traces_endpoint(request: Request) -> JSONResponse:
        actor = _extract_actor(request)
        try:
            require_permission(actor, "trace:write", resource_type="traces", audit_store=store)
        except PermissionErrorMensura as exc:
            raise HTTPException(status_code=403, detail=exc.format_user_message()) from exc
        body_bytes = await request.body()
        if len(body_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Trace payload exceeds upload cap.")
        payload = json.loads(body_bytes.decode("utf-8"))
        policy = str(payload.get("payload_policy", "redacted"))
        raw_spans = payload.get("spans", [])
        imported = import_traces(raw_spans, payload_policy=policy)
        trace_spans.extend(imported)
        return JSONResponse(
            _redact_payload(
                {
                    "n_imported": len(imported),
                    "trace_ids": sorted({s.trace_id for s in imported}),
                }
            )
        )

    @app.get("/api/traces/{trace_id}/tree")
    def get_trace_tree_endpoint(trace_id: str) -> JSONResponse:
        try:
            tree = get_trace_tree(trace_spans, trace_id)
        except MensuraError as exc:
            raise HTTPException(status_code=404, detail=exc.format_user_message()) from exc
        return JSONResponse(_redact_payload(tree.to_dict()))

    @app.post("/api/drift/evaluate")
    async def drift_evaluate_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        b = body["baseline"]
        c = body["current"]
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
        mon = create_monitor(
            str(body.get("monitor_id", "api_monitor")),
            base_win,
            min_samples=int(body.get("min_samples", 20)),
        )
        mon.ingest_window(curr_win)
        return JSONResponse(_redact_payload(mon.run_drift_checks()))

    @app.post("/api/ci/evaluate")
    async def ci_evaluate_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        base_recs = validate_records(body["baseline_records"])
        cand_recs = validate_records(body["candidate_records"])
        cfg = EvalCIConfig(
            primary_metric=str(body.get("primary_metric", base_recs[0].metric_name)),
            non_inferiority_margin=float(body.get("non_inferiority_margin", 0.05)),
            alpha=float(body.get("alpha", 0.05)),
            min_paired_items=int(body.get("min_paired_items", 15)),
        )
        res = evaluate_ci_gate(base_recs, cand_recs, cfg)
        return JSONResponse(_redact_payload(res.to_dict()))

    @app.post("/api/judges/audit")
    async def judges_audit_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        out: dict[str, Any] = {}
        if "rater_a" in body and "rater_b" in body:
            out["cohens_kappa"] = compute_cohens_kappa(body["rater_a"], body["rater_b"])
        if "judgments" in body:
            judgments = [PairwiseJudgment(**j) for j in body["judgments"]]
            out["position_bias"] = estimate_position_bias(judgments)
        if "judge_probs" in body and "gold_labels" in body:
            out["calibration"] = calibrate_judge_against_gold(
                body["judge_probs"], body["gold_labels"]
            )
        return JSONResponse(_redact_payload(out))

    @app.post("/api/benchmarks/audit")
    async def benchmarks_audit_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        card = build_benchmark_integrity_card(
            benchmark_id=str(body["benchmark_id"]),
            version=str(body.get("version", "1.0")),
            license_id=str(body.get("license_id", "Apache-2.0")),
            items=dict(body["items"]),
        )
        return JSONResponse(_redact_payload(card.to_dict()))

    @app.post("/api/agents/evaluate")
    async def agents_evaluate_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        trajs: list[AgentTrajectory] = []
        for t in body.get("trajectories", []):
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
        return JSONResponse(_redact_payload(summarize_agent_runs(trajs)))

    @app.post("/api/efficiency/summarize")
    async def efficiency_summarize_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        price_sheet = PriceSheet(**body["price_sheet"]) if body.get("price_sheet") else None
        obs = [ResourceObservation(**o) for o in body.get("observations", [])]
        summary = summarize_efficiency(obs, price_sheet=price_sheet)
        if body.get("pareto_points"):
            summary["pareto_frontier"] = compute_pareto_frontier(body["pareto_points"])
        return JSONResponse(_redact_payload(summary))

    @app.post("/api/slices/analyze")
    async def slices_analyze_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        dataset_id = str(body.get("dataset_id", ""))
        entry = datasets.get(dataset_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")
        cols = list(body.get("slice_columns", []))
        min_cell = int(body.get("min_cell_count", 10))
        mult = str(body.get("multiplicity", "bh"))
        out = analyze_slices(
            entry["records"],
            slice_columns=cols,
            min_cell_count=min_cell,
            multiplicity=mult,
        )
        return JSONResponse(_redact_payload(out))

    return app


app = create_app()
