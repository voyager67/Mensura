"""Secure FastAPI service and multi-view research dashboard backend for MENSURA (v0.2.0rc2).

Security & persistence invariants:
- No arbitrary server-side filesystem path reads or writes.
- Strict payload size cap (`MAX_UPLOAD_BYTES`, default 5 MiB) and record count cap.
- Automatic secret and absolute local path redaction on all responses and EvalCards.
- Caller-supplied role headers (e.g., X-Mensura-Role) are NEVER trusted. Authentication is
  enforced via server-validated Bearer tokens (`TokenAuthProvider`), failing closed in
  `production` mode if unconfigured.
- Durable SQLite persistence (Schema v3) for datasets, experiments, trace spans,
  annotation workspaces, media artifacts, workbench runs, and reproduction bundles.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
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
from mensura.annotation import AnnotationTask, AnnotationWorkspace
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
from mensura.multimodal import (
    Modality,
    evaluate_cross_modal_consistency,
    register_media_artifact,
    score_temporal_iou,
    score_word_error_rate,
)
from mensura.platform import (
    DEFAULT_PLUGIN_REGISTRY,
    Actor,
    AuthenticationErrorMensura,
    MetadataStore,
    PermissionErrorMensura,
    TokenAuthProvider,
    require_permission,
)
from mensura.power import summarize_power
from mensura.reporting import EvalCard, plot_rho_sensitivity, plot_variance_decomposition
from mensura.schema import OutcomeType, ScoreRecord, validate_records
from mensura.slices import analyze_slices
from mensura.traces import SpanRecord, get_trace_tree, import_traces
from mensura.workbench import ExperimentRun, build_reproduction_bundle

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


def _record_to_dict(r: ScoreRecord) -> dict[str, Any]:
    if hasattr(r, "model_dump"):
        return dict(r.model_dump())
    return dict(r.dict())


def _serialize_annotation_ws(ws: AnnotationWorkspace) -> dict[str, Any]:
    return {
        "project_id": ws.project_id,
        "benchmark_id": ws.benchmark_id,
        "metric_name": ws.metric_name,
        "rubric_version": ws.rubric_version,
        "tasks": [
            {
                "task_id": t.task_id,
                "item_id": t.item_id,
                "system_id": t.system_id,
                "prompt_preview": t.prompt_preview,
                "output_preview": t.output_preview,
                "rubric_version": t.rubric_version,
                "gold_label": t.gold_label,
                "is_gold_check": t.is_gold_check,
            }
            for t in ws.tasks.values()
        ],
        "assignments": [
            {
                "assignment_id": a.assignment_id,
                "task_id": a.task_id,
                "annotator_id": a.annotator_id,
                "randomization_seed": a.randomization_seed,
                "presentation_order": a.presentation_order,
            }
            for a in ws.assignments.values()
        ],
        "responses": [
            {
                "assignment_id": r.assignment_id,
                "task_id": r.task_id,
                "annotator_id": r.annotator_id,
                "score": r.score,
                "rationale": r.rationale,
                "submitted_utc": r.submitted_utc,
            }
            for r in ws.responses.values()
        ],
        "adjudications": [
            {
                "decision_id": d.decision_id,
                "task_id": d.task_id,
                "reviewer_id": d.reviewer_id,
                "final_score": d.final_score,
                "reason_code": d.reason_code,
                "decided_utc": d.decided_utc,
            }
            for d in ws.adjudications.values()
        ],
    }


def _deserialize_annotation_ws(data: dict[str, Any]) -> AnnotationWorkspace:
    from mensura.annotation import AdjudicationDecision, AnnotatorResponse, Assignment

    ws = AnnotationWorkspace(
        project_id=data["project_id"],
        benchmark_id=data["benchmark_id"],
        metric_name=data["metric_name"],
        rubric_version=data["rubric_version"],
    )
    ws.add_tasks([AnnotationTask(**t) for t in data.get("tasks", [])])
    for a in data.get("assignments", []):
        asg = Assignment(**a)
        ws.assignments[asg.assignment_id] = asg
    for r in data.get("responses", []):
        resp = AnnotatorResponse(**r)
        ws.responses[resp.assignment_id] = resp
    for d in data.get("adjudications", []):
        orig = tuple(r for r in ws.responses.values() if r.task_id == d["task_id"])
        ws.adjudications[d["task_id"]] = AdjudicationDecision(
            decision_id=d["decision_id"],
            task_id=d["task_id"],
            reviewer_id=d["reviewer_id"],
            final_score=float(d["final_score"]),
            reason_code=d["reason_code"],
            original_responses=orig,
            decided_utc=d["decided_utc"],
        )
    return ws


def create_app(
    *,
    db_path: str | Path | None = None,
    auth_provider: TokenAuthProvider | None = None,
    mode: str | None = None,
) -> FastAPI:
    """Create a configured, durable, authenticated MENSURA FastAPI application."""
    resolved_db = db_path if db_path is not None else os.environ.get("MENSURA_DB_PATH", ":memory:")
    store = MetadataStore(db_path=resolved_db)
    store.migrate_up()
    if store._conn.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0] == 0:
        store.create_workspace("Default Research Workspace", "system")

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="MENSURA Evaluation Measurement & Platform API",
        version=__version__,
        description="Measurement-theoretic evaluation infrastructure API & multi-view research dashboard.",
        lifespan=_lifespan,
    )
    app.state.store = store

    auth = auth_provider if auth_provider is not None else TokenAuthProvider.from_env(mode=mode)

    @app.exception_handler(AuthenticationErrorMensura)
    async def _auth_err(_request: Request, exc: AuthenticationErrorMensura) -> JSONResponse:
        return JSONResponse(
            status_code=401, content={"detail": redact_text(exc.format_user_message())}
        )

    @app.exception_handler(PermissionErrorMensura)
    async def _perm_err(_request: Request, exc: PermissionErrorMensura) -> JSONResponse:
        return JSONResponse(
            status_code=403, content={"detail": redact_text(exc.format_user_message())}
        )

    @app.exception_handler(FeatureUnavailableError)
    async def _unavail_err(_request: Request, exc: FeatureUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=501, content={"detail": redact_text(exc.format_user_message())}
        )

    @app.exception_handler(DesignIdentifiabilityError)
    async def _design_err(_request: Request, exc: DesignIdentifiabilityError) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": redact_text(exc.format_user_message())}
        )

    @app.exception_handler(ValidationGateError)
    async def _gate_err(_request: Request, exc: ValidationGateError) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": redact_text(exc.format_user_message())}
        )

    @app.exception_handler(MensuraError)
    async def _mensura_err(_request: Request, exc: MensuraError) -> JSONResponse:
        return JSONResponse(
            status_code=400, content={"detail": redact_text(exc.format_user_message())}
        )

    @app.exception_handler(json.JSONDecodeError)
    async def _json_err(_request: Request, exc: json.JSONDecodeError) -> JSONResponse:
        return JSONResponse(
            status_code=400, content={"detail": redact_text(f"Invalid JSON payload: {exc}")}
        )

    @app.exception_handler(KeyError)
    async def _key_err(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(
            status_code=400, content={"detail": redact_text(f"Missing required field: {exc}")}
        )

    @app.exception_handler(ValueError)
    async def _val_err(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": redact_text(str(exc))})

    @app.exception_handler(TypeError)
    async def _type_err(_request: Request, exc: TypeError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": redact_text(str(exc))})

    def _authorize(
        request: Request, permission: str, resource_type: str, resource_id: str = "*"
    ) -> Actor:
        actor = auth.authenticate(
            request.headers.get("Authorization"),
            audit_store=store,
            resource_type=resource_type,
        )
        require_permission(
            actor,
            permission,
            resource_type=resource_type,
            resource_id=resource_id,
            audit_store=store,
        )
        return actor

    # -------------------------------------------------------------------------
    # Health & Dashboard
    # -------------------------------------------------------------------------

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
            "deployment_mode": auth.mode,
            "auth_enforced": auth.is_enforced,
            "persistence_backend": store.dialect,
            "schema_version": store.current_schema_version(),
            "max_upload_bytes": MAX_UPLOAD_BYTES,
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
                "reports",
            ],
        }

    # -------------------------------------------------------------------------
    # Core Dataset, Diagnostics, Analysis & Lifecycle Endpoints (Durable SQLite)
    # -------------------------------------------------------------------------

    @app.post("/api/datasets/import")
    async def import_dataset(request: Request) -> JSONResponse:
        _authorize(request, "dataset:write", "dataset")
        body = await request.body()
        if len(body) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Payload exceeds maximum upload limit ({MAX_UPLOAD_BYTES} bytes).",
            )
        payload = json.loads(body.decode("utf-8"))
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

        validated = validate_records(raw_records)
        dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
        name = redact_text(str(payload.get("name") or dataset_id))
        _, diag = diagnose_design(validated)
        lossy_flags = sorted({flag for r in validated for flag in r.lossy_source_flags})
        content_hash = store.save_dataset(
            dataset_id=dataset_id,
            name=name,
            records_dicts=[_record_to_dict(r) for r in validated],
            diagnostics_dict=diag.to_dict(),
            lossy_flags=lossy_flags,
        )
        return JSONResponse(
            _redact_payload(
                {
                    "dataset_id": dataset_id,
                    "name": name,
                    "content_hash": content_hash,
                    "n_records": len(validated),
                    "outcome_types": list(diag.outcome_types),
                    "missing_facets": list(diag.missing_facets),
                    "lossy_source_flags": lossy_flags,
                    "design_diagnostics": diag.to_dict(),
                }
            )
        )

    @app.post("/api/datasets/sample")
    def load_sample_dataset(request: Request) -> JSONResponse:
        """Load deterministic CPU synthetic fixture into durable SQLite storage."""
        _authorize(request, "dataset:write", "dataset")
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
        name = "Synthetic Crossed Sample (seed=2026)"
        _, diag = diagnose_design(recs)
        content_hash = store.save_dataset(
            dataset_id=dataset_id,
            name=name,
            records_dicts=[_record_to_dict(r) for r in recs],
            diagnostics_dict=diag.to_dict(),
            lossy_flags=[],
        )
        return JSONResponse(
            {
                "dataset_id": dataset_id,
                "name": name,
                "content_hash": content_hash,
                "n_records": len(recs),
                "design_diagnostics": diag.to_dict(),
            }
        )

    @app.get("/api/datasets/{dataset_id}/diagnose")
    def get_diagnostics(dataset_id: str, request: Request) -> JSONResponse:
        _authorize(request, "dataset:read", "dataset", dataset_id)
        entry = store.get_dataset(dataset_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")
        return JSONResponse(_redact_payload(entry["diagnostics"]))

    @app.get("/api/datasets/{dataset_id}/export")
    def export_dataset(dataset_id: str, request: Request) -> JSONResponse:
        _authorize(request, "export:run", "dataset", dataset_id)
        entry = store.get_dataset(dataset_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")
        return JSONResponse(_redact_payload(entry))

    @app.delete("/api/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str, request: Request) -> JSONResponse:
        _authorize(request, "dataset:delete", "dataset", dataset_id)
        deleted = store.delete_dataset(dataset_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")
        return JSONResponse({"deleted": True, "dataset_id": dataset_id})

    @app.post("/api/analyze")
    async def run_analysis(request: Request) -> JSONResponse:
        _authorize(request, "experiment:run", "analysis")
        body = await request.json()
        dataset_id = str(body.get("dataset_id", ""))
        entry = store.get_dataset(dataset_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")

        recs = validate_records(entry["records"])
        backend = str(body.get("backend", "reml"))
        components = body.get("components")
        system_a = body.get("system_a")
        system_b = body.get("system_b")
        target_mde = body.get("target_mde")
        allow_exp = bool(body.get("allow_experimental", False))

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
        exp_record = _redact_payload(
            {
                "experiment_id": exp_id,
                "dataset_id": dataset_id,
                "timestamp_utc": datetime.now(UTC).isoformat(),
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
        )
        store.save_experiment(exp_record)
        return JSONResponse(exp_record)

    @app.get("/api/experiments")
    def list_experiments(request: Request) -> JSONResponse:
        _authorize(request, "experiment:read", "experiment")
        return JSONResponse({"experiments": store.list_experiments()})

    # -------------------------------------------------------------------------
    # Governance, Workspaces, Audit & Plugins
    # -------------------------------------------------------------------------

    @app.get("/api/audit")
    def get_audit_log(request: Request, limit: int = 50) -> JSONResponse:
        _authorize(request, "audit:read", "audit_log")
        return JSONResponse({"events": store.list_audit_events(limit=min(limit, 200))})

    @app.post("/api/workspaces")
    async def create_workspace_endpoint(request: Request) -> JSONResponse:
        actor = _authorize(request, "workspace:manage", "workspace")
        body = await request.json()
        name = redact_text(str(body.get("name") or f"Workspace {uuid.uuid4().hex[:6]}"))
        created = store.create_workspace(name, actor.actor_id)
        return JSONResponse(created)

    @app.get("/api/plugins")
    def list_plugins(request: Request) -> JSONResponse:
        _authorize(request, "project:read", "plugins")
        return JSONResponse({"plugins": DEFAULT_PLUGIN_REGISTRY.list_all()})

    # -------------------------------------------------------------------------
    # B1: Trace Intelligence (Durable SQLite)
    # -------------------------------------------------------------------------

    @app.post("/api/traces/import")
    async def import_traces_endpoint(request: Request) -> JSONResponse:
        _authorize(request, "trace:write", "traces")
        body_bytes = await request.body()
        if len(body_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Trace payload exceeds upload cap.")
        payload = json.loads(body_bytes.decode("utf-8"))
        policy = str(payload.get("payload_policy", "redacted"))
        raw_spans = payload.get("spans", [])
        imported = import_traces(raw_spans, payload_policy=policy)
        store.save_trace_spans([s.to_dict() for s in imported])
        return JSONResponse(
            _redact_payload(
                {
                    "n_imported": len(imported),
                    "trace_ids": sorted({s.trace_id for s in imported}),
                }
            )
        )

    @app.get("/api/traces/{trace_id}/tree")
    def get_trace_tree_endpoint(trace_id: str, request: Request) -> JSONResponse:
        _authorize(request, "trace:read", "trace", trace_id)
        raw_spans = store.get_trace_spans(trace_id)
        if not raw_spans:
            raise HTTPException(status_code=404, detail=f"No spans found for trace_id={trace_id!r}")
        valid_fields = set(SpanRecord.__dataclass_fields__.keys())
        spans = [
            SpanRecord(**{k: v for k, v in sp.items() if k in valid_fields}) for sp in raw_spans
        ]
        tree = get_trace_tree(spans, trace_id)
        return JSONResponse(_redact_payload(tree.to_dict()))

    @app.delete("/api/traces/{trace_id}")
    def delete_trace_endpoint(trace_id: str, request: Request) -> JSONResponse:
        _authorize(request, "trace:delete", "trace", trace_id)
        deleted = store.delete_trace(trace_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail=f"No spans found for trace_id={trace_id!r}")
        return JSONResponse({"deleted_spans": deleted, "trace_id": trace_id})

    # -------------------------------------------------------------------------
    # B2 DriftWatch, B3 EvalCI, B4 JudgeLab, B5 BenchmarkGuard
    # -------------------------------------------------------------------------

    @app.post("/api/drift/evaluate")
    async def drift_evaluate_endpoint(request: Request) -> JSONResponse:
        _authorize(request, "monitor:write", "drift")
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
        _authorize(request, "experiment:run", "evalci")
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
        _authorize(request, "experiment:run", "judgelab")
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
        _authorize(request, "experiment:run", "benchmark_guard")
        body = await request.json()
        card = build_benchmark_integrity_card(
            benchmark_id=str(body["benchmark_id"]),
            version=str(body.get("version", "1.0")),
            license_id=str(body.get("license_id", "Apache-2.0")),
            items=dict(body["items"]),
        )
        return JSONResponse(_redact_payload(card.to_dict()))

    # -------------------------------------------------------------------------
    # B6: HumanReview Blind Annotation Workspace (Durable SQLite)
    # -------------------------------------------------------------------------

    @app.post("/api/annotations/workspaces")
    async def create_annotation_workspace(request: Request) -> JSONResponse:
        _authorize(request, "annotation:manage", "annotation_workspace")
        body = await request.json()
        ws_id = f"ann_{uuid.uuid4().hex[:10]}"
        ws = AnnotationWorkspace(
            project_id=str(body.get("project_id", "proj_default")),
            benchmark_id=str(body["benchmark_id"]),
            metric_name=str(body.get("metric_name", "human_score")),
            rubric_version=str(body.get("rubric_version", "v1")),
        )
        ws.add_tasks([AnnotationTask(**t) for t in body.get("tasks", [])])
        store.put_entity("annotation_workspace", ws_id, "latest", _serialize_annotation_ws(ws))
        return JSONResponse({"workspace_id": ws_id, "n_tasks": len(ws.tasks)})

    @app.post("/api/annotations/workspaces/{ws_id}/assign")
    async def assign_annotation_tasks(ws_id: str, request: Request) -> JSONResponse:
        _authorize(request, "annotation:manage", "annotation_workspace", ws_id)
        ent = store.get_entity("annotation_workspace", ws_id)
        if ent is None:
            raise HTTPException(status_code=404, detail=f"Unknown annotation workspace: {ws_id}")
        ws = _deserialize_annotation_ws(ent["payload"])
        body = await request.json()
        annotators = list(body["annotators"])
        overlap = int(body.get("overlap_per_task", 2))
        assigns = ws.create_balanced_assignments(
            annotators, overlap_per_task=overlap, seed=int(body.get("seed", 42))
        )
        store.put_entity("annotation_workspace", ws_id, "latest", _serialize_annotation_ws(ws))
        return JSONResponse(
            {
                "workspace_id": ws_id,
                "assignments": [
                    {
                        "assignment_id": a.assignment_id,
                        "task_id": a.task_id,
                        "annotator_id": a.annotator_id,
                    }
                    for a in assigns
                ],
            }
        )

    @app.get("/api/annotations/workspaces/{ws_id}/tasks/{assignment_id}")
    def get_blind_task(
        ws_id: str, assignment_id: str, request: Request, annotator_id: str
    ) -> JSONResponse:
        _authorize(request, "annotation:submit", "annotation_task", assignment_id)
        ent = store.get_entity("annotation_workspace", ws_id)
        if ent is None:
            raise HTTPException(status_code=404, detail=f"Unknown annotation workspace: {ws_id}")
        ws = _deserialize_annotation_ws(ent["payload"])
        return JSONResponse(_redact_payload(ws.get_blind_task_view(assignment_id, annotator_id)))

    @app.post("/api/annotations/workspaces/{ws_id}/submit")
    async def submit_annotation(ws_id: str, request: Request) -> JSONResponse:
        _authorize(request, "annotation:submit", "annotation_workspace", ws_id)
        ent = store.get_entity("annotation_workspace", ws_id)
        if ent is None:
            raise HTTPException(status_code=404, detail=f"Unknown annotation workspace: {ws_id}")
        ws = _deserialize_annotation_ws(ent["payload"])
        body = await request.json()
        resp = ws.submit_response(
            assignment_id=str(body["assignment_id"]),
            annotator_id=str(body["annotator_id"]),
            score=float(body["score"]),
            rationale=str(body.get("rationale", "")),
        )
        store.put_entity("annotation_workspace", ws_id, "latest", _serialize_annotation_ws(ws))
        return JSONResponse(
            {
                "assignment_id": resp.assignment_id,
                "task_id": resp.task_id,
                "score": resp.score,
                "disagreement_queue": ws.disagreement_queue(),
            }
        )

    @app.post("/api/annotations/workspaces/{ws_id}/adjudicate")
    async def adjudicate_annotation(ws_id: str, request: Request) -> JSONResponse:
        actor = _authorize(request, "annotation:adjudicate", "annotation_workspace", ws_id)
        ent = store.get_entity("annotation_workspace", ws_id)
        if ent is None:
            raise HTTPException(status_code=404, detail=f"Unknown annotation workspace: {ws_id}")
        ws = _deserialize_annotation_ws(ent["payload"])
        body = await request.json()
        dec = ws.adjudicate(
            task_id=str(body["task_id"]),
            reviewer_id=actor.actor_id,
            final_score=float(body["final_score"]),
            reason_code=str(body.get("reason_code", "rubric_adjudication")),
        )
        store.put_entity("annotation_workspace", ws_id, "latest", _serialize_annotation_ws(ws))
        return JSONResponse(
            {"decision_id": dec.decision_id, "task_id": dec.task_id, "final_score": dec.final_score}
        )

    @app.get("/api/annotations/workspaces/{ws_id}/export")
    def export_annotations(ws_id: str, request: Request) -> JSONResponse:
        _authorize(request, "export:run", "annotation_workspace", ws_id)
        ent = store.get_entity("annotation_workspace", ws_id)
        if ent is None:
            raise HTTPException(status_code=404, detail=f"Unknown annotation workspace: {ws_id}")
        ws = _deserialize_annotation_ws(ent["payload"])
        recs = ws.export_pseudonymous_score_records()
        return JSONResponse(
            _redact_payload({"n_records": len(recs), "records": [_record_to_dict(r) for r in recs]})
        )

    # -------------------------------------------------------------------------
    # B7 AgentEval & B8 Multimodal
    # -------------------------------------------------------------------------

    @app.post("/api/agents/evaluate")
    async def agents_evaluate_endpoint(request: Request) -> JSONResponse:
        _authorize(request, "experiment:run", "agenteval")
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

    @app.post("/api/multimodal/artifacts")
    async def register_multimodal_artifact_endpoint(request: Request) -> JSONResponse:
        _authorize(request, "dataset:write", "media_artifact")
        raw_body = await request.body()
        if len(raw_body) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Artifact payload exceeds upload limit.")
        body = json.loads(raw_body.decode("utf-8"))
        modality = Modality(str(body["modality"]))
        mime_type = str(body["mime_type"])
        raw_bytes = base64.b64decode(str(body["content_base64"]))
        art = register_media_artifact(
            modality=modality,
            mime_type=mime_type,
            raw_bytes=raw_bytes,
            metadata=dict(body.get("metadata") or {}),
        )
        payload = art.to_dict()
        store.put_entity("media_artifact", art.artifact_id, "1", payload, art.sha256)
        return JSONResponse(_redact_payload(payload))

    @app.post("/api/multimodal/metrics")
    async def multimodal_metrics_endpoint(request: Request) -> JSONResponse:
        _authorize(request, "experiment:run", "multimodal")
        body = await request.json()
        out: dict[str, Any] = {}
        if "reference" in body and "hypothesis" in body:
            out["wer"] = score_word_error_rate(str(body["reference"]), str(body["hypothesis"]))
        if "pred_interval" in body and "true_interval" in body:
            p = body["pred_interval"]
            t = body["true_interval"]
            out["temporal_iou"] = score_temporal_iou(
                (float(p[0]), float(p[1])), (float(t[0]), float(t[1]))
            )
        if "available_modalities" in body and "required_modalities" in body:
            out["cross_modal"] = evaluate_cross_modal_consistency(
                available_modalities={Modality(m) for m in body["available_modalities"]},
                required_modalities={Modality(m) for m in body["required_modalities"]},
                text_a=str(body.get("text_a", "")),
                text_b=str(body.get("text_b", "")),
            )
        return JSONResponse(_redact_payload(out))

    # -------------------------------------------------------------------------
    # B9 Efficiency & B10 Slices
    # -------------------------------------------------------------------------

    @app.post("/api/efficiency/summarize")
    async def efficiency_summarize_endpoint(request: Request) -> JSONResponse:
        _authorize(request, "experiment:run", "efficiency")
        body = await request.json()
        price_sheet = PriceSheet(**body["price_sheet"]) if body.get("price_sheet") else None
        obs = [ResourceObservation(**o) for o in body.get("observations", [])]
        summary = summarize_efficiency(obs, price_sheet=price_sheet)
        if body.get("pareto_points"):
            summary["pareto_frontier"] = compute_pareto_frontier(body["pareto_points"])
        return JSONResponse(_redact_payload(summary))

    @app.post("/api/slices/analyze")
    async def slices_analyze_endpoint(request: Request) -> JSONResponse:
        _authorize(request, "experiment:run", "slices")
        body = await request.json()
        dataset_id = str(body.get("dataset_id", ""))
        entry = store.get_dataset(dataset_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown dataset_id: {dataset_id}")
        recs = validate_records(entry["records"])
        cols = list(body.get("slice_columns", []))
        min_cell = int(body.get("min_cell_count", 10))
        mult = str(body.get("multiplicity", "bh"))
        out = analyze_slices(recs, slice_columns=cols, min_cell_count=min_cell, multiplicity=mult)
        return JSONResponse(_redact_payload(out))

    # -------------------------------------------------------------------------
    # B11 Workbench & B12 Reproduction Reports (Durable SQLite)
    # -------------------------------------------------------------------------

    @app.post("/api/workbench/runs")
    async def workbench_create_run(request: Request) -> JSONResponse:
        _authorize(request, "experiment:run", "workbench_run")
        body = await request.json()
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        exp = ExperimentRun(
            run_id=run_id,
            name=redact_text(str(body["name"])),
            model_id=str(body["model_id"]),
            benchmark_id=str(body["benchmark_id"]),
            config=dict(body.get("config") or {}),
            preregistered_primary_metric=str(body.get("preregistered_primary_metric", "score")),
            seed=int(body.get("seed", 42)),
            data_hash=str(body.get("data_hash", "unspecified")),
            code_commit=str(body.get("code_commit", "local")),
            status="queued",
        )
        payload = exp.to_dict()
        store.put_entity("workbench_run", run_id, "latest", payload, exp.fingerprint)
        return JSONResponse(_redact_payload(payload))

    @app.post("/api/workbench/runs/{run_id}/complete")
    async def workbench_complete_run(run_id: str, request: Request) -> JSONResponse:
        _authorize(request, "experiment:run", "workbench_run", run_id)
        ent = store.get_entity("workbench_run", run_id)
        if ent is None:
            raise HTTPException(status_code=404, detail=f"Unknown workbench run_id: {run_id}")
        run_data = dict(ent["payload"])
        if run_data.get("status") == "completed":
            raise HTTPException(
                status_code=409,
                detail="Completed ExperimentRun is immutable; record an amendment instead.",
            )
        body = await request.json()
        run_data["status"] = "completed"
        run_data["metrics"] = dict(body.get("metrics") or {})
        store.put_entity("workbench_run", run_id, "latest", run_data)
        return JSONResponse(_redact_payload(run_data))

    @app.get("/api/workbench/runs")
    def workbench_list_runs(request: Request) -> JSONResponse:
        _authorize(request, "experiment:read", "workbench_run")
        return JSONResponse({"runs": [e["payload"] for e in store.list_entities("workbench_run")]})

    @app.post("/api/reports/bundle")
    async def reports_create_bundle(request: Request) -> JSONResponse:
        _authorize(request, "export:run", "reproduction_bundle")
        body = await request.json()
        run_id = str(body.get("run_id") or f"run_{uuid.uuid4().hex[:8]}")
        exp = ExperimentRun(
            run_id=run_id,
            name=redact_text(str(body.get("name", "MENSURA Study"))),
            model_id=str(body.get("model_id", "model_v1")),
            benchmark_id=str(body.get("benchmark_id", "bench_v1")),
            config=dict(body.get("config") or {}),
            preregistered_primary_metric=str(body.get("metric", "score")),
            seed=int(body.get("seed", 42)),
            data_hash=str(body.get("data_hash", "unspecified")),
            code_commit=str(body.get("code_commit", "local")),
            status="completed",
            metrics=dict(body.get("metrics") or {}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_reproduction_bundle(
                bundle_dir=tmp,
                experiment=exp,
                input_files=[],
                commands=list(body.get("commands") or ["mensura status"]),
            )
            report_html = (Path(tmp) / "report.html").read_text(encoding="utf-8")
        bundle_id = f"bnd_{uuid.uuid4().hex[:10]}"
        stored = {"bundle_id": bundle_id, "manifest": manifest, "report_html": report_html}
        store.put_entity("reproduction_bundle", bundle_id, "1", stored)
        return JSONResponse(_redact_payload(stored))

    @app.get("/api/reports/bundles")
    def reports_list_bundles(request: Request) -> JSONResponse:
        _authorize(request, "experiment:read", "reproduction_bundle")
        items = [
            {"bundle_id": e["payload"]["bundle_id"], "manifest": e["payload"]["manifest"]}
            for e in store.list_entities("reproduction_bundle")
        ]
        return JSONResponse({"bundles": items})

    return app


app = create_app()
