"""Secure FastAPI service and research dashboard backend for MENSURA (M7).

Security & sandboxing invariants:
- No arbitrary server-side filesystem path reads or writes. All datasets are uploaded
  in-memory via validated JSON/JSONL payloads or the built-in synthetic fixture loader.
- Strict payload size cap (`MAX_UPLOAD_BYTES`, default 5 MiB) and record count cap.
- Automatic secret and absolute local path redaction on all responses and EvalCards.
- Enforces M3 identifiability gates, M4->M5 validation gates, and ordinal UNAVAILABLE errors.
"""

from __future__ import annotations

import base64
import io
import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from mensura import __version__
from mensura.allocation import AllocationBounds, EvaluationCostModel, optimize_allocation_for_mde
from mensura.comparison import compare_systems_paired
from mensura.core._pydantic import model_to_dict
from mensura.core.errors import (
    DesignIdentifiabilityError,
    FeatureUnavailableError,
    MensuraError,
    ValidationGateError,
)
from mensura.core.logging import redact_text
from mensura.core.registry import EvidenceStatus
from mensura.design import diagnose_design
from mensura.estimators import (
    fit_balanced_mom,
    fit_binary_glmm,
    fit_crossed_reml,
    is_bayesian_backend_available,
)
from mensura.power import summarize_power
from mensura.reporting import EvalCard, plot_rho_sensitivity, plot_variance_decomposition
from mensura.schema import OutcomeType, ScoreRecord, validate_records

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


def create_app() -> FastAPI:
    """Create a configured, self-contained MENSURA FastAPI application."""
    app = FastAPI(
        title="MENSURA Evaluation Measurement API",
        version=__version__,
        description="Measurement-theoretic evaluation infrastructure API & research dashboard.",
    )

    # In-memory session stores (no arbitrary filesystem persistence)
    datasets: dict[str, dict[str, Any]] = {}
    experiments: list[dict[str, Any]] = []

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
        }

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

    return app


app = create_app()
