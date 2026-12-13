"""B1 Trace Intelligence: OTel GenAI / MLflow / JSONL trace ingestion, tree diagnostics & dataset conversion.

Pinned OpenTelemetry GenAI semantic convention target: `otel-genai-dev-2026-12` (Development).
Supports `metadata_only`, `redacted` (default), and `full` payload capture policies.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mensura.core.errors import IngestionError
from mensura.core.logging import redact_text
from mensura.schema.records import OutcomeType, ScoreRecord

PINNED_OTEL_SEMCONV_VERSION = "otel-genai-dev-2026-12"


@dataclass(frozen=True)
class SpanRecord:
    """Canonical execution span preserving OTel GenAI / MLflow attributes and extension map."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    operation: str  # chat, generate_content, execute_tool, retrieval, invoke_agent, guardrail, etc.
    start_time_ms: float
    end_time_ms: float
    status: str = "ok"  # ok | error
    error_class: str | None = None
    service_name: str | None = None
    session_id: str | None = None
    request_id: str | None = None
    provider: str | None = None
    model: str | None = None
    model_version: str | None = None
    prompt_version: str | None = None
    tool_name: str | None = None
    agent_name: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    input_payload: str | None = None
    output_payload: str | None = None
    semconv_version: str = PINNED_OTEL_SEMCONV_VERSION
    extension_attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return max(0.0, self.end_time_ms - self.start_time_ms)

    def content_hash(self) -> str:
        raw = json.dumps(
            {
                "trace_id": self.trace_id,
                "span_id": self.span_id,
                "parent_span_id": self.parent_span_id,
                "operation": self.operation,
                "start_time_ms": self.start_time_ms,
                "end_time_ms": self.end_time_ms,
                "model": self.model,
                "tool_name": self.tool_name,
                "status": self.status,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "operation": self.operation,
            "start_time_ms": self.start_time_ms,
            "end_time_ms": self.end_time_ms,
            "latency_ms": self.latency_ms,
            "status": self.status,
            "error_class": self.error_class,
            "service_name": self.service_name,
            "session_id": self.session_id,
            "request_id": self.request_id,
            "provider": self.provider,
            "model": self.model,
            "model_version": self.model_version,
            "prompt_version": self.prompt_version,
            "tool_name": self.tool_name,
            "agent_name": self.agent_name,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "input_payload": self.input_payload,
            "output_payload": self.output_payload,
            "semconv_version": self.semconv_version,
            "extension_attributes": dict(self.extension_attributes),
            "content_hash": self.content_hash(),
        }


@dataclass(frozen=True)
class TraceTreeAnalysis:
    """Reconstructed trace tree with critical path, error waterfall, cost/tokens, and diagnostics."""

    trace_id: str
    root_span_ids: tuple[str, ...]
    span_count: int
    total_latency_ms: float
    critical_path_span_ids: tuple[str, ...]
    critical_path_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    error_waterfall: tuple[dict[str, Any], ...]
    children_map: dict[str, tuple[str, ...]]
    diagnostics: tuple[str, ...]
    is_valid_tree: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "root_span_ids": list(self.root_span_ids),
            "span_count": self.span_count,
            "total_latency_ms": self.total_latency_ms,
            "critical_path_span_ids": list(self.critical_path_span_ids),
            "critical_path_latency_ms": self.critical_path_latency_ms,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": self.total_cost_usd,
            "error_waterfall": list(self.error_waterfall),
            "children_map": {k: list(v) for k, v in self.children_map.items()},
            "diagnostics": list(self.diagnostics),
            "is_valid_tree": self.is_valid_tree,
        }


def _apply_payload_policy(value: Any, policy: str) -> str | None:
    if value is None or policy == "metadata_only":
        return None
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    if policy == "redacted":
        return redact_text(text)
    if policy == "full":
        return text
    raise ValueError(f"Unknown payload_policy: {policy!r}")


def _parse_raw_span(raw: dict[str, Any], *, payload_policy: str = "redacted") -> SpanRecord:
    """Parse OTel GenAI OTLP span dict, MLflow span dict, or MENSURA native span dict."""
    attrs: dict[str, Any] = dict(raw.get("attributes") or {})
    known_attr_keys: set[str] = set()

    def _attr(*keys: str, default: Any = None) -> Any:
        for k in keys:
            if k in attrs and attrs[k] is not None:
                known_attr_keys.add(k)
                return attrs[k]
            if k in raw and raw[k] is not None:
                return raw[k]
        return default

    trace_id = str(raw.get("trace_id") or raw.get("traceId") or "")
    span_id = str(raw.get("span_id") or raw.get("spanId") or "")
    if not trace_id or not span_id:
        raise IngestionError(
            "Trace span missing required `trace_id` or `span_id`.",
            remedy="Ensure every imported span provides non-empty trace_id and span_id.",
        )

    parent_raw = raw.get("parent_span_id", raw.get("parentSpanId"))
    parent_span_id = str(parent_raw) if parent_raw not in (None, "") else None

    # Map OTel GenAI + MLflow conventions cleanly
    op_raw = _attr("gen_ai.operation.name", "mlflow.spanType", "operation", default="unknown")
    operation = str(op_raw).lower()
    if operation == "chat_model":
        operation = "chat"

    provider = _attr("gen_ai.provider.name", "gen_ai.system", "mlflow.llm.provider", "provider")
    model = _attr("gen_ai.request.model", "gen_ai.response.model", "mlflow.llm.model", "model")
    tool_name = _attr("gen_ai.tool.name", "tool_name")
    agent_name = _attr("gen_ai.agent.name", "agent_name")
    error_class = _attr("error.type", "error_class")

    # Token counts (OTel or MLflow nested dict)
    in_tok = _attr("gen_ai.usage.input_tokens", "input_tokens")
    out_tok = _attr("gen_ai.usage.output_tokens", "output_tokens")
    mlflow_tok = _attr("mlflow.chat.tokenUsage")
    if isinstance(mlflow_tok, dict):
        in_tok = in_tok if in_tok is not None else mlflow_tok.get("input_tokens")
        out_tok = out_tok if out_tok is not None else mlflow_tok.get("output_tokens")

    start_ms = float(
        raw.get(
            "start_time_ms",
            raw.get("startTimeUnixNano", 0.0) / 1e6 if "startTimeUnixNano" in raw else 0.0,
        )
    )
    end_ms = float(
        raw.get(
            "end_time_ms",
            raw.get("endTimeUnixNano", start_ms * 1e6) / 1e6
            if "endTimeUnixNano" in raw
            else start_ms,
        )
    )

    in_payload = _apply_payload_policy(
        _attr("gen_ai.input.messages", "mlflow.spanInputs", "input_payload"), payload_policy
    )
    out_payload = _apply_payload_policy(
        _attr("gen_ai.output.messages", "mlflow.spanOutputs", "output_payload"), payload_policy
    )

    # Retain unsupported attributes safely in namespaced extension_attributes (with redaction)
    ext: dict[str, Any] = {}
    for k, v in attrs.items():
        if k not in known_attr_keys:
            ext[k] = redact_text(v) if isinstance(v, str) else v

    return SpanRecord(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=redact_text(str(raw.get("name") or operation)),
        operation=operation,
        start_time_ms=start_ms,
        end_time_ms=end_ms,
        status=str(raw.get("status") or ("error" if error_class else "ok")).lower(),
        error_class=str(error_class) if error_class is not None else None,
        service_name=str(raw["service_name"]) if raw.get("service_name") is not None else None,
        session_id=str(_attr("gen_ai.conversation.id", "session_id"))
        if _attr("gen_ai.conversation.id", "session_id") is not None
        else None,
        request_id=str(raw["request_id"]) if raw.get("request_id") is not None else None,
        provider=str(provider) if provider is not None else None,
        model=str(model) if model is not None else None,
        model_version=str(raw["model_version"]) if raw.get("model_version") is not None else None,
        prompt_version=str(_attr("gen_ai.prompt.name", "prompt_version"))
        if _attr("gen_ai.prompt.name", "prompt_version") is not None
        else None,
        tool_name=str(tool_name) if tool_name is not None else None,
        agent_name=str(agent_name) if agent_name is not None else None,
        input_tokens=int(in_tok) if in_tok is not None else None,
        output_tokens=int(out_tok) if out_tok is not None else None,
        cost_usd=float(raw["cost_usd"]) if raw.get("cost_usd") is not None else None,
        input_payload=in_payload,
        output_payload=out_payload,
        extension_attributes=ext,
    )


def import_traces(
    source: str | Path | Iterable[dict[str, Any]],
    *,
    payload_policy: str = "redacted",
) -> list[SpanRecord]:
    """Stream/import spans from OTLP JSON, MLflow trace JSON, JSONL file, or iterable of dicts."""
    raw_spans: list[dict[str, Any]] = []
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise IngestionError(
                f"Trace file not found: {p.name}",
                remedy="Provide an existing JSON or JSONL trace path.",
            )
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        raw_spans.append(json.loads(line))
        else:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, list):
                raw_spans.extend(doc)
            elif isinstance(doc, dict) and "resourceSpans" in doc:
                # Standard OTLP/JSON envelope
                for rs in doc.get("resourceSpans", []):
                    for ss in rs.get("scopeSpans", []):
                        raw_spans.extend(ss.get("spans", []))
            elif isinstance(doc, dict) and "spans" in doc:
                raw_spans.extend(doc["spans"])
            else:
                raise IngestionError(
                    "Unsupported trace JSON structure.",
                    remedy="Provide OTLP resourceSpans, {spans: [...]}, or JSONL.",
                )
    else:
        raw_spans = list(source)

    return [_parse_raw_span(r, payload_policy=payload_policy) for r in raw_spans]


def search_traces(
    spans: Iterable[SpanRecord],
    *,
    model: str | None = None,
    operation: str | None = None,
    status: str | None = None,
    tool_name: str | None = None,
    session_id: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    """Paginated trace search returning matching trace IDs and span summaries."""
    matched_traces: dict[str, list[SpanRecord]] = {}
    for sp in spans:
        if model is not None and sp.model != model:
            continue
        if operation is not None and sp.operation != operation:
            continue
        if status is not None and sp.status != status:
            continue
        if tool_name is not None and sp.tool_name != tool_name:
            continue
        if session_id is not None and sp.session_id != session_id:
            continue
        matched_traces.setdefault(sp.trace_id, []).append(sp)

    all_ids = sorted(matched_traces.keys())
    page_ids = all_ids[offset : offset + limit]
    return {
        "total_traces": len(all_ids),
        "offset": offset,
        "limit": limit,
        "traces": [
            {
                "trace_id": tid,
                "span_count": len(matched_traces[tid]),
                "models": sorted({s.model for s in matched_traces[tid] if s.model}),
                "has_error": any(s.status == "error" for s in matched_traces[tid]),
            }
            for tid in page_ids
        ],
    }


def get_trace_tree(spans: Iterable[SpanRecord], trace_id: str) -> TraceTreeAnalysis:
    """Reconstruct span tree, critical path, error waterfall, and trace-quality diagnostics."""
    t_spans = [s for s in spans if s.trace_id == trace_id]
    if not t_spans:
        raise IngestionError(
            f"No spans found for trace_id={trace_id!r}.", remedy="Check trace_id filter."
        )

    diagnostics: list[str] = []
    by_id: dict[str, SpanRecord] = {}
    for s in t_spans:
        if s.span_id in by_id:
            diagnostics.append(f"Duplicate span_id detected: {s.span_id}")
        by_id[s.span_id] = s
        if s.end_time_ms < s.start_time_ms:
            diagnostics.append(f"Clock skew on span {s.span_id}: end_time_ms < start_time_ms.")
        if s.operation in ("chat", "generate_content") and not s.model:
            diagnostics.append(f"Missing model metadata on LLM span {s.span_id}.")

    children: dict[str, list[str]] = {sid: [] for sid in by_id}
    roots: list[str] = []
    for sid, s in by_id.items():
        if s.parent_span_id is None:
            roots.append(sid)
        elif s.parent_span_id == sid:
            diagnostics.append(f"Self-referential cycle on span {sid}.")
        elif s.parent_span_id not in by_id:
            diagnostics.append(f"Orphan span {sid}: missing parent_span_id={s.parent_span_id}.")
            roots.append(sid)
        else:
            children[s.parent_span_id].append(sid)

    # Cycle detection via DFS + critical path computation
    visiting: set[str] = set()
    visited: set[str] = set()
    has_cycle = False

    def _longest_path(sid: str) -> tuple[float, list[str]]:
        nonlocal has_cycle
        if sid in visiting:
            has_cycle = True
            return 0.0, []
        visiting.add(sid)
        best_child_lat = 0.0
        best_child_path: list[str] = []
        for cid in sorted(children[sid]):
            clat, cpath = _longest_path(cid)
            if clat > best_child_lat:
                best_child_lat = clat
                best_child_path = cpath
        visiting.remove(sid)
        visited.add(sid)
        return by_id[sid].latency_ms + best_child_lat, [sid] + best_child_path

    best_lat = 0.0
    best_path: list[str] = []
    for r_id in sorted(roots):
        lat, path = _longest_path(r_id)
        if lat > best_lat:
            best_lat = lat
            best_path = path

    if len(visited) < len(by_id):
        has_cycle = True
        diagnostics.append("Cycle detected in span parent-child graph (unreachable spans present).")
    if has_cycle:
        diagnostics.append("Malformed span tree: cyclic parent references detected.")

    start_min = min(s.start_time_ms for s in t_spans)
    end_max = max(s.end_time_ms for s in t_spans)
    errors = [
        {
            "span_id": s.span_id,
            "operation": s.operation,
            "tool_name": s.tool_name,
            "error_class": s.error_class,
        }
        for s in sorted(t_spans, key=lambda x: x.start_time_ms)
        if s.status == "error"
    ]
    is_valid = not any(
        d.startswith(("Orphan", "Cycle", "Malformed", "Self-referential", "Duplicate"))
        for d in diagnostics
    )

    return TraceTreeAnalysis(
        trace_id=trace_id,
        root_span_ids=tuple(sorted(roots)),
        span_count=len(t_spans),
        total_latency_ms=max(0.0, end_max - start_min),
        critical_path_span_ids=tuple(best_path),
        critical_path_latency_ms=best_lat,
        total_input_tokens=sum(s.input_tokens or 0 for s in t_spans),
        total_output_tokens=sum(s.output_tokens or 0 for s in t_spans),
        total_cost_usd=float(sum(s.cost_usd or 0.0 for s in t_spans)),
        error_waterfall=tuple(errors),
        children_map={k: tuple(sorted(v)) for k, v in children.items()},
        diagnostics=tuple(diagnostics),
        is_valid_tree=is_valid,
    )


def trace_to_dataset(
    spans: Iterable[SpanRecord],
    *,
    benchmark_id: str,
    metric_name: str,
    scorer_fn: Callable[[SpanRecord], float],
    outcome_type: OutcomeType = OutcomeType.CONTINUOUS,
    filter_operation: str | None = None,
) -> list[ScoreRecord]:
    """Convert eligible trace spans to canonical ScoreRecord v1 with reversible trace provenance."""
    records: list[ScoreRecord] = []
    for sp in spans:
        if filter_operation is not None and sp.operation != filter_operation:
            continue
        score = float(scorer_fn(sp))
        lossy_flags: list[str] = ["derived_from_execution_trace"]
        if sp.prompt_version is None:
            lossy_flags.append("trace_missing_prompt_version")
        records.append(
            ScoreRecord(
                benchmark_id=benchmark_id,
                metric_name=metric_name,
                system_id=sp.model or sp.agent_name or sp.service_name or "unknown_system",
                item_id=sp.request_id or sp.session_id or sp.trace_id,
                template_id=sp.prompt_version,
                run_id=sp.trace_id,
                judge_id=None,
                score=score,
                outcome_type=outcome_type,
                source_harness=f"otel_trace@{sp.semconv_version}",
                source_record_id=f"trace:{sp.trace_id}:span:{sp.span_id}",
                lossy_source_flags=lossy_flags,
                metadata={"parent_span_id": sp.parent_span_id, "operation": sp.operation},
            )
        )
    return records
