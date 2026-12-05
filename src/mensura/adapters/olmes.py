"""Adapter for allenai/OLMES instance-level prediction JSONL outputs.

Pinned upstream reference from M0: allenai/OLMES @ 5a51f50 (Apache-2.0).
Reads `*-predictions.jsonl` preserving `native_id` (or `doc_id`) and per-instance `metrics`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mensura.core.errors import AdapterError
from mensura.schema.records import OutcomeType, ScoreRecord

OLMES_PINNED_COMMIT = "5a51f50"


def load_olmes_predictions(
    path: str | Path,
    *,
    system_id: str,
    benchmark_id: str,
    metric_name: str = "primary_score",
    template_id: str | None = None,
    judge_id: str | None = None,
    outcome_type: OutcomeType | None = None,
) -> list[ScoreRecord]:
    """Ingest OLMES `*-predictions.jsonl` into canonical ScoreRecords."""
    p = Path(path)
    if not p.exists():
        raise AdapterError(
            f"OLMES predictions file not found: {p.name}",
            remedy="Provide an existing OLMES *-predictions.jsonl file.",
        )

    records: list[ScoreRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row: dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise AdapterError(
                    f"Malformed JSON at line {line_no} of {p.name}: {exc}",
                    remedy="Verify the OLMES predictions JSONL file is complete.",
                ) from exc

            item_id = row.get("native_id")
            if item_id is None:
                item_id = row.get("doc_id")
            if item_id is None:
                raise AdapterError(
                    f"OLMES row at line {line_no} missing both `native_id` and `doc_id`.",
                    remedy="Ensure the input matches OLMES predictions JSONL format.",
                )

            metrics = row.get("metrics")
            if not isinstance(metrics, dict) or metric_name not in metrics:
                raise AdapterError(
                    f"Metric {metric_name!r} missing in `metrics` at line {line_no} of {p.name}.",
                    remedy=f"Available metrics: {sorted(metrics.keys()) if isinstance(metrics, dict) else []}",
                )

            raw_val = metrics[metric_name]
            if isinstance(raw_val, bool):
                score_val = 1.0 if raw_val else 0.0
            elif isinstance(raw_val, (int, float)):
                score_val = float(raw_val)
            else:
                raise AdapterError(
                    f"Non-numeric OLMES metric {metric_name!r}={raw_val!r} at line {line_no}.",
                    remedy="Select a numeric metric from OLMES `metrics`.",
                )

            inferred_otype = outcome_type or (
                OutcomeType.BINARY if score_val in (0.0, 1.0) else OutcomeType.CONTINUOUS
            )
            resolved_template = template_id or row.get("template_id")
            resolved_run = row.get("run_id")
            resolved_judge = judge_id or row.get("judge_id")

            lossy_flags: list[str] = []
            if resolved_template is None:
                lossy_flags.append("olmes_missing_template_id")
            if resolved_run is None:
                lossy_flags.append("olmes_missing_run_id")
            if resolved_judge is None:
                lossy_flags.append("olmes_missing_judge_id")

            records.append(
                ScoreRecord(
                    benchmark_id=benchmark_id,
                    metric_name=metric_name,
                    system_id=system_id,
                    item_id=str(item_id),
                    template_id=str(resolved_template) if resolved_template is not None else None,
                    run_id=str(resolved_run) if resolved_run is not None else None,
                    judge_id=str(resolved_judge) if resolved_judge is not None else None,
                    score=score_val,
                    outcome_type=inferred_otype,
                    source_harness=f"olmes@{OLMES_PINNED_COMMIT}",
                    source_record_id=f"olmes:{row.get('doc_id', item_id)}",
                    lossy_source_flags=lossy_flags,
                )
            )

    if not records:
        raise AdapterError(
            f"No records loaded from OLMES file {p.name}.",
            remedy="Verify the OLMES predictions JSONL file is non-empty.",
        )
    return records
