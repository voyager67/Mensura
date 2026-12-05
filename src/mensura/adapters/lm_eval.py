"""Adapter for EleutherAI/lm-evaluation-harness per-sample JSONL outputs.

Pinned upstream reference from M0: EleutherAI/lm-evaluation-harness @ d6de816 (MIT).
Reads pre-aggregation `samples_*.jsonl` files so per-item (and per-filter) scores
are preserved before flat reductions. Missing facets (template_id, run_id, judge_id)
are kept as None and disclosed in `lossy_source_flags`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mensura.core.errors import AdapterError
from mensura.schema.records import OutcomeType, ScoreRecord

LM_EVAL_PINNED_COMMIT = "d6de816"


def _infer_outcome_type(val: float, requested: OutcomeType | None) -> OutcomeType:
    if requested is not None:
        return requested
    if val in (0.0, 1.0):
        return OutcomeType.BINARY
    return OutcomeType.CONTINUOUS


def load_lm_eval_samples(
    path: str | Path,
    *,
    system_id: str,
    benchmark_id: str,
    metric_name: str = "exact_match",
    filter_name: str | None = None,
    template_id: str | None = None,
    judge_id: str | None = None,
    outcome_type: OutcomeType | None = None,
) -> list[ScoreRecord]:
    """Ingest lm-evaluation-harness `samples_*.jsonl` into canonical ScoreRecords."""
    p = Path(path)
    if not p.exists():
        raise AdapterError(
            f"lm-eval sample file not found: {p.name}",
            remedy="Run lm_eval with --log_samples and pass the resulting samples_*.jsonl path.",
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
                    f"Invalid JSON on line {line_no} of {p.name}: {exc}",
                    remedy="Verify the lm-eval samples JSONL file is complete and uncorrupted.",
                ) from exc

            row_filter = row.get("filter")
            if filter_name is not None and row_filter != filter_name:
                continue

            if metric_name not in row:
                raise AdapterError(
                    f"Metric {metric_name!r} missing on line {line_no} of {p.name}.",
                    remedy=f"Available keys: {sorted(row.keys())}",
                )

            raw_score = row[metric_name]
            if isinstance(raw_score, bool):
                score_val = 1.0 if raw_score else 0.0
            elif isinstance(raw_score, (int, float)):
                score_val = float(raw_score)
            else:
                raise AdapterError(
                    f"Non-numeric metric value {raw_score!r} for {metric_name!r} at line {line_no}.",
                    remedy="Select a numeric scalar metric from lm-eval samples.",
                )

            doc_id = row.get("doc_id")
            if doc_id is None:
                raise AdapterError(
                    f"Missing required `doc_id` on line {line_no} of {p.name}.",
                    remedy="Ensure the input is an lm-evaluation-harness samples JSONL file.",
                )

            lossy_flags: list[str] = []
            resolved_template = template_id or row.get("template_id")
            if resolved_template is None:
                lossy_flags.append("lm_eval_missing_template_id")

            # lm-eval samples usually aggregate or store 1 generation per doc unless repeats exist
            resolved_run = row.get("run_id")
            if resolved_run is None:
                lossy_flags.append("lm_eval_missing_run_id")

            resolved_judge = judge_id or row.get("judge_id")
            if resolved_judge is None:
                lossy_flags.append("lm_eval_missing_judge_id")

            records.append(
                ScoreRecord(
                    benchmark_id=benchmark_id,
                    metric_name=metric_name,
                    system_id=system_id,
                    item_id=str(doc_id),
                    template_id=str(resolved_template) if resolved_template is not None else None,
                    run_id=str(resolved_run) if resolved_run is not None else None,
                    judge_id=str(resolved_judge) if resolved_judge is not None else None,
                    score=score_val,
                    outcome_type=_infer_outcome_type(score_val, outcome_type),
                    source_harness=f"lm_eval@{LM_EVAL_PINNED_COMMIT}",
                    source_record_id=f"doc:{doc_id}:filter:{row_filter or 'none'}",
                    lossy_source_flags=lossy_flags,
                    metadata={"filter": row_filter} if row_filter is not None else {},
                )
            )

    if not records:
        raise AdapterError(
            f"No matching lm-eval records found in {p.name} (filter={filter_name!r}).",
            remedy="Check `filter_name` or verify the samples JSONL is non-empty.",
        )
    return records
