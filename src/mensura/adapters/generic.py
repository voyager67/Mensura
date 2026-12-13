"""Generic tabular/JSONL adapter for arbitrary evaluation logs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from mensura.core.errors import AdapterError
from mensura.schema.records import OutcomeType, ScoreRecord


def load_generic_records(
    rows: Iterable[dict[str, Any]],
    *,
    benchmark_id: str,
    metric_name: str,
    system_col: str = "system_id",
    item_col: str = "item_id",
    score_col: str = "score",
    template_col: str | None = "template_id",
    run_col: str | None = "run_id",
    judge_col: str | None = "judge_id",
    outcome_type: OutcomeType = OutcomeType.CONTINUOUS,
    ordinal_levels: int | None = None,
    proxy_col: str | None = "proxy_score",
    gold_col: str | None = "is_gold_label",
) -> list[ScoreRecord]:
    """Map generic dictionary rows to canonical ScoreRecords without fabricating missing facets."""
    out: list[ScoreRecord] = []
    for idx, row in enumerate(rows):
        if system_col not in row or item_col not in row or score_col not in row:
            raise AdapterError(
                f"Generic row {idx} missing required columns ({system_col}, {item_col}, {score_col}).",
                remedy="Pass matching column names for system, item, and score.",
            )
        t_val = row.get(template_col) if template_col else None
        r_val = row.get(run_col) if run_col else None
        j_val = row.get(judge_col) if judge_col else None
        if pd.isna(t_val):
            t_val = None
        if pd.isna(r_val):
            r_val = None
        if pd.isna(j_val):
            j_val = None

        lossy: list[str] = []
        if t_val is None:
            lossy.append("generic_missing_template_id")
        if r_val is None:
            lossy.append("generic_missing_run_id")
        if j_val is None:
            lossy.append("generic_missing_judge_id")

        proxy_val = row.get(proxy_col) if proxy_col else None
        if proxy_val is not None and pd.isna(proxy_val):
            proxy_val = None
        gold_val = row.get(gold_col) if gold_col else None
        if gold_val is not None and pd.isna(gold_val):
            gold_val = None

        out.append(
            ScoreRecord(
                benchmark_id=benchmark_id,
                metric_name=metric_name,
                system_id=str(row[system_col]),
                item_id=str(row[item_col]),
                template_id=str(t_val) if t_val is not None else None,
                run_id=str(r_val) if r_val is not None else None,
                judge_id=str(j_val) if j_val is not None else None,
                score=float(row[score_col]),
                outcome_type=outcome_type,
                ordinal_levels=ordinal_levels,
                proxy_score=float(proxy_val) if proxy_val is not None else None,
                is_gold_label=bool(gold_val) if gold_val is not None else None,
                source_harness="generic",
                source_record_id=f"row:{idx}",
                lossy_source_flags=lossy,
            )
        )
    if not out:
        raise AdapterError(
            "Generic adapter received zero rows.",
            remedy="Provide a non-empty sequence of evaluation records.",
        )
    return out


def load_generic_jsonl(path: str | Path, **kwargs: Any) -> list[ScoreRecord]:
    """Load generic JSONL file via `load_generic_records`."""
    p = Path(path)
    if not p.exists():
        raise AdapterError(
            f"Generic JSONL file not found: {p.name}",
            remedy="Provide an existing JSONL path.",
        )
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return load_generic_records(rows, **kwargs)
