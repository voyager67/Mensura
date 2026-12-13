"""PyArrow Parquet I/O for canonical MENSURA ScoreRecords."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mensura.core._pydantic import model_to_dict
from mensura.core.errors import IngestionError
from mensura.schema.records import ScoreRecord
from mensura.schema.validation import validate_records
from mensura.schema.versions import SCHEMA_VERSION_V1

ARROW_SCHEMA_V1 = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("benchmark_id", pa.string(), nullable=False),
        pa.field("metric_name", pa.string(), nullable=False),
        pa.field("system_id", pa.string(), nullable=False),
        pa.field("item_id", pa.string(), nullable=False),
        pa.field("template_id", pa.string(), nullable=True),
        pa.field("run_id", pa.string(), nullable=True),
        pa.field("judge_id", pa.string(), nullable=True),
        pa.field("score", pa.float64(), nullable=False),
        pa.field("outcome_type", pa.string(), nullable=False),
        pa.field("ordinal_levels", pa.int64(), nullable=True),
        pa.field("proxy_score", pa.float64(), nullable=True),
        pa.field("is_gold_label", pa.bool_(), nullable=True),
        pa.field("source_harness", pa.string(), nullable=True),
        pa.field("source_record_id", pa.string(), nullable=True),
        pa.field("lossy_source_flags_json", pa.string(), nullable=False),
        pa.field("metadata_json", pa.string(), nullable=False),
    ],
    metadata={b"mensura_schema_version": SCHEMA_VERSION_V1.encode("utf-8")},
)


def records_to_table(records: Iterable[ScoreRecord]) -> pa.Table:
    """Convert validated ScoreRecords into a typed PyArrow Table."""
    validated = validate_records(records)
    rows = []
    for rec in validated:
        d = model_to_dict(rec)
        rows.append(
            {
                "schema_version": d["schema_version"],
                "benchmark_id": d["benchmark_id"],
                "metric_name": d["metric_name"],
                "system_id": d["system_id"],
                "item_id": d["item_id"],
                "template_id": d["template_id"],
                "run_id": d["run_id"],
                "judge_id": d["judge_id"],
                "score": float(d["score"]),
                "outcome_type": str(d["outcome_type"]),
                "ordinal_levels": d["ordinal_levels"],
                "proxy_score": d["proxy_score"],
                "is_gold_label": d["is_gold_label"],
                "source_harness": d["source_harness"],
                "source_record_id": d["source_record_id"],
                "lossy_source_flags_json": json.dumps(d["lossy_source_flags"], sort_keys=True),
                "metadata_json": json.dumps(d["metadata"], sort_keys=True),
            }
        )
    if not rows:
        arrays = [pa.array([], type=field.type) for field in ARROW_SCHEMA_V1]
        return pa.Table.from_arrays(arrays, schema=ARROW_SCHEMA_V1)
    return pa.Table.from_pylist(rows, schema=ARROW_SCHEMA_V1)


def write_parquet(records: Iterable[ScoreRecord], path: str | Path) -> Path:
    """Write ScoreRecords to a Parquet file with schema metadata."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    table = records_to_table(records)
    try:
        pq.write_table(table, p)
    except Exception as exc:
        raise IngestionError(
            f"Failed writing Parquet file {p.name}: {exc}",
            remedy="Check directory permissions and available disk space.",
        ) from exc
    return p


def read_parquet(path: str | Path) -> list[ScoreRecord]:
    """Read and validate ScoreRecords from a Parquet file."""
    p = Path(path)
    if not p.exists():
        raise IngestionError(
            f"Parquet file not found: {p.name}",
            remedy="Verify the file path exists before reading.",
        )
    try:
        table = pq.read_table(p)
    except Exception as exc:
        raise IngestionError(
            f"Failed reading Parquet file {p.name}: {exc}",
            remedy="Ensure the file is a valid Parquet file written by MENSURA.",
        ) from exc

    raw_rows: list[dict[str, object]] = []
    for row in table.to_pylist():
        raw_rows.append(
            {
                "schema_version": row["schema_version"],
                "benchmark_id": row["benchmark_id"],
                "metric_name": row["metric_name"],
                "system_id": row["system_id"],
                "item_id": row["item_id"],
                "template_id": row["template_id"],
                "run_id": row["run_id"],
                "judge_id": row["judge_id"],
                "score": row["score"],
                "outcome_type": row["outcome_type"],
                "ordinal_levels": row["ordinal_levels"],
                "proxy_score": row["proxy_score"],
                "is_gold_label": row["is_gold_label"],
                "source_harness": row["source_harness"],
                "source_record_id": row["source_record_id"],
                "lossy_source_flags": json.loads(row.get("lossy_source_flags_json") or "[]"),
                "metadata": json.loads(row.get("metadata_json") or "{}"),
            }
        )
    return validate_records(raw_rows)


def records_to_dataframe(records: Iterable[ScoreRecord]) -> pd.DataFrame:
    """Convert ScoreRecords to a pandas DataFrame preserving None for missing facets."""
    validated = validate_records(records)
    return pd.DataFrame([model_to_dict(r) for r in validated])
