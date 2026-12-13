"""Streaming JSONL reader and writer for canonical ScoreRecords."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from mensura.core._pydantic import model_to_dict
from mensura.core.errors import IngestionError
from mensura.schema.records import ScoreRecord
from mensura.schema.validation import validate_record_dict


def write_jsonl(records: Iterable[ScoreRecord], path: str | Path) -> Path:
    """Stream ScoreRecords to a UTF-8 JSONL file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("w", encoding="utf-8") as fh:
            for rec in records:
                validated = rec if isinstance(rec, ScoreRecord) else validate_record_dict(rec)
                fh.write(json.dumps(model_to_dict(validated), sort_keys=True) + "\n")
    except Exception as exc:
        if isinstance(exc, IngestionError):
            raise
        raise IngestionError(
            f"Failed writing JSONL file {p.name}: {exc}",
            remedy="Check path permissions and ensure all records are valid ScoreRecords.",
        ) from exc
    return p


def iter_jsonl(path: str | Path) -> Iterator[ScoreRecord]:
    """Lazily stream and validate ScoreRecords from a JSONL file."""
    p = Path(path)
    if not p.exists():
        raise IngestionError(
            f"JSONL file not found: {p.name}",
            remedy="Provide an existing JSONL file path.",
        )
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise IngestionError(
                    f"Malformed JSON at line {line_no} in {p.name}: {exc}",
                    remedy="Fix the JSON syntax error on that line.",
                    details={"line": line_no},
                ) from exc
            yield validate_record_dict(raw)


def read_jsonl(path: str | Path) -> list[ScoreRecord]:
    """Read all ScoreRecords from a JSONL file."""
    return list(iter_jsonl(path))
