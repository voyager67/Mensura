"""JSON Schema export and strict batch validation for canonical records."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import jsonschema

from mensura.core._pydantic import PYDANTIC_V2, model_json_schema
from mensura.core.errors import SchemaValidationError
from mensura.schema.records import ScoreRecord

_NULLABLE_FIELDS = frozenset(
    {
        "template_id",
        "run_id",
        "judge_id",
        "ordinal_levels",
        "proxy_score",
        "is_gold_label",
        "source_harness",
        "source_record_id",
    }
)


def export_json_schema(output_path: str | Path | None = None) -> dict[str, Any]:
    """Generate JSON Schema for ScoreRecord compatible with both Pydantic v1 and v2."""
    schema: dict[str, Any] = model_json_schema(ScoreRecord)
    schema["additionalProperties"] = False
    if not PYDANTIC_V2:
        schema["$schema"] = "http://json-schema.org/draft-07/schema#"
        props = schema.get("properties", {})
        for field_name in _NULLABLE_FIELDS:
            if field_name in props and isinstance(props[field_name], dict):
                prop_type = props[field_name].get("type")
                if isinstance(prop_type, str):
                    props[field_name]["type"] = [prop_type, "null"]
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")
    return schema


def validate_record_dict(raw: dict[str, Any]) -> ScoreRecord:
    """Validate a raw dictionary into a ScoreRecord, raising SchemaValidationError on failure."""
    if not isinstance(raw, dict):
        raise SchemaValidationError(
            f"Expected record dict, got {type(raw).__name__}.",
            remedy="Ensure each evaluation record is a JSON object matching ScoreRecord v1.",
        )
    try:
        return ScoreRecord(**raw)
    except Exception as exc:
        raise SchemaValidationError(
            f"Canonical ScoreRecord validation failed: {exc}",
            remedy="Remove unknown fields, fix types/outcome ranges, or use an adapter.",
        ) from exc


def validate_records(raw_records: Iterable[dict[str, Any] | ScoreRecord]) -> list[ScoreRecord]:
    """Validate an iterable of raw dicts or ScoreRecords."""
    validated: list[ScoreRecord] = []
    for idx, item in enumerate(raw_records):
        if isinstance(item, ScoreRecord):
            validated.append(item)
        else:
            try:
                validated.append(validate_record_dict(item))
            except SchemaValidationError as exc:
                raise SchemaValidationError(
                    f"Record at index {idx} failed validation: {exc.message}",
                    remedy=exc.remedy,
                    details={"index": idx},
                ) from exc
    return validated


def validate_against_json_schema(raw: dict[str, Any]) -> None:
    """Validate a raw dictionary directly against the exported JSON Schema."""
    schema = export_json_schema()
    try:
        jsonschema.validate(instance=raw, schema=schema)
    except jsonschema.ValidationError as exc:
        raise SchemaValidationError(
            f"JSON Schema validation failed: {exc.message}",
            remedy="Check field names, required keys, and allowed types against ScoreRecord v1.",
        ) from exc
