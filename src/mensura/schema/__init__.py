"""Schema package exports."""

from mensura.schema.records import OutcomeType, ScoreRecord
from mensura.schema.validation import (
    export_json_schema,
    validate_against_json_schema,
    validate_record_dict,
    validate_records,
)
from mensura.schema.versions import SCHEMA_VERSION_V1, SUPPORTED_SCHEMA_VERSIONS

__all__ = [
    "OutcomeType",
    "SCHEMA_VERSION_V1",
    "SUPPORTED_SCHEMA_VERSIONS",
    "ScoreRecord",
    "export_json_schema",
    "validate_against_json_schema",
    "validate_record_dict",
    "validate_records",
]
