"""Canonical typed evaluation score record y[s, i, t, r, j] (Schema v1)."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, root_validator, validator

from mensura.schema.versions import SCHEMA_VERSION_V1, SUPPORTED_SCHEMA_VERSIONS


class OutcomeType(str, Enum):
    """Statistical outcome scale of the score observation."""

    CONTINUOUS = "continuous"
    BINARY = "binary"
    ORDINAL = "ordinal"


class ScoreRecord(BaseModel):
    """Canonical observation record corresponding to y[s, i, t, r, j].

    Facets:
    - system_id (s): named evaluated system (fixed object of comparison).
    - item_id (i): benchmark item identifier.
    - template_id (t): prompt/template rendering identifier (None if missing in source).
    - run_id (r): stochastic generation replicate nested within (s, i, t) (None if missing).
    - judge_id (j): judge/scorer configuration applied to generated output (None if missing).

    Missing facets MUST be stored as None rather than fabricated defaults.
    """

    schema_version: str = Field(default=SCHEMA_VERSION_V1)
    benchmark_id: str = Field(..., min_length=1, description="Benchmark or task identifier.")
    metric_name: str = Field(..., min_length=1, description="Metric name as defined by scorer.")
    system_id: str = Field(..., min_length=1, description="Evaluated system s (fixed effect).")
    item_id: str = Field(..., min_length=1, description="Benchmark item i.")
    template_id: str | None = Field(
        default=None,
        description="Prompt/template rendering t. Must be None if absent in source.",
    )
    run_id: str | None = Field(
        default=None,
        description="Generated output replicate r nested within (s, i, t). None if absent.",
    )
    judge_id: str | None = Field(
        default=None,
        description="Judge/scorer configuration j applied to generated output. None if absent.",
    )
    score: float = Field(..., description="Numeric observation value y[s,i,t,r,j].")
    outcome_type: OutcomeType = Field(
        default=OutcomeType.CONTINUOUS,
        description="Outcome type: continuous, binary, or ordinal.",
    )
    ordinal_levels: int | None = Field(
        default=None,
        ge=3,
        description="Number of ordered categories if outcome_type == 'ordinal'.",
    )
    proxy_score: float | None = Field(
        default=None,
        description="Optional proxy/cheap-judge score f for PPI workflows.",
    )
    is_gold_label: bool | None = Field(
        default=None,
        description="Whether `score` is a gold/human label in PPI workflows.",
    )
    source_harness: str | None = Field(
        default=None,
        description="Origin harness identifier (e.g., lm_eval, inspect_ai, olmes, generic).",
    )
    source_record_id: str | None = Field(
        default=None,
        description="Opaque upstream record/sample ID for provenance auditing.",
    )
    lossy_source_flags: list[str] = Field(
        default_factory=list,
        description="Explicit disclosures of upstream fields lost before ingestion.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional non-identifying metadata (never store raw private prompts/secrets).",
    )

    class Config:
        extra = "forbid"
        use_enum_values = True

    @validator("schema_version")
    def _validate_schema_version(cls, v: str) -> str:
        if v not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema_version {v!r}; supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        return v

    @validator("template_id", "run_id", "judge_id")
    def _validate_optional_nonempty(cls, v: str | None) -> str | None:
        if v is not None and len(v.strip()) == 0:
            raise ValueError("Facet identifiers must be non-empty strings or None (never blank).")
        return v

    @validator("score", "proxy_score")
    def _validate_finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("Score values must be finite numbers (no NaN or Inf).")
        return v

    @root_validator
    def _validate_outcome_constraints(cls, values: dict[str, Any]) -> dict[str, Any]:
        outcome_type = values.get("outcome_type")
        score = values.get("score")
        ordinal_levels = values.get("ordinal_levels")

        if outcome_type == OutcomeType.BINARY.value or outcome_type == OutcomeType.BINARY:
            if score is not None and score not in (0.0, 1.0):
                raise ValueError(f"Binary outcome requires score in {{0.0, 1.0}}, got {score!r}.")
        elif outcome_type == OutcomeType.ORDINAL.value or outcome_type == OutcomeType.ORDINAL:
            if score is not None and float(score) != int(score):
                raise ValueError(f"Ordinal outcome requires integer-coded score, got {score!r}.")
            if ordinal_levels is not None and score is not None:
                if not (0 <= int(score) < ordinal_levels or 1 <= int(score) <= ordinal_levels):
                    raise ValueError(
                        f"Ordinal score {score} out of range for ordinal_levels={ordinal_levels}."
                    )
        return values

    def output_key(self) -> tuple[str, str, str | None, str | None]:
        """Return the generated-output nesting key (s, i, t, r) shared across judges j."""
        return (self.system_id, self.item_id, self.template_id, self.run_id)
