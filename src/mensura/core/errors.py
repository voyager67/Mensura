"""Explicit error hierarchy for MENSURA with structured exit codes and remedies."""

from __future__ import annotations

from typing import Any


class MensuraError(Exception):
    """Base exception for all MENSURA errors."""

    exit_code: int = 1
    code: str = "MENSURA_ERROR"

    def __init__(
        self,
        message: str,
        *,
        remedy: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy
        self.details = details or {}

    def format_user_message(self) -> str:
        parts = [f"[{self.code}] {self.message}"]
        if self.remedy:
            parts.append(f"Remedy: {self.remedy}")
        return "\n".join(parts)


class SchemaValidationError(MensuraError):
    """Raised when canonical records fail schema validation."""

    exit_code = 2
    code = "SCHEMA_VALIDATION_ERROR"


class IngestionError(MensuraError):
    """Raised when reading, writing, or verifying evaluation files/manifests fails."""

    exit_code = 3
    code = "INGESTION_ERROR"


class AdapterError(MensuraError):
    """Raised when an upstream harness adapter encounters malformed or unsupported input."""

    exit_code = 4
    code = "ADAPTER_ERROR"


class DesignIdentifiabilityError(MensuraError):
    """Raised when a design cannot identify requested variance components or contrasts."""

    exit_code = 5
    code = "DESIGN_IDENTIFIABILITY_ERROR"


class EstimationError(MensuraError):
    """Raised when statistical estimation fails, diverges, or receives invalid input."""

    exit_code = 6
    code = "ESTIMATION_ERROR"


class FeatureUnavailableError(MensuraError):
    """Raised when a feature is explicitly UNAVAILABLE in the current release/environment."""

    exit_code = 7
    code = "FEATURE_UNAVAILABLE"


class ValidationGateError(MensuraError):
    """Raised when a downstream stage attempts to consume an unvalidated upstream result."""

    exit_code = 8
    code = "VALIDATION_GATE_ERROR"


class ConfigurationError(MensuraError):
    """Raised when configuration values are invalid or missing."""

    exit_code = 9
    code = "CONFIGURATION_ERROR"
