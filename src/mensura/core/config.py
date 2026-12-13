"""Validated configuration and deterministic local RNG management (no global RNG state)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import Field

from mensura.core._pydantic import MensuraBaseModel, compat_field_validator
from mensura.core.errors import ConfigurationError


def make_rng(seed: int) -> np.random.Generator:
    """Create an explicit local NumPy Generator; never mutates global RNG state."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigurationError(
            f"Invalid RNG seed: {seed!r}. Must be a non-negative integer.",
            remedy="Pass an explicit integer seed >= 0 in configuration.",
        )
    return np.random.default_rng(seed)


class MensuraConfig(MensuraBaseModel):
    """Top-level validated configuration for MENSURA runs."""

    seed: int = Field(default=42, ge=0, description="Deterministic local RNG seed.")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0, description="Two-sided significance level.")
    power_target: float = Field(
        default=0.80, gt=0.0, lt=1.0, description="Target statistical power (1 - beta)."
    )
    bootstrap_replicates: int = Field(
        default=200, ge=20, description="Parametric bootstrap replicates."
    )
    bootstrap_min_success_rate: float = Field(
        default=0.90,
        gt=0.0,
        le=1.0,
        description="Minimum bootstrap fit convergence fraction required to emit intervals.",
    )
    allow_experimental: bool = Field(
        default=False,
        description="Whether to allow EXPERIMENTAL backends to execute (still blocked from STABLE gates).",
    )
    log_level: str = Field(default="INFO", description="Structured logging level.")

    @compat_field_validator("log_level")
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return upper

    @classmethod
    def from_yaml(cls, path: str | Path) -> MensuraConfig:
        p = Path(path)
        if not p.exists():
            raise ConfigurationError(
                f"Configuration file not found: {p.name}",
                remedy="Provide a valid YAML configuration file path.",
            )
        try:
            raw: Any = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            if not isinstance(raw, dict):
                raise ConfigurationError(
                    "Configuration YAML must deserialize to a mapping.",
                    remedy="Ensure the top-level YAML structure is key: value pairs.",
                )
            return cls(**raw)
        except ConfigurationError:
            raise
        except Exception as exc:
            raise ConfigurationError(
                f"Invalid configuration in {p.name}: {exc}",
                remedy="Fix the invalid configuration fields and retry.",
            ) from exc
