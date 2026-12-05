"""Base types and validation gates for M4 statistical estimators."""

from __future__ import annotations

from dataclasses import dataclass, field

from mensura.core.errors import ValidationGateError
from mensura.core.registry import EvidenceStatus
from mensura.design.diagnostics import DesignDiagnosticsReport


@dataclass(frozen=True)
class EstimationResult:
    """Standardized output of any MENSURA variance-component estimator."""

    backend_name: str
    evidence_status: EvidenceStatus
    validated_for_downstream: bool
    outcome_type: str
    scale: str  # "identity" for Gaussian LMM/MoM, "logit" for binary GLMM
    n_obs: int
    converged: bool
    fixed_effects: dict[str, float]  # system_id -> estimate on model scale
    variance_components: dict[str, float]  # estimable component -> non-negative sigma^2
    raw_unconstrained_variance_components: dict[str, float] | None
    log_likelihood: float | None
    design_report: DesignDiagnosticsReport
    marginal_system_means: dict[str, float] | None = None  # probability scale for binary GLMM
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def assert_downstream_allowed(self, *, allow_experimental: bool = False) -> None:
        """Enforce M4 -> M5/M6 validation gate."""
        if not self.converged:
            raise ValidationGateError(
                f"Estimator `{self.backend_name}` did not converge; downstream M5/M6 blocked.",
                remedy="Inspect design conditioning, increase sample size, or inspect estimator warnings.",
            )
        if not self.validated_for_downstream and not allow_experimental:
            raise ValidationGateError(
                f"Estimator `{self.backend_name}` has status {self.evidence_status.value} and is not "
                "validated for downstream M5/M6 consumption.",
                remedy="Use a STABLE validated backend or explicitly pass allow_experimental=True for exploratory analysis.",
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend_name": self.backend_name,
            "evidence_status": self.evidence_status.value,
            "validated_for_downstream": self.validated_for_downstream,
            "outcome_type": self.outcome_type,
            "scale": self.scale,
            "n_obs": self.n_obs,
            "converged": self.converged,
            "fixed_effects": dict(self.fixed_effects),
            "variance_components": dict(self.variance_components),
            "raw_unconstrained_variance_components": (
                dict(self.raw_unconstrained_variance_components)
                if self.raw_unconstrained_variance_components is not None
                else None
            ),
            "log_likelihood": self.log_likelihood,
            "marginal_system_means": (
                dict(self.marginal_system_means) if self.marginal_system_means is not None else None
            ),
            "warnings": list(self.warnings),
        }
