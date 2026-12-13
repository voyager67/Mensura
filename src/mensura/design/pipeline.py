"""Hard M3 identifiability gate preventing blocked components from reaching estimators."""

from __future__ import annotations

from collections.abc import Sequence

from mensura.core.errors import DesignIdentifiabilityError, FeatureUnavailableError
from mensura.design.diagnostics import DesignDiagnosticsReport, diagnose_design
from mensura.design.incidence import DesignStructure
from mensura.schema.records import OutcomeType, ScoreRecord


def run_design_gate(
    records: Sequence[ScoreRecord],
    *,
    requested_components: Sequence[str] | None = None,
    require_balanced: bool = False,
    allow_ordinal: bool = False,
) -> tuple[DesignStructure, DesignDiagnosticsReport, tuple[str, ...]]:
    """Run M3 diagnostics and enforce strict estimation gates.

    Returns (structure, report, validated_estimable_components).
    Raises:
    - FeatureUnavailableError if ordinal outcomes are present and `allow_ordinal=False`.
    - DesignIdentifiabilityError if any explicitly requested component is blocked or if
      `require_balanced=True` on an unbalanced design.
    """
    structure, report = diagnose_design(records, candidate_components=requested_components)

    if not allow_ordinal and OutcomeType.ORDINAL.value in report.outcome_types:
        raise FeatureUnavailableError(
            "Ordinal variance-component estimation and MDE are UNAVAILABLE in MENSURA v0.1.0.",
            remedy=(
                "Ordinal records can be ingested and summarized, but no verified licensed cumulative-link "
                "mixed model (CLMM) backend is included in v0.1.0."
            ),
            details={"outcome_types": list(report.outcome_types)},
        )

    if len(report.outcome_types) > 1:
        raise DesignIdentifiabilityError(
            f"Mixed outcome types in a single estimation call: {list(report.outcome_types)}.",
            remedy="Partition records by metric/outcome_type before running variance estimation.",
        )

    if require_balanced and not report.is_balanced:
        raise DesignIdentifiabilityError(
            f"Design is unbalanced; balanced estimator rejected it. Issues: {list(report.balance_issues)}",
            remedy="Use the crossed REML or GLMM estimator for unbalanced designs, or collect the missing cells.",
            details={"balance_issues": list(report.balance_issues)},
        )

    if requested_components is not None:
        blocked_req = [c for c in requested_components if c in report.blocked_components]
        if blocked_req:
            reasons = {c: report.components[c].reason for c in blocked_req}
            remedies = {c: report.components[c].remedy for c in blocked_req}
            raise DesignIdentifiabilityError(
                f"Requested variance components are non-identifiable / blocked by M3: {blocked_req}.",
                remedy=f"Drop blocked components or repair design. Details: {remedies}",
                details={"blocked": blocked_req, "reasons": reasons},
            )

    return structure, report, report.estimable_components
