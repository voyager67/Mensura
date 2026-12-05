"""Design diagnostics package exports."""

from mensura.design.diagnostics import (
    ComponentDiagnostic,
    DesignDiagnosticsReport,
    diagnose_design,
)
from mensura.design.incidence import (
    ALL_VARIANCE_COMPONENTS,
    PAIRED_VARIANCE_COMPONENTS,
    DesignStructure,
    build_design_structure,
)
from mensura.design.pipeline import run_design_gate
from mensura.design.rank import RankAnalysisResult, compute_reml_gram_rank

__all__ = [
    "ALL_VARIANCE_COMPONENTS",
    "ComponentDiagnostic",
    "DesignDiagnosticsReport",
    "DesignStructure",
    "PAIRED_VARIANCE_COMPONENTS",
    "RankAnalysisResult",
    "build_design_structure",
    "compute_reml_gram_rank",
    "diagnose_design",
    "run_design_gate",
]
