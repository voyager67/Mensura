"""Per-component identifiability diagnostics, structural floors, and actionable remedies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from mensura.core.registry import EvidenceStatus
from mensura.design.incidence import (
    ALL_VARIANCE_COMPONENTS,
    DesignStructure,
    build_design_structure,
)
from mensura.design.rank import RankAnalysisResult, compute_reml_gram_rank
from mensura.schema.records import OutcomeType, ScoreRecord


@dataclass(frozen=True)
class ComponentDiagnostic:
    """Identifiability verdict for a single variance component."""

    component: str
    status: EvidenceStatus  # STABLE (estimable) or UNIDENTIFIED
    estimable: bool
    reason: str
    confounded_with: tuple[str, ...] = ()
    remedy: str | None = None


@dataclass(frozen=True)
class DesignDiagnosticsReport:
    """Complete M3 design identifiability and structural-floor report."""

    n_obs: int
    outcome_types: tuple[str, ...]
    facet_counts: dict[str, int]
    missing_facets: tuple[str, ...]
    is_balanced: bool
    balance_issues: tuple[str, ...]
    connected_components: dict[str, int]
    components: dict[str, ComponentDiagnostic]
    estimable_components: tuple[str, ...]
    blocked_components: tuple[str, ...]
    structural_floors: tuple[str, ...]
    gram_rank: int
    collinear_pairs: tuple[tuple[str, str, float], ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_obs": self.n_obs,
            "outcome_types": list(self.outcome_types),
            "facet_counts": dict(self.facet_counts),
            "missing_facets": list(self.missing_facets),
            "is_balanced": self.is_balanced,
            "balance_issues": list(self.balance_issues),
            "connected_components": dict(self.connected_components),
            "estimable_components": list(self.estimable_components),
            "blocked_components": list(self.blocked_components),
            "structural_floors": list(self.structural_floors),
            "gram_rank": self.gram_rank,
            "collinear_pairs": [
                {"a": a, "b": b, "cosine_similarity": round(sim, 6)}
                for a, b, sim in self.collinear_pairs
            ],
            "components": {
                k: {
                    "status": v.status.value,
                    "estimable": v.estimable,
                    "reason": v.reason,
                    "confounded_with": list(v.confounded_with),
                    "remedy": v.remedy,
                }
                for k, v in self.components.items()
            },
            "warnings": list(self.warnings),
        }


_REMEDY_BY_COMPONENT: dict[str, str] = {
    "i": "Evaluate across >=2 distinct benchmark items.",
    "t": "Evaluate across >=2 distinct prompt/template renderings.",
    "j": "Score outputs with >=2 distinct judges/scorers.",
    "si": "Evaluate >=2 systems across >=2 shared items.",
    "st": "Cross >=2 systems with >=2 prompt/template renderings.",
    "sj": "Score >=2 systems with >=2 judges/scorers.",
    "it": "Cross >=2 items with >=2 templates.",
    "ij": "Score >=2 items with >=2 judges.",
    "tj": "Score >=2 templates with >=2 judges.",
    "sit": "Cross >=2 systems, >=2 items, and >=2 templates with replication below (s,i,t) (repeated runs or multiple judges).",
    "sij": "Cross >=2 systems, >=2 items, and >=2 judges with replication below (s,i,j).",
    "stj": "Cross >=2 systems, >=2 templates, and >=2 judges with replication below (s,t,j).",
    "itj": "Cross >=2 items, >=2 templates, and >=2 judges with replication below (i,t,j).",
    "sitj": "Cross >=2 systems, >=2 items, >=2 templates, and >=2 judges with >=2 runs per (s,i,t) cell.",
    "run": "Collect >=2 stochastic runs per (s,i,t) cell AND >=2 judges per generated output (or use a fixed deterministic observation model).",
    "e": "Collect >=2 judges per generated output (s,i,t,r) to separate judge-event residual from run variance.",
}


def diagnose_design(
    records: Sequence[ScoreRecord],
    *,
    candidate_components: Sequence[str] | None = None,
) -> tuple[DesignStructure, DesignDiagnosticsReport]:
    """Run full M3 structural, connectedness, and REML Gram-rank identifiability diagnostics."""
    structure = build_design_structure(records)
    requested = (
        tuple(candidate_components) if candidate_components is not None else ALL_VARIANCE_COMPONENTS
    )
    outcome_types = tuple(sorted({str(r.outcome_type) for r in records}))

    n_s = len(structure.systems)
    n_i = len(structure.items)
    n_t = len(structure.templates)
    n_j = len(structure.judges)
    n_r_max = structure.runs_per_cell_max

    # Pre-filter structurally absent or single-level components before running Gram rank
    structurally_eligible: list[str] = []
    pre_blocked: dict[str, ComponentDiagnostic] = {}

    for comp in requested:
        if comp == "e":
            structurally_eligible.append("e")
            continue
        if comp not in structure.incidence:
            pre_blocked[comp] = ComponentDiagnostic(
                component=comp,
                status=EvidenceStatus.UNIDENTIFIED,
                estimable=False,
                reason=f"Required facet(s) missing from records (missing_facets={list(structure.missing_facets)}).",
                remedy=_REMEDY_BY_COMPONENT.get(comp),
            )
            continue

        # Facet multiplicity requirements
        needs_s = "s" in comp and comp != "run"
        needs_i = "i" in comp
        needs_t = "t" in comp
        needs_j = "j" in comp

        fail_reasons: list[str] = []
        if needs_s and n_s < 2:
            fail_reasons.append(f"requires >=2 systems (found {n_s})")
        if needs_i and n_i < 2:
            fail_reasons.append(f"requires >=2 items (found {n_i})")
        if needs_t and n_t < 2:
            fail_reasons.append(f"requires >=2 templates (found {n_t})")
        if needs_j and n_j < 2:
            fail_reasons.append(f"requires >=2 judges (found {n_j})")
        if comp == "run" and n_r_max < 2:
            fail_reasons.append(f"requires >=2 runs in at least one (s,i,t) cell (max={n_r_max})")

        if fail_reasons:
            pre_blocked[comp] = ComponentDiagnostic(
                component=comp,
                status=EvidenceStatus.UNIDENTIFIED,
                estimable=False,
                reason="; ".join(fail_reasons),
                remedy=_REMEDY_BY_COMPONENT.get(comp),
            )
            continue

        structurally_eligible.append(comp)

    # Exact REML projected Gram-matrix rank check on all structurally eligible components
    rank_res: RankAnalysisResult = compute_reml_gram_rank(structure, structurally_eligible)

    # Build confounding adjacency map from collinear pairs
    confound_map: dict[str, set[str]] = {c: set() for c in structurally_eligible}
    for ca, cb, _ in rank_res.collinear_pairs:
        confound_map[ca].add(cb)
        confound_map[cb].add(ca)

    # Note: If `run` and `e` are collinear (e.g. 1 judge per output) or highest interaction and `e`
    # are collinear (e.g. 1 run per cell), `e` remains the residual error term while the higher-level
    # term that cannot be separated from `e` is explicitly marked UNIDENTIFIED/confounded with `e`!
    components_out: dict[str, ComponentDiagnostic] = dict(pre_blocked)
    dependent_set = set(rank_res.linearly_dependent_components)

    for comp in structurally_eligible:
        if comp in rank_res.zero_energy_components:
            components_out[comp] = ComponentDiagnostic(
                component=comp,
                status=EvidenceStatus.UNIDENTIFIED,
                estimable=False,
                reason="Zero projected variance energy orthogonal to fixed system effects.",
                remedy=_REMEDY_BY_COMPONENT.get(comp),
            )
        elif comp in dependent_set:
            peers = tuple(sorted(confound_map.get(comp, set())))
            if comp == "e" and peers:
                # Residual `e` absorbs confounded observation-level variation ONLY if reported transparently;
                # however per M3 strict discipline, if `e` is collinear with another active candidate,
                # we keep `e` estimable as composite observation-level residual and block the confounded peer(s).
                components_out[comp] = ComponentDiagnostic(
                    component=comp,
                    status=EvidenceStatus.STABLE,
                    estimable=True,
                    reason=(
                        f"Estimable only as composite observation-level residual; confounded with {list(peers)} "
                        "(those components are blocked)."
                    ),
                    confounded_with=peers,
                    remedy=_REMEDY_BY_COMPONENT.get("e"),
                )
            else:
                peer_desc = (
                    f"collinear with {list(peers)}"
                    if peers
                    else "linearly dependent in REML covariance basis"
                )
                components_out[comp] = ComponentDiagnostic(
                    component=comp,
                    status=EvidenceStatus.UNIDENTIFIED,
                    estimable=False,
                    reason=f"Confounded / non-identifiable: {peer_desc}.",
                    confounded_with=peers,
                    remedy=_REMEDY_BY_COMPONENT.get(comp),
                )
        else:
            components_out[comp] = ComponentDiagnostic(
                component=comp,
                status=EvidenceStatus.STABLE,
                estimable=True,
                reason="Linearly independent in REML projected covariance basis.",
            )

    # Structural variance floors & warnings
    floors: list[str] = []
    warnings: list[str] = []
    if n_j <= 1:
        floors.append(
            "Single-judge / missing-judge design (n_j <= 1): system-by-judge variance (sigma2_sj / n_j) "
            "is unidentifiable and creates an irreducible variance floor not reduced by adding items or runs."
        )
    if n_t <= 1:
        floors.append(
            "Single-template / missing-template design (n_t <= 1): system-by-template variance (sigma2_st / n_t) "
            "is unidentifiable and creates a template variance floor not reduced by adding items."
        )
    for graph_name, n_cc in structure.connected_components.items():
        if n_cc > 1:
            warnings.append(
                f"Disconnected design graph `{graph_name}` has {n_cc} connected components; "
                "cross-component system contrasts are not directly connected."
            )
    if OutcomeType.ORDINAL.value in outcome_types:
        warnings.append(
            "Ordinal outcome records detected: ordinal variance-component estimation and MDE are UNAVAILABLE in v0.1.0."
        )

    estimable = tuple(c for c in requested if components_out[c].estimable)
    blocked = tuple(c for c in requested if not components_out[c].estimable)

    report = DesignDiagnosticsReport(
        n_obs=structure.n_obs,
        outcome_types=outcome_types,
        facet_counts={
            "systems": n_s,
            "items": n_i,
            "templates": n_t,
            "runs_per_cell_min": structure.runs_per_cell_min,
            "runs_per_cell_max": structure.runs_per_cell_max,
            "judges": n_j,
        },
        missing_facets=structure.missing_facets,
        is_balanced=structure.is_balanced,
        balance_issues=structure.balance_issues,
        connected_components=structure.connected_components,
        components=components_out,
        estimable_components=estimable,
        blocked_components=blocked,
        structural_floors=tuple(floors),
        gram_rank=rank_res.gram_rank,
        collinear_pairs=rank_res.collinear_pairs,
        warnings=tuple(warnings),
    )
    return structure, report
