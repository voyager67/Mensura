"""Auditable EvalCard JSON and Markdown reporting (M7).

Never leaks API keys, raw private prompts, or absolute local filesystem paths.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mensura import __version__
from mensura.allocation.integer import AllocationResult
from mensura.comparison.paired import PairedComparisonResult
from mensura.core.logging import redact_text
from mensura.design.diagnostics import DesignDiagnosticsReport
from mensura.estimators.base import EstimationResult
from mensura.power.power import PowerSummary


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


@dataclass(frozen=True)
class EvalCard:
    """Self-contained, auditable evaluation measurement report."""

    title: str
    benchmark_id: str
    metric_name: str
    design_report: DesignDiagnosticsReport
    estimation: EstimationResult
    comparison: PairedComparisonResult | None = None
    power: PowerSummary | None = None
    allocation: AllocationResult | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mensura_version": __version__,
            "generated_utc": datetime.now(UTC).isoformat(),
            "title": self.title,
            "benchmark_id": self.benchmark_id,
            "metric_name": self.metric_name,
            "design_diagnostics": self.design_report.to_dict(),
            "estimation": self.estimation.to_dict(),
            "comparison": self.comparison.to_dict() if self.comparison else None,
            "power": self.power.to_dict() if self.power else None,
            "allocation": self.allocation.to_dict() if self.allocation else None,
            "notes": list(self.notes),
        }
        sanitized: dict[str, Any] = _sanitize(payload)
        return sanitized

    def write_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return p

    def render_markdown(self) -> str:
        d = self.to_dict()
        est = d["estimation"]
        diag = d["design_diagnostics"]
        lines = [
            f"# EvalCard: {d['title']}",
            "",
            f"- **MENSURA Version:** `{d['mensura_version']}`",
            f"- **Benchmark / Metric:** `{d['benchmark_id']}` / `{d['metric_name']}`",
            f"- **Estimator Backend:** `{est['backend_name']}` (`{est['evidence_status']}`)",
            f"- **Outcome Type / Scale:** `{est['outcome_type']}` / `{est['scale']}`",
            f"- **Observations:** {diag['n_obs']} | **Balanced:** `{diag['is_balanced']}` | **Gram Rank:** {diag['gram_rank']}",
            "",
            "## 1. Design Identifiability & Structural Floors",
            f"- **Facet Counts:** `{diag['facet_counts']}`",
            f"- **Estimable Components:** `{diag['estimable_components']}`",
            f"- **Blocked / Unidentified Components:** `{diag['blocked_components']}`",
        ]
        if diag["structural_floors"]:
            lines.append("- **Structural Floors:**")
            for fl in diag["structural_floors"]:
                lines.append(f"  - {fl}")
        if diag["warnings"]:
            lines.append("- **Design Warnings:**")
            for w in diag["warnings"]:
                lines.append(f"  - {w}")

        lines.extend(
            [
                "",
                "## 2. Estimated Variance Components",
                "",
                "| Component | Estimated Variance |",
                "|---|---|",
            ]
        )
        for comp, val in est["variance_components"].items():
            lines.append(f"| `{comp}` | {val:.6f} |")

        lines.extend(["", "## 3. System Fixed Effects", "", "| System | Estimate |", "|---|---|"])
        for sys_id, val in est["fixed_effects"].items():
            lines.append(f"| `{sys_id}` | {val:.6f} |")

        if d["comparison"] is not None:
            c = d["comparison"]
            lines.extend(
                [
                    "",
                    f"## 4. Paired Comparison: `{c['system_a']}` vs `{c['system_b']}`",
                    f"- **Contrast (`Delta_hat`):** {c['delta_hat']:+.6f} (scale: `{c['scale']}`)",
                    f"- **SE (`rho=0`):** {c['se_rho0']:.6f} | **95% CI (`rho=0`):** [{c['ci_95_rho0'][0]:+.6f}, {c['ci_95_rho0'][1]:+.6f}]",
                    f"- **Two-sided p-value (`rho=0`):** {c['p_value_two_sided_rho0']:.4g}",
                    "- **Cross-System Correlation Sensitivity (SE):** "
                    + ", ".join(f"{k}: {v:.5f}" for k, v in c["rho_sensitivity_se"].items()),
                ]
            )

        if d["power"] is not None:
            pw = d["power"]
            lines.extend(
                [
                    "",
                    "## 5. Power, MDE & Probability of Correct Sign",
                    f"- **Exact MDE (alpha={pw['alpha']}, power={pw['power_target']}):** {pw['mde_exact']:.6f} (approx: {pw['mde_approx']:.6f})",
                ]
            )
            if pw["evaluated_delta"] is not None:
                lines.append(
                    f"- **At Delta={pw['evaluated_delta']:+.4f}:** Power = {pw['power_at_delta']:.4f}, "
                    f"P(correct sign) = {pw['p_correct_sign_at_delta']:.4f}"
                )

        if d["allocation"] is not None:
            al = d["allocation"]
            lines.extend(["", "## 6. Classical D-Study Allocation"])
            if al["feasible"] and al["best_design"] is not None:
                bd = al["best_design"]
                lines.append(
                    f"- **Optimal Design (gap={al['optimality_gap']}):** "
                    f"n_i={bd['n_i']}, n_t={bd['n_t']}, n_r={bd['n_r']}, n_j={bd['n_j']} | "
                    f"MDE={bd['mde_exact']:.4f} | Cost={bd['total_cost']:.2f}"
                )
            else:
                lines.append(f"- **INFEASIBLE:** {al['infeasibility_reason']}")

        if d["notes"]:
            lines.extend(["", "## Notes"])
            for n in d["notes"]:
                lines.append(f"- {n}")

        return "\n".join(lines) + "\n"

    def write_markdown(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.render_markdown(), encoding="utf-8")
        return p
