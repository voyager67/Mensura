"""Data-driven Matplotlib plots for MENSURA EvalCards (M7)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mensura.comparison.paired import PairedComparisonResult
from mensura.estimators.base import EstimationResult


def plot_variance_decomposition(fit: EstimationResult, output_path: str | Path) -> Path:
    """Save a horizontal bar chart of estimated variance components."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    items = sorted(fit.variance_components.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(7.5, max(3.2, 0.45 * len(labels) + 1.2)))
    ax.barh(labels[::-1], values[::-1], color="#2c5282")
    ax.set_xlabel(f"Estimated Variance ({fit.scale} scale)")
    ax.set_title(
        f"MENSURA Variance Decomposition ({fit.backend_name}, {fit.evidence_status.value})"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_rho_sensitivity(comp: PairedComparisonResult, output_path: str | Path) -> Path:
    """Save a line plot showing paired SE sensitivity across cross-system correlation rho."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    rhos = [float(k.split("=")[1]) for k in comp.rho_sensitivity_se]
    ses = list(comp.rho_sensitivity_se.values())

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(rhos, ses, marker="o", linewidth=2.0, color="#1a365d")
    ax.axvline(0.0, color="#718096", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Assumed Cross-System Correlation (rho)")
    ax.set_ylabel(f"Paired Contrast SE ({comp.scale} scale)")
    ax.set_title(f"Paired SE Sensitivity: {comp.system_a} vs {comp.system_b}")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p
