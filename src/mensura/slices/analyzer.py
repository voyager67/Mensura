"""B10 Fairness & Slice Analysis: Subgroup/intersectional metrics, small-cell suppression, and multiplicity control.

Privacy & safety invariants:
- NEVER infers protected or sensitive attributes. Uses ONLY explicitly supplied, authorized metadata columns.
- Suppresses unsafe small cells below `min_cell_count` (default 10) to prevent noisy claims and re-identification.
- Applies Benjamini-Hochberg FDR or Bonferroni multiplicity correction across slice tests.
- Distinguishes descriptive disparity from normative/legal fairness conclusions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from mensura.schema.records import ScoreRecord


@dataclass(frozen=True)
class SliceResult:
    slice_key: str
    n_obs: int
    suppressed: bool
    mean_score: float | None
    se: float | None
    ci_95: tuple[float, float] | None
    diff_vs_overall: float | None
    p_value_raw: float | None
    p_value_adjusted: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_key": self.slice_key,
            "n_obs": self.n_obs,
            "suppressed": self.suppressed,
            "mean_score": self.mean_score,
            "se": self.se,
            "ci_95": list(self.ci_95) if self.ci_95 else None,
            "diff_vs_overall": self.diff_vs_overall,
            "p_value_raw": self.p_value_raw,
            "p_value_adjusted": self.p_value_adjusted,
        }


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=np.float64)[order]
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * float(m) / float(i + 1))
        adj[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    return [float(x) for x in out]


def analyze_slices(
    records: Sequence[ScoreRecord],
    *,
    slice_columns: Sequence[str],
    min_cell_count: int = 10,
    multiplicity: str = "bh",  # "bh" | "bonferroni" | "none"
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute per-slice & intersectional subgroup metrics with small-cell suppression & multiplicity control."""
    if not records:
        raise ValueError("Cannot run slice analysis on empty records.")
    if not slice_columns:
        raise ValueError(
            "Specify at least one explicitly authorized metadata column in `slice_columns`."
        )

    all_scores = np.array([float(r.score) for r in records], dtype=np.float64)
    overall_mean = float(np.mean(all_scores))

    buckets: dict[str, list[float]] = {}
    missing_count = 0
    for r in records:
        vals = [r.metadata.get(col) for col in slice_columns]
        if any(v is None for v in vals):
            missing_count += 1
            continue
        key = " & ".join(f"{c}={v}" for c, v in zip(slice_columns, vals, strict=True))
        buckets.setdefault(key, []).append(float(r.score))

    raw_rows: list[dict[str, Any]] = []
    unsuppressed_pvals: list[float] = []
    unsuppressed_indices: list[int] = []

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    for key in sorted(buckets.keys()):
        arr = np.asarray(buckets[key], dtype=np.float64)
        n = arr.size
        if n < min_cell_count:
            raw_rows.append(
                {
                    "slice_key": key,
                    "n_obs": int(n),
                    "suppressed": True,
                    "mean_score": None,
                    "se": None,
                    "ci_95": None,
                    "diff_vs_overall": None,
                    "p_value_raw": None,
                }
            )
            continue
        m_val = float(np.mean(arr))
        se_val = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        diff = m_val - overall_mean
        p_raw = float(2.0 * stats.norm.sf(abs(diff) / se_val)) if se_val > 1e-12 else 1.0
        unsuppressed_indices.append(len(raw_rows))
        unsuppressed_pvals.append(p_raw)
        raw_rows.append(
            {
                "slice_key": key,
                "n_obs": int(n),
                "suppressed": False,
                "mean_score": m_val,
                "se": se_val,
                "ci_95": (m_val - z_crit * se_val, m_val + z_crit * se_val),
                "diff_vs_overall": diff,
                "p_value_raw": p_raw,
            }
        )

    if multiplicity == "bh":
        adj_pvals = benjamini_hochberg(unsuppressed_pvals)
    elif multiplicity == "bonferroni":
        adj_pvals = [min(1.0, p * len(unsuppressed_pvals)) for p in unsuppressed_pvals]
    else:
        adj_pvals = list(unsuppressed_pvals)

    adj_map = dict(zip(unsuppressed_indices, adj_pvals, strict=True))
    results: list[SliceResult] = []
    for idx, row in enumerate(raw_rows):
        results.append(
            SliceResult(
                slice_key=row["slice_key"],
                n_obs=row["n_obs"],
                suppressed=row["suppressed"],
                mean_score=row["mean_score"],
                se=row["se"],
                ci_95=row["ci_95"],
                diff_vs_overall=row["diff_vs_overall"],
                p_value_raw=row["p_value_raw"],
                p_value_adjusted=adj_map.get(idx),
            )
        )

    valid_means = [
        (r.slice_key, r.mean_score)
        for r in results
        if not r.suppressed and r.mean_score is not None
    ]
    worst_group = min(valid_means, key=lambda kv: kv[1]) if valid_means else None

    return {
        "slice_columns": list(slice_columns),
        "min_cell_count": min_cell_count,
        "multiplicity_method": multiplicity,
        "overall_mean": overall_mean,
        "n_total_records": len(records),
        "n_missing_slice_metadata": missing_count,
        "n_suppressed_slices": sum(1 for r in results if r.suppressed),
        "worst_group": {"slice_key": worst_group[0], "mean_score": worst_group[1]}
        if worst_group
        else None,
        "slices": [r.to_dict() for r in results],
        "disclaimer": (
            "Descriptive subgroup disparities are statistical summaries of authorized metadata slices "
            "and do NOT constitute automated legal or normative fairness certification."
        ),
    }
