"""Cross-system covariance and sensitivity analysis (M0 general component form)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mensura.schema.records import ScoreRecord


def general_component_paired_variance(
    *,
    sigma2_s: float,
    sigma2_s_prime: float,
    rho: float,
    divisor_q: float,
) -> float:
    """M0 general cross-system paired variance contribution for a single facet f:

    V_f = [sigma2_(f,s) + sigma2_(f,s') - 2 * rho * sigma_(f,s) * sigma_(f,s')] / q_f
    """
    if divisor_q <= 0.0:
        raise ValueError(f"divisor_q must be > 0, got {divisor_q}")
    if not (-1.0 <= rho <= 1.0):
        raise ValueError(f"Correlation rho must be in [-1, 1], got {rho}")
    if sigma2_s < 0.0 or sigma2_s_prime < 0.0:
        raise ValueError("Variance components must be non-negative.")
    num = sigma2_s + sigma2_s_prime - 2.0 * rho * np.sqrt(sigma2_s * sigma2_s_prime)
    return float(max(0.0, num) / divisor_q)


def estimate_empirical_item_correlation(
    records: Sequence[ScoreRecord],
    system_a: str,
    system_b: str,
) -> float | None:
    """Estimate empirical cross-system correlation across shared items from cell means."""
    by_item: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        if rec.system_id in (system_a, system_b):
            by_item.setdefault(rec.item_id, {}).setdefault(rec.system_id, []).append(
                float(rec.score)
            )

    xs: list[float] = []
    ys: list[float] = []
    for item_map in by_item.values():
        if system_a in item_map and system_b in item_map:
            xs.append(float(np.mean(item_map[system_a])))
            ys.append(float(np.mean(item_map[system_b])))

    if len(xs) < 3:
        return None
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if np.std(x_arr) <= 1e-12 or np.std(y_arr) <= 1e-12:
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])
