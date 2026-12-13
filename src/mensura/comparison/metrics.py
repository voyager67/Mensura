"""Paired effect-size and win/tie/loss summary metrics (M5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mensura.schema.records import ScoreRecord


@dataclass(frozen=True)
class PairedWinRateSummary:
    """Item-level paired win/tie/loss summary between two systems on shared items."""

    system_a: str
    system_b: str
    n_shared_items: int
    win_rate_a: float
    win_rate_b: float
    tie_rate: float
    mean_item_diff: float
    sd_item_diff: float
    standardized_diff_d: float


def compute_paired_win_rate(
    records: Sequence[ScoreRecord],
    system_a: str,
    system_b: str,
    *,
    tie_tol: float = 1e-9,
) -> PairedWinRateSummary:
    """Compute item-level paired win/tie/loss rates and standardized paired difference."""
    by_item: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        if rec.system_id in (system_a, system_b):
            by_item.setdefault(rec.item_id, {}).setdefault(rec.system_id, []).append(
                float(rec.score)
            )

    diffs: list[float] = []
    for item_map in by_item.values():
        if system_a in item_map and system_b in item_map:
            diffs.append(float(np.mean(item_map[system_a]) - np.mean(item_map[system_b])))

    if not diffs:
        raise ValueError(f"No shared items found between {system_a!r} and {system_b!r}.")

    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    wins_a = int(np.sum(arr > tie_tol))
    wins_b = int(np.sum(arr < -tie_tol))
    ties = n - wins_a - wins_b
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    std_d = (mean_d / sd_d) if sd_d > 1e-12 else 0.0

    return PairedWinRateSummary(
        system_a=system_a,
        system_b=system_b,
        n_shared_items=n,
        win_rate_a=wins_a / float(n),
        win_rate_b=wins_b / float(n),
        tie_rate=ties / float(n),
        mean_item_diff=mean_d,
        sd_item_diff=sd_d,
        standardized_diff_d=float(std_d),
    )
