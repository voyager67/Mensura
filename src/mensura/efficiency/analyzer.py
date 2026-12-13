"""B9 Efficiency Intelligence: Latency percentiles, versioned price sheets, Pareto frontier & energy gates.

Strictly separates `measured` vs `estimated` costs and reports energy as `UNAVAILABLE` whenever
no valid hardware energy counter is supplied (never fabricates GPU energy from TDP/utilization).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mensura.core.registry import EvidenceStatus


@dataclass(frozen=True)
class PriceSheet:
    provider: str
    model: str
    effective_date: str
    currency: str
    usd_per_1k_input_tokens: float
    usd_per_1k_output_tokens: float
    source_provenance: str


@dataclass(frozen=True)
class ResourceObservation:
    system_id: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    succeeded: bool
    quality_score: float
    ttft_ms: float | None = None
    measured_cost_usd: float | None = None
    measured_energy_joules: float | None = None


def summarize_efficiency(
    observations: Sequence[ResourceObservation],
    *,
    price_sheet: PriceSheet | None = None,
) -> dict[str, Any]:
    """Compute latency percentiles, throughput, estimated vs measured cost, and energy availability."""
    if not observations:
        raise ValueError("observations must be non-empty.")

    lats = np.array([o.latency_ms for o in observations], dtype=np.float64)
    in_toks = sum(o.input_tokens for o in observations)
    out_toks = sum(o.output_tokens for o in observations)
    n_total = len(observations)
    n_success = sum(1 for o in observations if o.succeeded)
    mean_quality = float(np.mean([o.quality_score for o in observations]))
    total_lat_s = float(np.sum(lats) / 1000.0)
    toks_per_sec = (out_toks / total_lat_s) if total_lat_s > 1e-9 else 0.0

    # Strict separation of measured vs estimated cost
    measured_costs = [o.measured_cost_usd for o in observations if o.measured_cost_usd is not None]
    if len(measured_costs) == n_total:
        total_cost = float(sum(measured_costs))
        cost_basis = "measured"
    elif price_sheet is not None:
        total_cost = float(
            (in_toks / 1000.0) * price_sheet.usd_per_1k_input_tokens
            + (out_toks / 1000.0) * price_sheet.usd_per_1k_output_tokens
        )
        cost_basis = "estimated"
    else:
        total_cost = 0.0
        cost_basis = "unavailable"

    energy_vals = [
        o.measured_energy_joules for o in observations if o.measured_energy_joules is not None
    ]
    energy_status = (
        EvidenceStatus.STABLE.value
        if len(energy_vals) == n_total
        else EvidenceStatus.UNAVAILABLE.value
    )

    return {
        "system_id": observations[0].system_id,
        "n_requests": n_total,
        "n_succeeded": n_success,
        "error_rate": 1.0 - (n_success / float(n_total)),
        "mean_quality_score": mean_quality,
        "latency_ms_p50": float(np.percentile(lats, 50)),
        "latency_ms_p90": float(np.percentile(lats, 90)),
        "latency_ms_p95": float(np.percentile(lats, 95)),
        "latency_ms_p99": float(np.percentile(lats, 99)),
        "output_tokens_per_sec": float(toks_per_sec),
        "total_input_tokens": in_toks,
        "total_output_tokens": out_toks,
        "cost_basis": cost_basis,
        "currency": price_sheet.currency if price_sheet else "USD",
        "total_cost_usd": total_cost,
        "cost_per_request_usd": total_cost / float(n_total),
        "cost_per_successful_task_usd": (total_cost / float(n_success)) if n_success > 0 else None,
        "energy_status": energy_status,
        "total_energy_joules": float(sum(energy_vals)) if energy_vals else None,
    }


def compute_pareto_frontier(points: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return exact nondominated points maximizing `mean_quality_score` while minimizing `cost_per_request_usd` and `latency_ms_p95`."""
    frontier: list[dict[str, Any]] = []
    for idx, p in enumerate(points):
        dominated = False
        for jdx, q in enumerate(points):
            if idx == jdx:
                continue
            better_or_eq = (
                q["mean_quality_score"] >= p["mean_quality_score"]
                and q["cost_per_request_usd"] <= p["cost_per_request_usd"]
                and q["latency_ms_p95"] <= p["latency_ms_p95"]
            )
            strictly_better = (
                q["mean_quality_score"] > p["mean_quality_score"]
                or q["cost_per_request_usd"] < p["cost_per_request_usd"]
                or q["latency_ms_p95"] < p["latency_ms_p95"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(dict(p))
    return sorted(frontier, key=lambda x: x["cost_per_request_usd"])
