"""B2 DriftWatch: Longitudinal reliability monitoring with multiplicity control and alert deduplication.

Separates distribution shift detection from performance degradation, enforces minimum sample
thresholds, flags incompatible model/benchmark versions rather than emitting false drift alerts,
and deduplicates repeated identical signals.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from scipy import stats

from mensura.slices.analyzer import benjamini_hochberg


@dataclass(frozen=True)
class MonitoringWindow:
    window_id: str
    start_utc: str
    end_utc: str
    model_version: str
    benchmark_version: str
    metric_name: str
    scores: tuple[float, ...]
    higher_is_better: bool = True


@dataclass
class DriftAlert:
    alert_id: str
    dedup_key: str
    monitor_id: str
    window_id: str
    classification: str  # "degradation" | "benign_shift" | "incompatible_version" | "low_power"
    severity: str  # "info" | "warning" | "critical"
    message: str
    evidence: dict[str, Any]
    acknowledged: bool = False
    incident_note: str | None = None
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "dedup_key": self.dedup_key,
            "monitor_id": self.monitor_id,
            "window_id": self.window_id,
            "classification": self.classification,
            "severity": self.severity,
            "message": self.message,
            "evidence": dict(self.evidence),
            "acknowledged": self.acknowledged,
            "incident_note": self.incident_note,
            "created_utc": self.created_utc,
        }


def compute_psi(baseline: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    if baseline.size == 0 or current.size == 0:
        raise ValueError("baseline and current arrays must be non-empty.")
    """Compute Population Stability Index (PSI) between baseline and current distributions."""
    edges = np.quantile(baseline, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if edges.size < 2:
        return 0.0
    b_hist, _ = np.histogram(baseline, bins=edges)
    c_hist, _ = np.histogram(current, bins=edges)
    b_prop = np.clip(b_hist / float(max(baseline.size, 1)), 1e-6, 1.0)
    c_prop = np.clip(c_hist / float(max(current.size, 1)), 1e-6, 1.0)
    return float(np.sum((c_prop - b_prop) * np.log(c_prop / b_prop)))


class DriftMonitor:
    """Longitudinal DriftWatch monitor with baseline snapshot, detectors, and deduplicated alerts."""

    def __init__(
        self,
        monitor_id: str,
        baseline: MonitoringWindow,
        *,
        min_samples: int = 20,
        alpha: float = 0.05,
        min_effect_size: float = 0.20,
    ) -> None:
        self.monitor_id = monitor_id
        self.baseline = baseline
        self.min_samples = min_samples
        self.alpha = alpha
        self.min_effect_size = min_effect_size
        self.windows: list[MonitoringWindow] = []
        self.alerts: list[DriftAlert] = []
        self._seen_dedup_keys: set[str] = set()

    def ingest_window(self, window: MonitoringWindow) -> None:
        self.windows.append(window)

    def _emit_alert(
        self,
        window_id: str,
        classification: str,
        severity: str,
        message: str,
        evidence: dict[str, Any],
    ) -> DriftAlert | None:
        dedup_raw = f"{self.monitor_id}:{window_id}:{classification}"
        dedup_key = hashlib.sha256(dedup_raw.encode("utf-8")).hexdigest()[:16]
        if dedup_key in self._seen_dedup_keys:
            return None  # Deduplicated!
        self._seen_dedup_keys.add(dedup_key)
        alert = DriftAlert(
            alert_id=f"alt_{uuid.uuid4().hex[:10]}",
            dedup_key=dedup_key,
            monitor_id=self.monitor_id,
            window_id=window_id,
            classification=classification,
            severity=severity,
            message=message,
            evidence=evidence,
        )
        self.alerts.append(alert)
        return alert

    def run_drift_checks(self) -> dict[str, Any]:
        """Run KS, Wasserstein, PSI, and Welch mean-shift checks with BH multiplicity control."""
        base_arr = np.asarray(self.baseline.scores, dtype=np.float64)
        base_mean = float(np.mean(base_arr))
        base_sd = float(np.std(base_arr, ddof=1)) if base_arr.size > 1 else 0.0

        raw_checks: list[dict[str, Any]] = []
        valid_pvals: list[float] = []
        valid_indices: list[int] = []

        for w in self.windows:
            cur_arr = np.asarray(w.scores, dtype=np.float64)
            # 1. Version / metric compatibility check
            if (
                w.metric_name != self.baseline.metric_name
                or w.benchmark_version != self.baseline.benchmark_version
            ):
                self._emit_alert(
                    w.window_id,
                    "incompatible_version",
                    "warning",
                    (
                        f"Incompatible metric/benchmark version ({w.metric_name}@{w.benchmark_version} vs "
                        f"baseline {self.baseline.metric_name}@{self.baseline.benchmark_version}); skipped drift conclusion."
                    ),
                    {
                        "baseline_benchmark": self.baseline.benchmark_version,
                        "window_benchmark": w.benchmark_version,
                    },
                )
                raw_checks.append({"window_id": w.window_id, "status": "incompatible_version"})
                continue

            # 2. Minimum sample gate
            if cur_arr.size < self.min_samples or base_arr.size < self.min_samples:
                self._emit_alert(
                    w.window_id,
                    "low_power",
                    "info",
                    f"Sample size below min_samples ({cur_arr.size} < {self.min_samples}); drift check inconclusive.",
                    {"n_window": int(cur_arr.size), "min_samples": self.min_samples},
                )
                raw_checks.append(
                    {"window_id": w.window_id, "status": "low_power", "n": int(cur_arr.size)}
                )
                continue

            ks_res = stats.ks_2samp(base_arr, cur_arr)
            w_dist = float(stats.wasserstein_distance(base_arr, cur_arr))
            psi = compute_psi(base_arr, cur_arr)
            cur_mean = float(np.mean(cur_arr))
            cur_sd = float(np.std(cur_arr, ddof=1)) if cur_arr.size > 1 else 0.0
            pooled_sd = float(np.sqrt(0.5 * (base_sd**2 + cur_sd**2)))
            mean_diff = cur_mean - base_mean
            cohen_d = (mean_diff / pooled_sd) if pooled_sd > 1e-12 else 0.0
            t_res = stats.ttest_ind(cur_arr, base_arr, equal_var=False)
            p_ks = float(ks_res.pvalue)
            p_mean = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
            p_combined = min(p_ks, p_mean)

            valid_indices.append(len(raw_checks))
            valid_pvals.append(p_combined)
            raw_checks.append(
                {
                    "window_id": w.window_id,
                    "status": "checked",
                    "n": int(cur_arr.size),
                    "baseline_mean": base_mean,
                    "window_mean": cur_mean,
                    "mean_diff": mean_diff,
                    "cohen_d": cohen_d,
                    "ks_stat": float(ks_res.statistic),
                    "ks_pvalue": p_ks,
                    "welch_pvalue": p_mean,
                    "wasserstein_distance": w_dist,
                    "psi": psi,
                    "higher_is_better": w.higher_is_better,
                }
            )

        # BH multiplicity adjustment across all checked windows
        adj_pvals = benjamini_hochberg(valid_pvals)
        for idx, q_val in zip(valid_indices, adj_pvals, strict=True):
            chk = raw_checks[idx]
            chk["bh_adjusted_pvalue"] = q_val
            sig_shift = q_val < self.alpha and abs(chk["cohen_d"]) >= self.min_effect_size
            if sig_shift:
                degraded = (
                    (chk["mean_diff"] < 0.0)
                    if chk["higher_is_better"]
                    else (chk["mean_diff"] > 0.0)
                )
                classification = "degradation" if degraded else "benign_shift"
                severity = "critical" if degraded else "info"
                self._emit_alert(
                    chk["window_id"],
                    classification,
                    severity,
                    f"Detected {classification} on window {chk['window_id']} (mean_diff={chk['mean_diff']:+.4f}, q={q_val:.4g}).",
                    chk,
                )

        return {
            "monitor_id": self.monitor_id,
            "n_windows": len(self.windows),
            "checks": raw_checks,
            "alerts": [a.to_dict() for a in self.alerts],
            "caveat": "Observational drift associations do not establish causal root cause without controlled experiments.",
        }

    def ack_alert(self, alert_id: str, note: str = "") -> DriftAlert:
        for a in self.alerts:
            if a.alert_id == alert_id:
                a.acknowledged = True
                a.incident_note = note or a.incident_note
                return a
        raise KeyError(f"Unknown alert_id: {alert_id}")


def create_monitor(
    monitor_id: str,
    baseline: MonitoringWindow,
    *,
    min_samples: int = 20,
    alpha: float = 0.05,
    min_effect_size: float = 0.20,
) -> DriftMonitor:
    return DriftMonitor(
        monitor_id,
        baseline,
        min_samples=min_samples,
        alpha=alpha,
        min_effect_size=min_effect_size,
    )
