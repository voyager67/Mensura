"""B3 EvalCI: Statistical regression gating for CI/CD pipelines.

Machine-readable exit codes:
- 0: PASS (non-inferiority or statistically supported improvement)
- 10: FAIL_REGRESSION (statistically & practically supported regression beyond non-inferiority margin)
- 11: INCONCLUSIVE (underpowered / MDE exceeds practical margin / insufficient paired items)
- 12: INVALID_CONFIG (malformed config or missing required pairing)
- 13: INFRA_ERROR (unexpected runtime error)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from mensura.power import mde_exact, summarize_power
from mensura.schema.records import ScoreRecord

EXIT_PASS = 0
EXIT_FAIL_REGRESSION = 10
EXIT_INCONCLUSIVE = 11
EXIT_INVALID_CONFIG = 12
EXIT_INFRA_ERROR = 13


@dataclass(frozen=True)
class EvalCIConfig:
    primary_metric: str
    non_inferiority_margin: float = 0.05  # Candidate may be at most this much below baseline
    alpha: float = 0.05
    power_target: float = 0.80
    min_paired_items: int = 15
    require_paired_items: bool = True
    higher_is_better: bool = True


@dataclass(frozen=True)
class EvalCIGateResult:
    decision: str  # PASS | FAIL_REGRESSION | INCONCLUSIVE | INVALID_CONFIG
    exit_code: int
    reason: str
    n_paired_items: int
    delta_hat: float | None
    se: float | None
    ci_95: tuple[float, float] | None
    mde_exact: float | None
    p_value_two_sided: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "exit_code": self.exit_code,
            "reason": self.reason,
            "n_paired_items": self.n_paired_items,
            "delta_hat": self.delta_hat,
            "se": self.se,
            "ci_95": list(self.ci_95) if self.ci_95 else None,
            "mde_exact": self.mde_exact,
            "p_value_two_sided": self.p_value_two_sided,
        }


def evaluate_ci_gate(
    baseline_records: Sequence[ScoreRecord],
    candidate_records: Sequence[ScoreRecord],
    config: EvalCIConfig,
    *,
    output_dir: str | Path | None = None,
) -> EvalCIGateResult:
    """Evaluate paired baseline vs. candidate records against predeclared CI statistical gate."""
    if (
        config.non_inferiority_margin < 0
        or not (0.0 < config.alpha < 1.0)
        or config.min_paired_items < 2
    ):
        return EvalCIGateResult(
            decision="INVALID_CONFIG",
            exit_code=EXIT_INVALID_CONFIG,
            reason="Invalid EvalCIConfig: non_inferiority_margin must be >= 0, 0 < alpha < 1, min_paired_items >= 2.",
            n_paired_items=0,
            delta_hat=None,
            se=None,
            ci_95=None,
            mde_exact=None,
            p_value_two_sided=None,
        )
    base_by_item: dict[str, list[float]] = {}
    cand_by_item: dict[str, list[float]] = {}
    for r in baseline_records:
        if r.metric_name == config.primary_metric:
            base_by_item.setdefault(r.item_id, []).append(float(r.score))
    for r in candidate_records:
        if r.metric_name == config.primary_metric:
            cand_by_item.setdefault(r.item_id, []).append(float(r.score))

    shared_items = sorted(set(base_by_item.keys()) & set(cand_by_item.keys()))
    if config.require_paired_items and len(shared_items) < config.min_paired_items:
        res = EvalCIGateResult(
            decision="INCONCLUSIVE" if len(shared_items) > 0 else "INVALID_CONFIG",
            exit_code=EXIT_INCONCLUSIVE if len(shared_items) > 0 else EXIT_INVALID_CONFIG,
            reason=(
                f"Insufficient paired items ({len(shared_items)} < {config.min_paired_items}) "
                f"for primary metric {config.primary_metric!r}."
            ),
            n_paired_items=len(shared_items),
            delta_hat=None,
            se=None,
            ci_95=None,
            mde_exact=None,
            p_value_two_sided=None,
        )
    else:
        diffs = np.array(
            [
                float(np.mean(cand_by_item[iid]) - np.mean(base_by_item[iid]))
                for iid in shared_items
            ],
            dtype=np.float64,
        )
        if not config.higher_is_better:
            diffs = -diffs
        n = diffs.size
        delta_hat = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        se_safe = max(se, 1e-12)
        z_crit = float(stats.norm.ppf(1.0 - config.alpha / 2.0))
        ci_lo, ci_hi = delta_hat - z_crit * se_safe, delta_hat + z_crit * se_safe
        mde = mde_exact(se_safe, alpha=config.alpha, power_target=config.power_target)
        p_val = float(2.0 * stats.norm.sf(abs(delta_hat) / se_safe))

        # Gate logic:
        # 1. Fail if upper CI bound is strictly below -margin OR statistically significant regression > margin
        if ci_hi < -config.non_inferiority_margin or (
            delta_hat < -config.non_inferiority_margin and p_val < config.alpha
        ):
            res = EvalCIGateResult(
                decision="FAIL_REGRESSION",
                exit_code=EXIT_FAIL_REGRESSION,
                reason=f"Statistically supported material regression: delta={delta_hat:+.4f}, 95% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}], margin=-{config.non_inferiority_margin:.4f}.",
                n_paired_items=int(n),
                delta_hat=delta_hat,
                se=se,
                ci_95=(ci_lo, ci_hi),
                mde_exact=mde,
                p_value_two_sided=p_val,
            )
        # 2. Pass if lower CI bound >= -margin (non-inferiority or improvement proven)
        elif ci_lo >= -config.non_inferiority_margin:
            res = EvalCIGateResult(
                decision="PASS",
                exit_code=EXIT_PASS,
                reason=f"Non-inferiority/improvement supported: delta={delta_hat:+.4f}, 95% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}] >= -{config.non_inferiority_margin:.4f}.",
                n_paired_items=int(n),
                delta_hat=delta_hat,
                se=se,
                ci_95=(ci_lo, ci_hi),
                mde_exact=mde,
                p_value_two_sided=p_val,
            )
        # 3. Otherwise underpowered / inconclusive
        else:
            pw = summarize_power(
                se_safe,
                alpha=config.alpha,
                power_target=config.power_target,
                delta=config.non_inferiority_margin,
            )
            res = EvalCIGateResult(
                decision="INCONCLUSIVE",
                exit_code=EXIT_INCONCLUSIVE,
                reason=(
                    f"Underpowered to establish non-inferiority: 95% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}] straddles "
                    f"-margin (-{config.non_inferiority_margin:.4f}); exact MDE={pw.mde_exact:.4f}."
                ),
                n_paired_items=int(n),
                delta_hat=delta_hat,
                se=se,
                ci_95=(ci_lo, ci_hi),
                mde_exact=mde,
                p_value_two_sided=p_val,
            )

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evalci_gate.json").write_text(
            json.dumps(res.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        pr_md = (
            f"### MENSURA EvalCI Gate: `{res.decision}` (exit `{res.exit_code}`)\n\n"
            f"- **Primary Metric:** `{config.primary_metric}` (paired items: `{res.n_paired_items}`)\n"
            f"- **Reason:** {res.reason}\n"
        )
        (out / "pr_comment.md").write_text(pr_md, encoding="utf-8")

    return res
