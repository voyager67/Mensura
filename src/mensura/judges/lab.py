"""B4 JudgeLab: Judge profiles, randomized pairwise blinding, agreement, position bias, and held-out calibration.

Explicitly distinguishes agreement, repeatability, bias, and held-out calibration against gold labels.
Never equates high inter-judge agreement with ground-truth correctness.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from mensura.core.config import make_rng


@dataclass(frozen=True)
class JudgeProfile:
    judge_id: str
    provider: str
    model: str
    model_version: str
    rubric_version: str
    decoding_settings: dict[str, Any]
    cost_per_call_usd: float = 0.0
    known_limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class PairwiseJudgment:
    item_id: str
    judge_id: str
    system_a: str
    system_b: str
    presented_first: str  # system_a or system_b
    winner: str  # system_a | system_b | tie
    rubric_version: str
    randomization_seed: int


def randomize_pairwise_assignments(
    item_ids: Sequence[str],
    system_a: str,
    system_b: str,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Randomize blind presentation order (A-first vs B-first) with recorded seed."""
    rng = make_rng(seed)
    assignments: list[dict[str, Any]] = []
    for iid in item_ids:
        a_first = bool(rng.integers(0, 2) == 0)
        assignments.append(
            {
                "item_id": iid,
                "position_1": system_a if a_first else system_b,
                "position_2": system_b if a_first else system_a,
                "presented_first": system_a if a_first else system_b,
                "randomization_seed": seed,
            }
        )
    return assignments


def compute_cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Compute exact Cohen's kappa for two raters on nominal categories."""
    if len(rater_a) != len(rater_b) or len(rater_a) == 0:
        raise ValueError("Rater sequences must have equal non-zero length.")
    n = len(rater_a)
    p_o = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / float(n)
    cats = sorted(set(rater_a) | set(rater_b))
    p_e = sum(
        (sum(1 for a in rater_a if a == c) / float(n))
        * (sum(1 for b in rater_b if b == c) / float(n))
        for c in cats
    )
    if abs(1.0 - p_e) <= 1e-12:
        return 1.0 if abs(1.0 - p_o) <= 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def compute_krippendorff_alpha_nominal(ratings: Sequence[Sequence[Any | None]]) -> float:
    """Compute exact Krippendorff's alpha (nominal) for m raters x n items (None = missing)."""
    n_items = len(ratings[0]) if ratings else 0
    if n_items == 0:
        raise ValueError("Empty ratings matrix.")
    all_vals: list[Any] = []
    unit_vals: list[list[Any]] = []
    for j in range(n_items):
        vals = [r[j] for r in ratings if r[j] is not None]
        if len(vals) >= 2:
            unit_vals.append(vals)
            all_vals.extend(vals)
    if not unit_vals:
        return 0.0

    n_total = len(all_vals)
    # Observed disagreement D_o
    d_o_num = 0.0
    for vals in unit_vals:
        m_u = len(vals)
        disagreements = sum(
            1
            for a_idx in range(m_u)
            for b_idx in range(m_u)
            if a_idx != b_idx and vals[a_idx] != vals[b_idx]
        )
        d_o_num += disagreements / float(m_u - 1)
    d_o = d_o_num / float(n_total)

    # Expected disagreement D_e
    counts: dict[Any, int] = {}
    for v in all_vals:
        counts[v] = counts.get(v, 0) + 1
    d_e = 1.0 - sum(c * (c - 1) for c in counts.values()) / float(n_total * (n_total - 1))
    if d_e <= 1e-12:
        return 1.0 if d_o <= 1e-12 else 0.0
    return float(1.0 - d_o / d_e)


def estimate_position_bias(judgments: Sequence[PairwiseJudgment]) -> dict[str, Any]:
    """Estimate position-1 preference bias from randomized or swapped pairwise judgments."""
    if not judgments:
        raise ValueError("No pairwise judgments provided.")
    n = len(judgments)
    pos1_wins = sum(1 for j in judgments if j.winner == j.presented_first)
    pos2_wins = sum(1 for j in judgments if j.winner not in (j.presented_first, "tie"))
    decisive = pos1_wins + pos2_wins
    if decisive == 0:
        return {
            "n_judgments": n,
            "decisive": 0,
            "position_1_win_rate": 0.5,
            "bias_estimate": 0.0,
            "p_value": 1.0,
        }

    p_hat = pos1_wins / float(decisive)
    bias = p_hat - 0.5
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / float(decisive)))
    z = (pos1_wins - 0.5 * decisive) / float(np.sqrt(0.25 * decisive))
    p_val = float(2.0 * stats.norm.sf(abs(z)))

    warnings: list[str] = []
    if decisive < 20:
        warnings.append(
            f"Low decisive sample size (n={decisive} < 20); position-bias test is underpowered."
        )

    return {
        "estimand": "P(judge picks position_1 | decisive) - 0.5",
        "n_judgments": n,
        "decisive": decisive,
        "position_1_win_rate": float(p_hat),
        "bias_estimate": float(bias),
        "se": se,
        "ci_95": [float(bias - 1.96 * se), float(bias + 1.96 * se)],
        "p_value_two_sided": p_val,
        "warnings": warnings,
    }


def calibrate_judge_against_gold(
    judge_probs: Sequence[float],
    gold_labels: Sequence[int],
    *,
    train_fraction: float = 0.5,
    seed: int = 42,
    n_bins: int = 5,
) -> dict[str, Any]:
    """Evaluate judge calibration on strictly held-out gold items (zero train/test leakage)."""
    p_arr = np.asarray(judge_probs, dtype=np.float64)
    y_arr = np.asarray(gold_labels, dtype=np.int64)
    n = p_arr.size
    if n != y_arr.size or n < 6:
        raise ValueError("Require equal-length judge_probs and gold_labels with n >= 6.")

    rng = make_rng(seed)
    idx = rng.permutation(n)
    n_train = max(2, int(round(n * train_fraction)))
    train_idx, test_idx = idx[:n_train], idx[n_train:]

    # Fit simple Platt temperature/intercept calibration on train split only (closed-form logit shift)
    eps = 1e-6
    p_tr = np.clip(p_arr[train_idx], eps, 1.0 - eps)
    p_te = np.clip(p_arr[test_idx], eps, 1.0 - eps)
    y_te = y_arr[test_idx]

    # Raw & mean-shifted held-out metrics
    shift = float(np.mean(y_arr[train_idx]) - np.mean(p_tr))
    p_te_cal = np.clip(p_te + shift, 0.0, 1.0)

    def _ece(probs: np.ndarray, labels: np.ndarray) -> float:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for b in range(n_bins):
            mask = (probs >= edges[b]) & (
                probs <= edges[b + 1] if b == n_bins - 1 else probs < edges[b + 1]
            )
            if np.any(mask):
                ece += (float(np.sum(mask)) / float(probs.size)) * abs(
                    float(np.mean(probs[mask])) - float(np.mean(labels[mask]))
                )
        return float(ece)

    raw_brier = float(np.mean((p_te - y_te) ** 2))
    cal_brier = float(np.mean((p_te_cal - y_te) ** 2))
    raw_acc = float(np.mean((p_te >= 0.5) == y_te))

    warnings: list[str] = []
    if test_idx.size < 20:
        warnings.append(
            f"Small held-out gold set (n_test={test_idx.size} < 20); calibration uncertainty is wide."
        )

    return {
        "n_total": int(n),
        "n_train": int(train_idx.size),
        "n_held_out": int(test_idx.size),
        "held_out_accuracy": raw_acc,
        "held_out_raw_brier": raw_brier,
        "held_out_calibrated_brier": cal_brier,
        "held_out_raw_ece": _ece(p_te, y_te),
        "held_out_calibrated_ece": _ece(p_te_cal, y_te),
        "caveat": "Agreement or calibration on a gold subset depends on annotator protocol and does not certify universal validity.",
        "warnings": warnings,
    }
