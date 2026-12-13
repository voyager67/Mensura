"""Exact two-sided Power, Approximate/Exact MDE, and Probability of Correct Sign (M5).

Implements exact M0/M0c definitions (retiring the mislabelled 'decision reliability' name):
- Power(Delta) = Phi(-z_(1-alpha/2) - Delta/SE) + 1 - Phi(z_(1-alpha/2) - Delta/SE)
- MDE_approx = (z_(1-alpha/2) + z_(1-beta)) * SE
- MDE_exact = positive root of Power(MDE) = 1 - beta
- P_correct_sign = Phi(|Delta| / SE)
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy import optimize, stats


def two_sided_power(delta: float, se: float, *, alpha: float = 0.05) -> float:
    """Exact two-sided normal power Power(Delta) at significance level alpha."""
    if se <= 0.0:
        raise ValueError(f"SE must be > 0, got {se}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ratio = float(delta) / float(se)
    return float(stats.norm.cdf(-z_crit - ratio) + 1.0 - stats.norm.cdf(z_crit - ratio))


def mde_approx(se: float, *, alpha: float = 0.05, power_target: float = 0.80) -> float:
    """Standard normal-approximation Minimum Detectable Effect."""
    if se <= 0.0:
        raise ValueError(f"SE must be > 0, got {se}")
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power_target))
    return float((z_alpha + z_beta) * se)


def mde_exact(se: float, *, alpha: float = 0.05, power_target: float = 0.80) -> float:
    """Exact positive root of two_sided_power(MDE, se, alpha=alpha) == power_target."""
    if se <= 0.0:
        raise ValueError(f"SE must be > 0, got {se}")
    if not (alpha < power_target < 1.0):
        raise ValueError(f"power_target must satisfy alpha < power_target < 1, got {power_target}")

    def _f(d: float) -> float:
        return two_sided_power(d, se, alpha=alpha) - power_target

    hi = max(mde_approx(se, alpha=alpha, power_target=power_target) * 1.5, se * 2.0)
    while _f(hi) < 0.0:
        hi *= 2.0
    return float(optimize.brentq(_f, 0.0, hi, xtol=1e-12, rtol=1e-12))


def probability_of_correct_sign(delta: float, se: float) -> float:
    """Probability that the sample contrast has the same sign as the true contrast: Phi(|Delta|/SE)."""
    if se <= 0.0:
        raise ValueError(f"SE must be > 0, got {se}")
    return float(stats.norm.cdf(abs(float(delta)) / float(se)))


@dataclass(frozen=True)
class PowerSummary:
    """Structured M5 power, MDE, and P_correct_sign report."""

    se: float
    alpha: float
    power_target: float
    mde_approx: float
    mde_exact: float
    evaluated_delta: float | None = None
    power_at_delta: float | None = None
    p_correct_sign_at_delta: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "se": self.se,
            "alpha": self.alpha,
            "power_target": self.power_target,
            "mde_approx": self.mde_approx,
            "mde_exact": self.mde_exact,
            "evaluated_delta": self.evaluated_delta,
            "power_at_delta": self.power_at_delta,
            "p_correct_sign_at_delta": self.p_correct_sign_at_delta,
        }


def summarize_power(
    se: float,
    *,
    alpha: float = 0.05,
    power_target: float = 0.80,
    delta: float | None = None,
) -> PowerSummary:
    """Compute exact/approximate MDE and optionally power & P_correct_sign at a target delta."""
    return PowerSummary(
        se=float(se),
        alpha=alpha,
        power_target=power_target,
        mde_approx=mde_approx(se, alpha=alpha, power_target=power_target),
        mde_exact=mde_exact(se, alpha=alpha, power_target=power_target),
        evaluated_delta=delta,
        power_at_delta=two_sided_power(delta, se, alpha=alpha) if delta is not None else None,
        p_correct_sign_at_delta=probability_of_correct_sign(delta, se)
        if delta is not None
        else None,
    )
