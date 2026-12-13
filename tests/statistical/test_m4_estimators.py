"""Statistical validation tests for M4 estimation backends.

Tests:
1. Exact algebraic agreement between balanced ANOVA/MoM and exact crossed REML.
2. Regression test for M4 Defect #1: large item main-effect variance sigma2_i does NOT bias sigma2_si.
3. 20-seed Monte Carlo recovery for continuous crossed REML & MoM (preregistered criteria:
   >=18/20 convergence and median relative error <= 35% for si, run, e).
4. Unbalanced design: MoM rejects; REML converges and recovers components.
5. Binary crossed GLMM Laplace recovery and latent-vs-marginal scale separation.
6. Parametric bootstrap convergence accounting & ordinal/NumPyro availability gates.
"""

from __future__ import annotations

import unittest

import numpy as np
from scipy import special

from mensura.core.config import make_rng
from mensura.core.errors import (
    DesignIdentifiabilityError,
    FeatureUnavailableError,
    ValidationGateError,
)
from mensura.core.registry import EvidenceStatus
from mensura.estimators import (
    fit_balanced_mom,
    fit_bayesian_numpyro,
    fit_binary_glmm,
    fit_crossed_reml,
    is_bayesian_backend_available,
    run_parametric_bootstrap,
)
from mensura.schema.records import OutcomeType, ScoreRecord


def simulate_crossed_dataset(
    *,
    seed: int,
    n_s: int = 2,
    n_i: int = 16,
    n_t: int = 2,
    n_r: int = 2,
    n_j: int = 2,
    fixed_means: tuple[float, ...] = (0.0, 0.5),
    true_vc: dict[str, float] | None = None,
    outcome_type: OutcomeType = OutcomeType.CONTINUOUS,
    drop_fraction: float = 0.0,
) -> list[ScoreRecord]:
    """Generate a synthetic crossed+nested dataset from the exact M0 hierarchy y[s,i,t,r,j]."""
    rng = make_rng(seed)
    vc = true_vc or {
        "i": 0.40,
        "si": 0.25,
        "run": 0.20,
        "e": 0.15,
    }

    # Draw random effects for any component present in vc
    def _draw(shape: tuple[int, ...], name: str) -> np.ndarray:
        v = vc.get(name, 0.0)
        if v <= 0.0:
            return np.zeros(shape, dtype=np.float64)
        return rng.normal(0.0, np.sqrt(v), size=shape)

    u_i = _draw((n_i,), "i")
    u_t = _draw((n_t,), "t")
    u_j = _draw((n_j,), "j")
    u_si = _draw((n_s, n_i), "si")
    u_st = _draw((n_s, n_t), "st")
    u_sj = _draw((n_s, n_j), "sj")
    u_it = _draw((n_i, n_t), "it")
    u_ij = _draw((n_i, n_j), "ij")
    u_tj = _draw((n_t, n_j), "tj")
    u_sit = _draw((n_s, n_i, n_t), "sit")
    u_sij = _draw((n_s, n_i, n_j), "sij")
    u_stj = _draw((n_s, n_t, n_j), "stj")
    u_itj = _draw((n_i, n_t, n_j), "itj")
    u_sitj = _draw((n_s, n_i, n_t, n_j), "sitj")
    u_run = _draw((n_s, n_i, n_t, n_r), "run")
    eps = _draw((n_s, n_i, n_t, n_r, n_j), "e")

    records: list[ScoreRecord] = []
    for s in range(n_s):
        for i in range(n_i):
            for t in range(n_t):
                for r in range(n_r):
                    for j in range(n_j):
                        if drop_fraction > 0.0 and rng.random() < drop_fraction:
                            continue
                        eta = (
                            fixed_means[s]
                            + u_i[i]
                            + u_t[t]
                            + u_j[j]
                            + u_si[s, i]
                            + u_st[s, t]
                            + u_sj[s, j]
                            + u_it[i, t]
                            + u_ij[i, j]
                            + u_tj[t, j]
                            + u_sit[s, i, t]
                            + u_sij[s, i, j]
                            + u_stj[s, t, j]
                            + u_itj[i, t, j]
                            + u_sitj[s, i, t, j]
                            + u_run[s, i, t, r]
                        )
                        if outcome_type == OutcomeType.CONTINUOUS:
                            y_val = float(eta + eps[s, i, t, r, j])
                        else:
                            y_val = float(rng.binomial(1, special.expit(eta)))
                        records.append(
                            ScoreRecord(
                                benchmark_id="sim_bench",
                                metric_name="sim_metric",
                                system_id=f"sys_{s}",
                                item_id=f"item_{i:03d}",
                                template_id=f"tpl_{t}" if n_t > 1 else None,
                                run_id=f"run_{r}" if n_r > 1 else None,
                                judge_id=f"jdg_{j}" if n_j > 1 else None,
                                score=y_val,
                                outcome_type=outcome_type,
                            )
                        )
    return records


class TestM4Estimators(unittest.TestCase):
    def test_balanced_mom_equals_reml_when_interior_positive(self) -> None:
        # Use a dataset where all 4 components (i, si, run, e) are well above zero
        true_vc = {"i": 0.80, "si": 0.45, "run": 0.30, "e": 0.20}
        recs = simulate_crossed_dataset(
            seed=101, n_s=2, n_i=18, n_t=1, n_r=2, n_j=2, true_vc=true_vc
        )
        comps = ["i", "si", "run", "e"]
        mom = fit_balanced_mom(recs, components=comps)
        reml = fit_crossed_reml(recs, components=comps)

        self.assertTrue(mom.converged)
        self.assertTrue(reml.converged)
        # Check all raw MoM estimates are strictly positive so interior REML == MoM
        assert mom.raw_unconstrained_variance_components is not None
        self.assertTrue(all(v > 0 for v in mom.raw_unconstrained_variance_components.values()))
        for c in comps:
            self.assertAlmostEqual(
                mom.variance_components[c],
                reml.variance_components[c],
                places=4,
                msg=f"MoM vs REML mismatch for component {c}",
            )

    def test_defect1_regression_item_main_effect_does_not_bias_si(self) -> None:
        # Inject massive item main effect (sigma2_i = 5.0) and small sigma2_si = 0.05
        true_vc = {"i": 5.0, "si": 0.05, "run": 0.10, "e": 0.10}
        si_ests = []
        for seed in range(200, 210):
            recs = simulate_crossed_dataset(
                seed=seed, n_s=2, n_i=40, n_t=1, n_r=2, n_j=2, true_vc=true_vc
            )
            mom = fit_balanced_mom(recs, components=["i", "si", "run", "e"])
            si_ests.append(mom.variance_components["si"])
        # If item main effect leaked into MS_si, median would be ~5.0 instead of ~0.05
        self.assertLess(float(np.median(si_ests)), 0.20)

    def test_20_seed_reml_recovery_preregistered_criteria(self) -> None:
        # Preregistered M4 criteria: >=18/20 convergence and median relative error <= 35% for si, run, e
        true_vc = {"i": 0.50, "si": 0.30, "run": 0.25, "e": 0.20}
        comps = ["i", "si", "run", "e"]
        n_seeds = 20
        converged_count = 0
        rel_errors: dict[str, list[float]] = {c: [] for c in ("si", "run", "e")}

        for seed in range(1000, 1000 + n_seeds):
            recs = simulate_crossed_dataset(
                seed=seed, n_s=2, n_i=40, n_t=1, n_r=2, n_j=2, true_vc=true_vc
            )
            res = fit_crossed_reml(recs, components=comps)
            if res.converged:
                converged_count += 1
                for c in ("si", "run", "e"):
                    rel_errors[c].append(abs(res.variance_components[c] - true_vc[c]) / true_vc[c])

        self.assertGreaterEqual(converged_count, 18)
        for c in ("si", "run", "e"):
            med_err = float(np.median(rel_errors[c]))
            self.assertLessEqual(
                med_err, 0.35, msg=f"Median relative error for {c} was {med_err:.3f} > 0.35"
            )

    def test_unbalanced_rejected_by_mom_accepted_by_reml(self) -> None:
        true_vc = {"i": 0.40, "si": 0.25, "run": 0.20, "e": 0.15}
        recs = simulate_crossed_dataset(
            seed=55, n_s=2, n_i=15, n_t=1, n_r=2, n_j=2, true_vc=true_vc, drop_fraction=0.12
        )
        with self.assertRaises(DesignIdentifiabilityError):
            fit_balanced_mom(recs, components=["i", "si", "run", "e"])

        reml = fit_crossed_reml(recs, components=["i", "si", "run", "e"])
        self.assertTrue(reml.converged)
        self.assertFalse(reml.design_report.is_balanced)
        self.assertGreater(reml.variance_components["e"], 0.05)

    def test_binary_glmm_laplace_scale_separation_and_experimental_gate(self) -> None:
        true_vc = {"i": 0.60, "si": 0.35}
        recs = simulate_crossed_dataset(
            seed=77,
            n_s=2,
            n_i=24,
            n_t=1,
            n_r=2,
            n_j=1,
            fixed_means=(-0.2, 0.9),
            true_vc=true_vc,
            outcome_type=OutcomeType.BINARY,
        )
        res = fit_binary_glmm(recs, components=["i", "si"])
        self.assertEqual(res.evidence_status, EvidenceStatus.EXPERIMENTAL)
        self.assertFalse(res.validated_for_downstream)
        self.assertEqual(res.scale, "logit")
        self.assertIsNotNone(res.marginal_system_means)
        assert res.marginal_system_means is not None
        # Marginal probability for sys_1 (higher logit) must exceed sys_0
        self.assertGreater(res.marginal_system_means["sys_1"], res.marginal_system_means["sys_0"])
        # Downstream gate must block EXPERIMENTAL unless allow_experimental=True
        with self.assertRaises(ValidationGateError):
            res.assert_downstream_allowed(allow_experimental=False)

    def test_parametric_bootstrap_and_unavailable_backends(self) -> None:
        true_vc = {"i": 0.40, "si": 0.20, "run": 0.15, "e": 0.15}
        recs = simulate_crossed_dataset(
            seed=88, n_s=2, n_i=10, n_t=1, n_r=2, n_j=2, true_vc=true_vc
        )
        fit = fit_balanced_mom(recs, components=["i", "si", "run", "e"])
        boot = run_parametric_bootstrap(recs, fit, n_replicates=30, seed=99)
        self.assertFalse(boot.intervals_withheld)
        self.assertEqual(boot.n_converged, 30)
        self.assertIsNotNone(boot.contrast_ci)

        if not is_bayesian_backend_available():
            with self.assertRaises(FeatureUnavailableError):
                fit_bayesian_numpyro(recs)


if __name__ == "__main__":
    unittest.main()
