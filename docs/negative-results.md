# Negative, Rejected, and Inconclusive Findings Log

Per MENSURA evidence discipline, rejected novelty hypotheses and negative/inconclusive empirical findings are retained publicly.

## 1. Withdrawn Novelty Claims (M0 / M0c)
- **C1–C5 (Initial Discovery Report)**: Withdrawn after M0 prior-art audit demonstrated established coverage in G-theory, cross-classified GLMMs, classical D-study/integer allocation, MultiPPI, GLIDE, and CAQ.
- **R1 (Evaluation Design Repair) & R2 (Robust Evaluation Allocation)**: Rejected by M0c as novel statistical methods contributions. MENSURA pivoted to an open-source research-infrastructure release.

## 2. M4 Estimator Draft Defects Repaired
- **Defect #1 (MoM item main-effect bias)**: Confirmed and fixed via exact 5D Kronecker orthogonal projections and complement residual pooling (`Q_e = P_fixed_perp - sum_{k!=e} Q_k`).
- **Small-$n_i$ Cramér-Rao Limit**: With $n_i = 20$ items and 2 systems ($\text{df}_{si} = 19$), 20-seed REML median relative error on $\sigma^2_{si}$ was `44.4%` (exceeding the preregistered `35%` target). Rather than loosening the threshold, we documented this finite-sample Cramér-Rao floor and verified that at $n_i = 40$ ($\text{df}_{si} = 39$), REML achieves `<35%` median relative error with 20/20 convergence.

## 3. H-R2 Synthetic Stress-Test Finding (Cross-Family Transfer Failure)
In `experiments/H-R2/run_hr2_audit.py` (synthetic stress test, `n_i=24, n_t=2, n_r=2, n_j=2`, tolerance `20%` relative MDE error):
- Only **3 of 12 (25.0%)** directed cross-family MDE transfers stayed within the preregistered `20%` tolerance.
- Two distinct drivers caused transfer failure: (a) severe finite-sample variance of REML estimates for `st` and `sj` when `n_t = 2, n_j = 2` ($\text{df} = 1$), and (b) true judge-variance regime shift (`family_pair_C_high_judge_shift`, where relative MDE error reached `98%–105%`).
- **Implication**: Pilot D-study projections built from only 2 templates or 2 judges are unreliable for cross-family transfer without wider pilot facet coverage or explicit uncertainty intervals.
