# Prior-Art Attribution Register (M0 / M0c Carry-Forward)

MENSURA makes **zero** claim of inventing any statistical estimator, allocation algorithm, PPI variance formula, or sequential confidence sequence. Evidence grades from M0/M0c are preserved verbatim (`V-source`, `V-abstract`, `V-record`).

| Domain | Reference | Evidence Grade | How MENSURA Uses / Attributes It |
|---|---|---|---|
| Classical G-theory allocation | Woodward & Joe (1973), DOI `10.1007/BF02291112`; Sanders, Theunissen & Baas (1989, 1991); Sanders (1992); Marcoulides (1993, 1995) | `V-abstract` | Attributed basis for `mensura.allocation` D-study and bounded integer design search. |
| Connectedness & design repair | Eccleston & Hedayat (1974), DOI `10.1214/aos/1176342876`; Butz (1982); Eckes (Many-Facet Rasch) | `V-abstract` / `V-record` | Basis for M3 bipartite connectedness and `mensura.design.repair` (R1 rejected as novel method). |
| Optimal variance-component design | Mukerjee & Huda (1988), DOI `10.1093/biomet/75.1.75`; Rasch et al. | `V-record` | Background prior art for variance-component design. |
| Robust / Bayesian allocation | Tishkovskaya et al. (2023); Williamson et al. (2025); Bartuska et al. (2024); Bark et al. (2026), arXiv:2604.16203 | `V-abstract` | Established prior art that led M0c to reject R2 as a novel method. |
| Prediction-Powered Inference (PPI) | Angelopoulos et al. (2023); MultiPPI (arXiv:2603.27414); Cost-Optimal Active AI Evaluation (arXiv:2506.07949); LLM-as-Judge on a Budget (arXiv:2602.15481v2) | `V-abstract` | Basis for `mensura.ppi` with exact subset-overlap covariance. |
| Anytime-valid sequential inference | Howard et al. (2021); GLIDE (arXiv:2605.31278v3, code/license unresolved); CAQ (arXiv:2610.30019v2) | `V-source` (GLIDE §4.1) / `V-abstract` | Basis for validity-gated `mensura.sequential` independent-block Hoeffding-mixture CS; GLIDE not depended on. |
| LLM evaluation measurement | Ask Which, Not How Good (arXiv:2609.27787); Model or Scaffold? (arXiv:2611.41619); ReliableEval (arXiv:2505.22169); Three Ways CTT Can Mislead About LLM Judges (arXiv:2609.29709v2); How many prompts, models, and runs? (arXiv:2611.37347); Deployment Decision Reliability (arXiv:2608.11323) | `V-abstract` | Establishes LLM evaluation variance-component territory and single-judge ceilings. |
