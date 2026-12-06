# MENSURA Test Matrix (`v0.2.0rc2`)

Generated from actual execution (`python3 -m unittest discover -s tests -p "test_*.py" -v`, Python 3.11.2, Linux x86_64): **66/66 tests passed, 0 failed, 0 skipped** across **14 test modules**.

| # | Test Module | Suite Category | Tests Executed | Status |
|---|---|---|---|---|
| 1 | `tests/unit/test_m1_foundation.py` | Unit (M1 Schema, IO, Manifests, Redaction) | 6 | `INTERNAL_PASSED` |
| 2 | `tests/adapters/test_m2_adapters.py` | Adapters (`lm-eval`, `inspect_ai`, `olmes`, generic) | 4 | `INTERNAL_PASSED` |
| 3 | `tests/unit/test_m3_design.py` | Unit (M3 Gram-Rank, Identifiability, Ordinal Block) | 6 | `INTERNAL_PASSED` |
| 4 | `tests/statistical/test_m4_estimators.py` | Statistical (Balanced MoM, Crossed REML, GLMM, Bootstrap) | 6 | `INTERNAL_PASSED` |
| 5 | `tests/statistical/test_m4_numerical_checks.py` | Numerical (Production REML FD Gradient, 21-pt GH, Bootstrap Withhold) | 3 | `INTERNAL_PASSED` |
| 6 | `tests/statistical/test_m5_comparison_power.py` | Statistical (Paired Contrasts, Power/MDE/`P_correct_sign`) | 3 | `INTERNAL_PASSED` |
| 7 | `tests/statistical/test_m6_allocation_ppi_seq.py` | Statistical (D-Study Integer Allocation, PPI Overlap, Sequential CS) | 3 | `INTERNAL_PASSED` |
| 8 | `tests/integration/test_m7_evalcard_cli.py` | Integration (EvalCard Redaction, Core CLI) | 2 | `INTERNAL_PASSED` |
| 9 | `tests/integration/test_m7_api_dashboard.py` | Integration (FastAPI, Dashboard HTML, Upload Cap, Ordinal 501) | 3 | `INTERNAL_PASSED` |
| 10 | `tests/property/test_invariants.py` | Property (Scale/Shift/Permutation/Monotonicity/Antisymmetry) | 5 | `INTERNAL_PASSED` |
| 11 | `tests/regression/test_defect_regressions.py` | Regression (Defect #1, GLMM $\pi^2/3$, Repair Cost Ratio) | 2 | `INTERNAL_PASSED` |
| 12 | `tests/regression/test_edge_cases_security.py` | Security & Edge Cases (Zip-Slip, Convex-GP Lower Bound, Degenerate Inputs) | 3 | `INTERNAL_PASSED` |
| 13 | `tests/reproducibility/test_determinism.py` | Reproducibility (`reproduce_quick.py` Determinism & Manifests) | 1 | `INTERNAL_PASSED` |
| 14 | `tests/e2e/test_golden_scenarios.py` | Expansion E2E (G2.1–G2.9, SQLite v3 Migrations, Bearer Auth RBAC Matrix, AgentEval Sandbox Honesty, Durable Restart Persistence, Full B1–B12 API/CLI, Fuzz/500 Prevention) | 19 | `INTERNAL_PASSED` |
| | **Total** | **14 Modules** | **66** | **66 Passed / 0 Failed / 0 Skipped** |

## External Validation Suites (Not Run in Offline Sandbox)

| Suite | Status | Blocker |
|---|---|---|
| Ruff + Mypy + Pydantic 2.x pytest matrix | `ENV_BLOCKED` | `ruff`, `mypy`, `pytest`, and `pydantic>=2.0` absent in offline sandbox. |
| R `lme4::lmer()` / `lme4::glmer()` cross-validation | `ENV_BLOCKED` | `Rscript` / `lme4` absent in offline sandbox. |
| NumPyro NUTS & SVI SBC + PPC | `ENV_BLOCKED` | `jax` / `numpyro` absent in offline sandbox. |
| Docker image build & Compose smoke test | `ENV_BLOCKED` | Docker daemon absent in offline sandbox. |
| Real-data H-R1 / H-R2 empirical audits | `EXTERNAL_NOT_RUN` | Requires real model/dataset evaluation logs outside sandbox. |
