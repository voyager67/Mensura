# MENSURA Implementation State

**Version:** `0.2.0rc2` | **Branch:** `main` | **Updated:** 2026-12-06

Status vocabulary: `NOT_STARTED`, `IN_PROGRESS`, `IMPLEMENTED_UNVERIFIED`, `TESTED_LOCAL`, `EXTERNAL_VALIDATED`, `BLOCKED`, `COMPLETE`.

## Historical `v0.1.0rc1` Core Baseline (M1–M8)

| Milestone | Scope | Status | Evidence / Blocker |
|---|---|---|---|
| **M1** | Foundation, Schema v1, Dual Pydantic 1/2, Parquet/JSONL, SHA-256 Manifests, Logging/Config | `TESTED_LOCAL` | `tests/unit/test_m1_foundation.py` (6/6 pass). Pending live Pydantic 2.x + Ruff/Mypy on online host. |
| **M2** | Adapters (`lm-eval`, `inspect_ai`, `olmes`, generic) | `TESTED_LOCAL` | `tests/adapters/test_m2_adapters.py` (4/4 pass). |
| **M3** | Sparse incidence, exact REML Gram-rank, confounding, hard gate, design repair | `TESTED_LOCAL` | `tests/unit/test_m3_design.py` (6/6 pass). |
| **M4** | Balanced MoM, crossed REML, binary GLMM Laplace, bootstrap, NumPyro NUTS/SVI, ordinal gate | `BLOCKED` (external R & NumPyro gates) | Local: `test_m4_estimators.py` (6/6) + `test_m4_numerical_checks.py` (3/3) pass. External `R lme4` and `NumPyro SBC` blocked by offline sandbox. Ordinal CLMM explicitly `UNAVAILABLE`. |
| **M5** | Paired contrasts, correlation sensitivity, G/Phi, exact power/MDE/`P_correct_sign`, binary G-comp | `TESTED_LOCAL` | `tests/statistical/test_m5_comparison_power.py` (3/3 pass). |
| **M6** | Classical D-study, cost model, certified convex-GP dual lower bound, exact integer search, PPI, sequential CS | `TESTED_LOCAL` | `tests/statistical/test_m6_allocation_ppi_seq.py` (3/3 pass). |
| **M7** | EvalCard JSON/Markdown/plots, CLI, FastAPI service & dashboard, H-R1/H-R2 harnesses | `TESTED_LOCAL` (real-data audits `NOT RUN`) | `test_m7_evalcard_cli.py` (2/2) + `test_m7_api_dashboard.py` (3/3) pass. Real-data H-R1/H-R2 `NOT RUN`. |
| **M8** | Packaging (wheel/sdist), clean install, `reproduce-quick`/`full`, 5-state `verify_release.py` | `BLOCKED` (external gates for final tag) | `--core` passes (`INTERNAL_PASSED`); `--final-release` truthfully exits non-zero until R/NumPyro/Lint gates pass. |

## Platform Expansion & Internal Closure (`v0.2.0rc1` -> `v0.2.0rc2`)

| Group | Scope | Status | Evidence / Notes |
|---|---|---|---|
| **Platform** | SQLite v3 durable migrations, Bearer token `TokenAuthProvider` (production fail-closed, anti-spoofing), RBAC audit log, `JobManager`, `PluginRegistry` | `TESTED_LOCAL` | `tests/e2e/test_golden_scenarios.py` (migrations, full 5-role Bearer Auth matrix, durable restart persistence). |
| **B1–B12** | Traces, DriftWatch, EvalCI (+ GH Actions), JudgeLab, BenchmarkGuard, HumanReview, AgentEval (honest rlimit trusted-fixture runner + `FeatureUnavailableError` for untrusted code), Multimodal, Efficiency/Pareto, Fairness Slices, Experiment Studio, Reproduction Reports | `TESTED_LOCAL` | All 9 Golden E2E scenarios (G2.1–G2.9), CLI commands, full B1–B12 FastAPI endpoints, and 9-tab dashboard verified (`66/66` tests across `14` test modules). |
| **Container Ops** | Non-root `Dockerfile`, `compose.yaml`, CycloneDX 1.5 SBOM | `BLOCKED` (Docker daemon unavailable in sandbox) | Files verified statically; `docker compose build` must be run on host with Docker. |
