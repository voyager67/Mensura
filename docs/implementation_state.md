# MENSURA Implementation State & Workspace Inventory

**Audit Date:** 2026-12-05  
**Repository Path:** `/working_dir/c_de79676d077794fc/mensura`  
**Branch:** `main`  
**Authoritative Track:** Open-source evaluation measurement & research-infrastructure platform (`v0.1.0-rc`). Methods-flagship direction is **NO-GO** (M0c); R1 and R2 are rejected as novel methods contributions.

---

## 1. Phase 0 Workspace Inventory (Pre-Build State)

Prior to starting M1, `/working_dir/c_de79676d077794fc` contained only `user_uploaded_files/` (no existing repository, no M1–M4 code, no tests, no CI). All files in `mensura/` were authored, executed, and verified in this build session.

### Sandbox Environment Observed
- **CPU / RAM / GPU:** 2 CPU cores, 7.8 GiB RAM, No GPU.
- **Python:** `3.11.2` with `numpy 2.1.3`, `scipy 1.15.2`, `pandas 2.2.3`, `pyarrow 26.0.0`, `pydantic 1.10.4`, `click 8.5.0`, `rich 14.2.0`, `matplotlib 3.10.1`, `jsonschema 4.23.0`, `PyYAML 6.0`.
- **Unavailable in offline sandbox:** `R`/`Rscript`/`lme4`, `jax`/`numpyro`, `pytest`, `ruff`, `mypy`, `cvxpy`, outbound network, and gated `DOVE_Lite` credentials.

---

## 2. Milestone Status Ledger (Post-Execution)

| Milestone | Scope | Status | Verification Evidence / Remaining Blockers |
|---|---|---|---|
| **M1** | Foundation, Schema v1, Parquet/JSONL IO, SHA-256 manifests, config/errors/logging, CI | **Validated (CPU)** | `tests/unit/test_m1_foundation.py` (6/6 pass). |
| **M2** | Adapters (`lm-eval`, `inspect_ai`, `olmes`, generic) preserving pre-reducer records & missing facets | **Validated (CPU)** | `tests/adapters/test_m2_adapters.py` (4/4 pass). |
| **M3** | Sparse incidence, balance/connectedness, exact REML Gram-rank & confounding, hard gate | **Validated (CPU)** | `tests/unit/test_m3_design.py` (6/6 pass). |
| **M4** | Exact balanced MoM, crossed REML, binary GLMM Laplace, parametric bootstrap, NumPyro/SVI, ordinal gate | **Partially Validated (External R & NumPyro gates pending)** | `tests/statistical/test_m4_estimators.py` (6/6 pass: exact MoM==REML agreement, Defect #1 regression, 20-seed recovery <=35% median rel error, unbalanced REML, binary GLMM scale separation, bootstrap). **Blockers:** R `lme4::lmer()/glmer()` external cross-check (`scripts/r_validation/validate_against_lme4.R`) and NumPyro/JAX SBC require external host. Ordinal CLMM explicitly `UNAVAILABLE`. |
| **M5** | Paired contrasts, covariance sensitivity ($\rho$ grid), G/Phi, exact power/MDE/`P_correct_sign`, binary G-comp | **Validated (CPU)** | `tests/statistical/test_m5_comparison_power.py` (3/3 pass, Monte Carlo verified). |
| **M6** | Attributed classical D-study, cost model, exact bounded integer search w/ certificates, PPI overlap covariance, validity-gated sequential CS | **Validated (CPU)** | `tests/statistical/test_m6_allocation_ppi_seq.py` (3/3 pass, Monte Carlo verified). |
| **M7** | EvalCard JSON/Markdown/plots w/ redaction, CLI, docs, provenance | **Partially Complete (H-R1/H-R2 real-data audits pending)** | `tests/integration/test_m7_evalcard_cli.py` (2/2 pass). Real-model H-R1/H-R2 empirical audits not executed due to offline/no-GPU/gated-data constraints. |
| **M8** | `make reproduce-quick`, `scripts/verify_release.py`, licensing, governance, truthful v0.1.0 status | **Executed — Verdict: NOT READY for final v0.1.0 tag** | CPU quick reproduction and full 30-test suite pass; external R `lme4` cross-check and NumPyro SBC remain explicit blockers before final `v0.1.0` tag. |
