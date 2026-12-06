# MENSURA External Validation Handoff Checklist (`v0.2.0rc2`)

This checklist covers all **6 external validation procedures** (plus Docker verification) that cannot run in an offline, R-free, JAX-free, Docker-free sandbox. Execute these in order on a local workstation or CI runner before promoting `v0.2.0rc2` to a final stable release tag.

> **Distinguishing `ENV_BLOCKED` vs `FAILED`:**
> - **`ENV_BLOCKED`**: A required external runtime/dependency (`Rscript`, `lme4`, `jax`, `numpyro`, `ruff`, `mypy`, `docker`, or gated dataset credentials) is not installed or accessible. The validation JSON does not exist yet.
> - **`FAILED`**: The script ran to completion, wrote the validation JSON, and one or more preregistered numerical, convergence, or lint/type assertions failed. **Never weaken tolerances or delete assertions to make a failed check pass.**

---

## 1. Ruff, Mypy & Pydantic 2.x Runtime Matrix

- **Prerequisites**: Python 3.11, 3.12, or 3.13 with internet access.
- **Install**:
  ```bash
  python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
  pip install -e ".[dev,api]"
  pip install "pydantic>=2.7,<3.0"
  ```
- **Execute**:
  ```bash
  python scripts/run_lint_typecheck.py
  ```
- **Expected Output**: `docs/release_audit/lint_typecheck_report.json`
- **Pass Criteria**: `ruff_passed == true`, `mypy_passed == true`, `pytest_passed == true`, `pydantic_v2_tested == true` (zero skipped tests counted as passes).
- **If Failed**: Inspect `ruff`/`mypy`/`pytest` stderr in the report JSON, fix code issues cleanly, add a regression test, and re-run.

## 2. External R `lme4::lmer()` & `lme4::glmer()` Cross-Validation

- **Prerequisites**: R (>= 4.2) with `lme4` and `jsonlite` installed:
  ```bash
  Rscript -e 'install.packages(c("lme4", "jsonlite"), repos="https://cloud.r-project.org")'
  ```
- **Execute**:
  ```bash
  python scripts/r_validation/run_r_crosscheck.py
  ```
- **Expected Output**: `docs/release_audit/r_lme4_validation.json`
- **Pass Criteria**:
  - `n_balanced_continuous_seeds >= 20` and `n_unbalanced_continuous_seeds >= 5`
  - `continuous_passed_tol_1e_3 == true` (variance components match `lme4::lmer()` within `1e-3`)
  - `n_binary_seeds >= 5` and `binary_passed_tol_5e_2 == true` (binary GLMM matches `lme4::glmer()` within `5e-2`)
- **If Failed**: Do **not** promote `binary_glmm_laplace` from `EXPERIMENTAL` to `STABLE` if `binary_passed_tol_5e_2` fails; inspect boundary-variance or Laplace Hessian discrepancies in `src/mensura/estimators/glmm.py` or `reml.py`.

## 3. NumPyro NUTS & SVI Simulation-Based Calibration (SBC) + PPC

- **Prerequisites**: Python 3.11+ with `jax` and `numpyro`.
- **Install**:
  ```bash
  pip install -e ".[bayesian]"
  ```
- **Execute**:
  ```bash
  python scripts/run_numpyro_sbc.py
  ```
- **Expected Output**: `docs/release_audit/numpyro_sbc_validation.json`
- **Pass Criteria**:
  - `n_sbc_replicates >= 20`
  - `nuts_sbc_ks_uniform_pvalue >= 0.05` and `svi_sbc_ks_uniform_pvalue >= 0.05`
  - `nuts_max_rhat <= 1.05`, `nuts_min_ess >= 100.0`, `nuts_total_divergences == 0`
  - `ppc_mean_pvalue_median` and `ppc_var_pvalue_median` both in `[0.05, 0.95]`
- **If Failed**: Keep `numpyro_nuts_svi` labeled `EXPERIMENTAL`; investigate prior parameterization or non-centered reparameterization in `src/mensura/estimators/bayesian.py`.

## 4. Real-Data H-R1 Empirical Audit (Optional for Software Tag; Required for Empirical Claims)

- **Prerequisites**: Real multi-facet evaluation logs converted to `ScoreRecord v1` Parquet via `mensura` adapters (respecting upstream benchmark licenses).
- **Execute**:
  ```bash
  python experiments/H-R1/run_hr1_audit.py --input-parquet path/to/real_scores.parquet --output-json docs/release_audit/hr1_real_audit.json
  ```
- **Expected Output**: `docs/release_audit/hr1_real_audit.json`
- **Pass Criteria**: Completes without design-identifiability bypasses; clearly labels any confounded facets; never conflates synthetic fixture outputs with real-model measurements.

## 5. Real-Data H-R2 Empirical Audit (Optional for Software Tag; Required for Empirical Claims)

- **Prerequisites**: Real evaluation logs with multiple templates/judges/runs.
- **Execute**:
  ```bash
  python experiments/H-R2/run_hr2_audit.py --output-json docs/release_audit/hr2_real_audit.json
  ```
- **Expected Output**: `docs/release_audit/hr2_real_audit.json`
- **Pass Criteria**: Reproducible manifest hash, finite variance decomposition, and truthful reporting of structural variance floors.

## 6. Final Release Gate & Container Verification

- **Execute**:
  ```bash
  python scripts/verify_release.py --final-release
  docker compose build && docker compose up -d
  curl -sf http://127.0.0.1:8000/api/health
  docker compose down
  ```
- **Pass Criteria**: `verify_release.py --final-release` exits `0` with `"final_stable_release_ready": true`, and container `/api/health` returns `"status": "ok"` with non-root user execution.
