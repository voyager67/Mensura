# Changelog

## [0.1.0-rc] - 2026-12-05
### Implemented (Executed & Verified on CPU)
- **M1 Foundation**: Canonical Schema v1 (`y[s,i,t,r,j]`), strict Pydantic validation, Draft-7 JSON Schema export, PyArrow Parquet & streaming JSONL IO, SHA-256 dataset manifests, structured JSON logging with secret/path redaction, deterministic local RNG config.
- **M2 Adapters**: Pre-reducer adapters for `lm-evaluation-harness`, `inspect_ai` (`.json` and `.eval` zip), `OLMES`, and generic JSONL/dict inputs with explicit `lossy_source_flags` (missing facets preserved as `None`).
- **M3 Design Diagnostics**: Sparse incidence builder, balance/connectedness diagnostics, exact REML projected Frobenius Gram-matrix rank & confounding detector, structural floor warnings, hard `run_design_gate` blocking unidentified/ordinal inputs.
- **M4 Estimators (Partial Gate — CPU Core Verified, External R/NumPyro Pending)**:
  - Exact 5D orthogonal Kronecker EMS balanced Method of Moments (`balanced_mom`, `STABLE`), fixing M4 draft Defect #1.
  - Exact crossed random-effects REML (`crossed_reml`, `STABLE` on CPU suite) with analytical gradients, matching balanced MoM identically and passing 20-seed recovery (`>=18/20` convergence, median relative error `<=35%`).
  - Binary crossed GLMM Laplace (`binary_glmm_laplace`, `EXPERIMENTAL`) with separate latent logit and Gauss-Hermite marginal probability scales.
  - Parametric bootstrap (`run_parametric_bootstrap`, `STABLE` for Gaussian) with convergence accounting and interval withholding.
  - Lazy-loaded NumPyro NUTS/SVI module (`UNAVAILABLE` when `jax`/`numpyro` absent; `EXPERIMENTAL` pending SBC).
  - Ordinal CLMM explicitly marked `UNAVAILABLE` and safely blocked.
- **M5 Comparison & Power**: Paired contrasts with cross-system correlation sensitivity ($\rho$ grid), G/Phi coefficients, exact two-sided power, approx/exact MDE, `P_correct_sign`, and binary G-computation marginalization (Monte Carlo verified).
- **M6 Allocation, PPI & Sequential**: Classical attributed D-study, cost model, exact bounded integer search with optimality certificates (`gap=0.0`) and structural floor infeasibility diagnosis, PPI with exact overlap covariance (Monte Carlo verified), validity-gated independent-block Hoeffding-mixture confidence sequence.
- **M7/M8 Reporting, CLI & Verification**: EvalCard JSON/Markdown/plots with redaction, Click CLI, `scripts/reproduce_quick.py`, `scripts/verify_release.py`, R `lme4` cross-validation script (`scripts/r_validation/validate_against_lme4.R`).

### Pending Before Final v0.1.0 Tag
- Execute `scripts/r_validation/validate_against_lme4.R` on a host with R + `lme4` to cross-verify `crossed_reml` and `binary_glmm_laplace` against `lme4::lmer()` and `lme4::glmer()`.
- Execute NumPyro/JAX NUTS & SVI reduced-model SBC on a host with `jax` + `numpyro` installed.
- Execute optional empirical H-R1/H-R2 audits on real evaluation logs (requires external model/dataset access).
