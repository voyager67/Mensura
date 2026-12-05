# MENSURA Final Release Audit Report

- **Package Version:** `0.1.0rc1` (PEP 440 RC; final `v0.1.0` tag withheld until external gates pass)
- **Final Release Verdict:** **NOT READY FOR FINAL `v0.1.0`** (`RC core ready; external validation gates pending`)

## Gate Summary

| Gate | Status | Evidence Path | Notes |
|---|---|---|---|
| Core CPU Test Suite (44 tests) | `PASS` | `docs/release_audit/test_matrix.md` | 44/44 passed across 12 modules (unit, adapters, statistical, numerical, property, regression, reproducibility, CLI, API/dashboard). |
| FastAPI Service & Browser Dashboard | `PASS` | `tests/integration/test_m7_api_dashboard.py` | 3/3 passed (HTML dashboard, end-to-end sample/analyze/history, HTTP 413 upload cap, HTTP 501 ordinal block, redaction). |
| Package Build (Wheel + Sdist) & Clean Install | `PASS` | `dist/` | Wheel and sdist built and verified outside source directory. |
| External R `lme4::lmer()` / `glmer()` Cross-Check | `BLOCKED` | `scripts/r_validation/run_r_crosscheck.py` | `Rscript`/`lme4` unavailable in offline sandbox. |
| NumPyro NUTS/SVI SBC & PPC | `BLOCKED` | `scripts/run_numpyro_sbc.py` | `jax`/`numpyro` unavailable in offline sandbox. |
| Ruff / Mypy / Pydantic 2.13.5 Live Run | `BLOCKED` | `.github/workflows/ci.yml` | Code migrated to dual Pydantic 1/2 compatibility; live execution requires online/dev host. |
| Real-Data Empirical Audits (H-R1 / H-R2) | `NOT RUN` | `docs/release_audit/empirical_audits_status.md` | Synthetic harnesses executed; real-data runs require GPU/gated dataset access. |
