# MENSURA Final Release Audit Report

- **Package Version:** `0.1.0rc1` (PEP 440 RC; final `v0.1.0` tag withheld until external gates pass)
- **Final Release Verdict:** **NOT READY FOR FINAL `v0.1.0`** (`RC core ready; external validation gates pending`)

## Gate Summary

| Gate | Status | Evidence Path | Notes |
|---|---|---|---|
| Core CPU Test Suite (47 tests, 13 modules) | `PASS` | `docs/release_audit/test_matrix.md` | 47/47 passed including production REML FD gradient, 21-pt GH quadrature, certified convex-GP dual lower bound, zip-slip security, CLI, and determinism. |
| FastAPI Service & Browser Dashboard | `PASS` | `tests/integration/test_m7_api_dashboard.py` | 3/3 passed (HTML dashboard, sample/analyze/history, HTTP 413 upload cap, HTTP 501 ordinal block, redaction). |
| Package Build (Wheel + Sdist) & Clean Install | `PASS` | `dist/` | Wheel and sdist built and verified outside source directory. |
| Lint / Mypy / Pytest / Pydantic 2.x Evidence | `BLOCKED` | `docs/release_audit/lint_typecheck_report.json` | Run `python3 scripts/run_lint_typecheck.py` on a dev host with `ruff`, `mypy`, `pytest`, and Pydantic 2.x. |
| External R `lme4::lmer()` / `glmer()` Cross-Check | `BLOCKED` | `docs/release_audit/r_lme4_validation.json` | Run `PYTHONPATH=src python3 scripts/r_validation/run_r_crosscheck.py` on an R host (`lme4`, `jsonlite`). |
| NumPyro NUTS & SVI SBC, PPC, R-hat/ESS/Divergences | `BLOCKED` | `docs/release_audit/numpyro_sbc_validation.json` | Run `PYTHONPATH=src python3 scripts/run_numpyro_sbc.py` with `mensura[bayesian]`. |
| Real-Data Empirical Audits (H-R1 / H-R2) | `NOT RUN` | `docs/release_audit/empirical_audits_status.md` | Synthetic harnesses executed; real-data runs require GPU/gated dataset access. |
