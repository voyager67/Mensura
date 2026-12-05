# Known Issues & Open External Gates

1. **External R `lme4` Cross-Validation (`BLOCKED` in offline sandbox)**: `Rscript` / `lme4` not installed in sandbox. Run `PYTHONPATH=src python3 scripts/r_validation/run_r_crosscheck.py` on an R host to produce `docs/release_audit/r_lme4_validation.json`.
2. **NumPyro NUTS / SVI SBC & PPC (`BLOCKED` in offline sandbox)**: `jax` / `numpyro` not installed in sandbox. Run `pip install -e ".[bayesian]" && PYTHONPATH=src python3 scripts/run_numpyro_sbc.py` to produce `docs/release_audit/numpyro_sbc_validation.json`.
3. **Pydantic 2.x Runtime Execution (`BLOCKED` in offline sandbox)**: Code migrated to dual Pydantic 1.10.x / 2.x compatibility (`src/mensura/core/_pydantic.py`) and CI matrix covers Python 3.11–3.13 + Pydantic 1.x/2.x; live execution on Pydantic 2.13.5 requires an online/dev host.
4. **Ruff & Mypy Execution (`BLOCKED` in offline sandbox)**: Not installed in sandbox; run `ruff check src tests scripts && mypy src/mensura && pytest` on a dev host.
5. **Ordinal CLMM (`UNAVAILABLE` by scope decision)**: No verified licensed CLMM backend; ordinal variance estimation and MDE remain safely blocked (`FeatureUnavailableError`, HTTP 501 in API).
