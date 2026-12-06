# MENSURA Upgrade & Migration Guide (`v0.1.0rc1` -> `v0.2.0rc1`)

## Backward Compatibility Guarantees
- `ScoreRecord v1` schema is **100% unchanged**; all existing JSONL and Parquet files created under `v0.1.0rc1` remain directly readable without migration.
- All 6 baseline CLI commands (`status`, `diagnose`, `estimate`, `compare`, `allocate`, `serve`) and all 7 baseline FastAPI endpoints (`/`, `/api/health`, `/api/datasets/import`, `/api/datasets/sample`, `/api/datasets/{id}/diagnose`, `/api/analyze`, `/api/experiments`) preserve their exact interfaces and exit codes.
- All 47 baseline unit and integration tests continue to pass untouched.

## New Platform Persistence (SQLite Migrations)
- MENSURA `v0.2.0rc1` introduces an opt-in SQLite metadata store (`mensura.platform.MetadataStore`) with versioned, reversible migrations (`migrate_up()`, `migrate_down()`).
- Schema `v1` creates `workspaces`, `projects`, `audit_events`, `jobs`, and `entity_store` tables with foreign-key enforcement and WAL journaling.
- No external database daemon is required for local or single-node deployments.

## New CLI Command Groups
- `mensura traces` (`import`, `inspect`, `to-dataset`)
- `mensura monitor` (`check`)
- `mensura ci` (`run` — deterministic exit codes `0`, `10`, `11`, `12`, `13`)
- `mensura judge` (`audit`)
- `mensura benchmark` (`audit`)
- `mensura human-review` (`summary`)
- `mensura agent` (`evaluate`)
- `mensura multimodal` (`wer`, `temporal-iou`)
- `mensura efficiency` (`summarize`)
- `mensura slices` (`analyze`)
- `mensura experiment` (`verify-bundle`)
- `mensura report` (`bundle`)

## Evidence Maturity & External Gates (Unchanged Policy)
- Unvalidated or unavailable statistical backends (`binary_glmm_laplace`, `numpyro_nuts_svi`, `ordinal_clmm`) remain strictly labeled `EXPERIMENTAL` or `UNAVAILABLE`.
- External release gates (R `lme4` cross-validation, NumPyro NUTS/SVI SBC, Ruff/mypy, Pydantic 2.x matrix, Docker build) must still be executed in an online/external environment before promoting a final stable tag.
