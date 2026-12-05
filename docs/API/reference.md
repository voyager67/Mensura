# MENSURA Public Python & CLI API Reference

## Core & Schema
- `mensura.core.config`: `MensuraConfig`, `make_rng(seed)`
- `mensura.core.errors`: `MensuraError`, `SchemaValidationError`, `IngestionError`, `AdapterError`, `DesignIdentifiabilityError`, `EstimationError`, `FeatureUnavailableError`, `ValidationGateError`, `ConfigurationError`
- `mensura.core.registry`: `EvidenceStatus` (`STABLE`, `EXPERIMENTAL`, `PLANNED`, `UNAVAILABLE`, `UNIDENTIFIED`, `FAILED`)
- `mensura.schema`: `ScoreRecord`, `OutcomeType`, `export_json_schema`, `validate_records`, `validate_against_json_schema`
- `mensura.ingestion`: `read_parquet`, `write_parquet`, `read_jsonl`, `write_jsonl`, `iter_jsonl`, `build_manifest`, `verify_manifest`, `sha256_file`

## Adapters
- `mensura.adapters`: `load_lm_eval_samples`, `load_inspect_log`, `load_olmes_predictions`, `load_generic_records`, `load_generic_jsonl`

## Design Diagnostics & Repair
- `mensura.design`: `build_design_structure`, `compute_reml_gram_rank`, `diagnose_design`, `run_design_gate`
- `mensura.design.repair`: `plan_minimal_identifiability_repair`, `RepairPlan`

## Estimators (M4)
- `mensura.estimators.moments`: `fit_balanced_mom`, `compute_balanced_ems_matrix` (`STABLE`)
- `mensura.estimators.reml`: `fit_crossed_reml` (`STABLE` CPU-verified; external R cross-check script included)
- `mensura.estimators.glmm`: `fit_binary_glmm`, `marginalize_logit_mean` (`EXPERIMENTAL`)
- `mensura.estimators.bootstrap`: `run_parametric_bootstrap` (`STABLE` for Gaussian)
- `mensura.estimators.bayesian`: `fit_bayesian_numpyro`, `is_bayesian_backend_available` (`UNAVAILABLE`/`EXPERIMENTAL`)

## Comparison, Power, Allocation, PPI, Sequential & Reporting
- `mensura.comparison`: `compare_systems_paired`, `compute_paired_contrast_variance`, `compute_g_and_phi_coefficients`, `estimate_empirical_item_correlation`, `general_component_paired_variance`
- `mensura.comparison.metrics`: `compute_paired_win_rate`
- `mensura.power`: `two_sided_power`, `mde_approx`, `mde_exact`, `probability_of_correct_sign`, `summarize_power`, `compute_marginal_binary_contrast`
- `mensura.allocation`: `EvaluationCostModel`, `evaluate_dstudy_design`, `compute_structural_variance_floor`, `AllocationBounds`, `optimize_allocation_for_mde`, `optimize_allocation_for_budget`
- `mensura.ppi`: `estimate_ppi_subset_mean`, `PPIEstimate`
- `mensura.sequential`: `SequentialAssumptions`, `compute_independent_block_cs`
- `mensura.reporting`: `EvalCard`, `plot_variance_decomposition`, `plot_rho_sensitivity`

## CLI (`mensura`)
- `mensura status`
- `mensura diagnose <input.parquet|jsonl>`
- `mensura estimate <input> --backend <reml|mom|glmm> [--components ...]`
- `mensura compare <input> --system-a <A> --system-b <B> [--output-dir <dir>]`
- `mensura allocate <input> --target-mde <val> [--cost-gen ...] [--cost-judge ...]`
