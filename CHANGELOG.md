# Changelog

## [0.2.0rc2] - 2026-12-06
### Final Internal Closure & Security/Persistence Hardening
- **Security (Auth & RBAC)**: Removed caller-supplied `X-Mensura-Role` header trust; implemented server-validated `TokenAuthProvider` (constant-time Bearer token auth), fail-closed `production` mode when unconfigured, least-privilege `local_dev` separation, and full 5-role RBAC test coverage.
- **Security (AgentEval Sandbox)**: Restricted `run_sandboxed_agent_fixture()` to trusted local fixtures with POSIX `RLIMIT_CPU`/`RLIMIT_FSIZE`/`RLIMIT_CORE` caps and clean timeout handling; raises `FeatureUnavailableError` when `allow_untrusted_code=True`.
- **Durable Persistence (SQLite v3)**: Added reversible Migration v3 (`datasets`, `experiments`, `trace_spans`) and migrated all FastAPI datasets, experiments, traces, annotation workspaces, media artifacts, workbench runs, and reproduction bundles to durable SQLite storage with explicit delete/export endpoints.
- **API & Dashboard Completion**: Added missing B6 HumanReview, B8 Multimodal, B11 Workbench, and B12 Report Bundle REST routes and completed the 9-tab browser dashboard wired to live backend endpoints.
- **Release Verifier & External Handoff**: Upgraded `scripts/verify_release.py` to 5-state gate reporting (`INTERNAL_PASSED`, `INTERNAL_FAILED`, `ENV_BLOCKED`, `EXTERNAL_PASSED`, `EXTERNAL_NOT_RUN`), reconciled all docs to `66/66` tests across `14` modules, and added `docs/release_audit/EXTERNAL_VALIDATION_HANDOFF.md`.

## [0.2.0rc1] - 2026-12-06
### Platform Expansion (Integrated on top of v0.1.0rc1 — Zero Regressions)
- **Shared Platform Foundation (`mensura.platform`)**: SQLite `MetadataStore` with WAL/FK and reversible versioned migrations (`migrate_up`/`migrate_down`), RBAC (`Role`, `Actor`, `require_permission` with audit trail), idempotent `JobManager`, and `PluginRegistry`.
- **B1 Trace Intelligence (`mensura.traces`)**: OpenTelemetry GenAI & MLflow span ingestion with payload redaction policies (`metadata_only|redacted|full`), trace tree & critical-path/error-waterfall reconstruction, and reversible `trace_to_dataset()` conversion to `ScoreRecord v1`.
- **B2 DriftWatch (`mensura.drift`)**: Longitudinal window monitoring with KS/Wasserstein/PSI/Welch + Benjamini-Hochberg multiplicity, low-power & incompatible-version gates, alert deduplication, and incident acknowledgement.
- **B3 EvalCI (`mensura.ci`, `infra/github-actions/evalci-reusable.yml`)**: Power-aware paired CI regression gate with deterministic exit codes (`0=PASS`, `10=FAIL_REGRESSION`, `11=INCONCLUSIVE`, `12=INVALID_CONFIG`, `13=INFRA_ERROR`), EvalCI JSON + PR comment artifacts, and reusable GitHub Actions workflow.
- **B4 JudgeLab (`mensura.judges`)**: Randomized pairwise assignment, Cohen's kappa, nominal Krippendorff's alpha, position-bias audit, and strict held-out calibration.
- **B5 BenchmarkGuard (`mensura.integrity`)**: Exact/near duplicate detection, split leakage audit (exact/near/group/time), evidence-tiered contamination checks, and zero-raw-text `BenchmarkIntegrityCard`.
- **B6 HumanReview (`mensura.annotation`)**: Balanced blind annotation workspace (`get_blind_task_view` strips model/gold/peers), idempotent submission, disagreement queue, adjudication, and pseudonymous `ScoreRecord` export.
- **B7 AgentEval (`mensura.agents`)**: Multi-step trajectory evaluation, failure taxonomy, zero-success-safe cost/success, environment-mismatch downgrade, and isolated subprocess sandbox fixture runner.
- **B8 Multimodal (`mensura.multimodal`)**: MIME/size-capped artifact registry with SHA-256 lineage, deterministic corruption transforms, WER, temporal IoU, and missing-modality `FeatureUnavailableError` gates.
- **B9 Efficiency (`mensura.efficiency`)**: Latency quantiles, measured vs. estimated cost, `UNAVAILABLE` energy labeling without hardware counters, and exact quality-cost-latency Pareto frontier.
- **B10 Fairness & Slices (`mensura.slices`)**: Authorized-metadata stratified slice analysis with small-cell suppression (`min_cell_count`) and BH/Bonferroni multiplicity control (descriptive-only disclaimer).
- **B11 & B12 Research Workbench & Reports (`mensura.workbench`)**: Model/benchmark registries, immutable completed `ExperimentRun` with audited amendments, standalone JSON + HTML reproduction bundles, and SHA-256 tamper verification.
- **Extended CLI, FastAPI Service, Multi-View Dashboard & Ops**: All 12 CLI command groups, RBAC-gated REST routes, tabbed browser dashboard, non-root `Dockerfile`, `compose.yaml`, CycloneDX SBOM (`docs/expansion/sbom.json`), ADRs, and upgrade guide.
- **Verification**: `62/62` tests passing across `14` test modules (all `47` baseline tests + `15` expansion/Golden E2E/RBAC/API/CLI tests).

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
