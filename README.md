# MENSURA

**Measurement-theoretic AI/ML evaluation & research-infrastructure platform (`v0.2.0rc2`).**

MENSURA combines a rigorous crossed-facet statistical measurement engine (historical `v0.1.0rc1` baseline, Milestones M1–M8) with an integrated 12-module evaluation platform expansion (`v0.2.0rc1` / `v0.2.0rc2`, Groups B1–B12), durable SQLite persistence (PostgreSQL-compatible schema), server-side Bearer token RBAC, extended CLI, FastAPI service, and a 9-tab browser research dashboard.

> **Scope & Attribution Notice:** MENSURA is research infrastructure, **not** a novel statistical-methods paper. It implements established Generalizability Theory, crossed mixed-effects modelling, classical D-study allocation (Woodward & Joe 1973; Sanders et al. 1989–1992; Marcoulides 1993–1995), Prediction-Powered Inference (Angelopoulos et al. 2023), and time-uniform confidence sequences (Howard et al. 2021) with explicit identifiability gates and provenance.

## Version History & Release Lineage

- **Historical `v0.1.0rc1` Baseline (M1–M8)**: Canonical `ScoreRecord v1`, 4 upstream harness adapters, M3 rank/identifiability diagnostics, balanced MoM, crossed REML with verified analytical gradients, paired comparisons & $\rho$-sensitivity, exact power/MDE/`P_correct_sign`, certified convex-GP dual lower bound + bounded integer D-study allocation, PPI overlap covariance, sequential CS, EvalCards, CLI, and baseline FastAPI service.
- **`v0.2.0rc1` -> `v0.2.0rc2` Expansion & Internal Closure (B1–B12 + Security/Persistence Hardening)**:
  - Added Shared Platform Foundation (`mensura.platform`: durable SQLite v3 migrations, server-validated Bearer token `TokenAuthProvider`, RBAC audit log, idempotent `JobManager`, `PluginRegistry`).
  - Added all 12 expansion subsystems (B1 Trace Intelligence, B2 DriftWatch, B3 EvalCI + GitHub Actions reusable workflow, B4 JudgeLab, B5 BenchmarkGuard, B6 HumanReview, B7 AgentEval with honest trusted-fixture rlimit runner, B8 Multimodal, B9 Efficiency/Pareto, B10 Fairness Slices, B11 Experiment Studio, B12 Reproduction Reports).
  - Hardened authentication (`X-Mensura-Role` spoofing eliminated; production mode fails closed when unconfigured), durable SQLite persistence across restarts, full 9-tab browser dashboard, and 5-state release verification.

## Feature Maturity & Explicit Limitations (`v0.2.0rc2`)

| Subsystem / Backend | Evidence Status | Notes |
|---|---|---|
| Core M1–M3: Schema v1 (`y[s,i,t,r,j]`), Parquet/JSONL, Adapters (`lm-eval`, `inspect_ai`, `olmes`, generic), M3 Gram-Rank Gate | `STABLE` | Strict validation (`extra="forbid"`), zip-slip/bomb guards, missing facets preserved as `None`. |
| Core M4: Balanced MoM (`fit_balanced_mom`), Crossed REML (`fit_crossed_reml`), Gaussian Parametric Bootstrap | `STABLE` (Internal CPU verified; R `lme4` pending) | Exact profiled REML with verified production gradients; external `R lme4::lmer()` cross-check pending on R host. |
| Core M4: Binary Crossed GLMM Laplace (`fit_binary_glmm`) | `EXPERIMENTAL` | Separate latent logit & 21-pt Gauss-Hermite marginal scales. Blocked from default downstream gates pending external `R lme4::glmer()` cross-check. |
| Core M4: **Ordinal CLMM** | **`UNAVAILABLE`** | Safely blocked (`FeatureUnavailableError` / HTTP 501). |
| Core M4: NumPyro NUTS / SVI (`fit_bayesian_numpyro`) | `UNAVAILABLE` / `EXPERIMENTAL` | Optional (`pip install "mensura[bayesian]"`). Blocked pending external NUTS/SVI SBC & PPC validation. |
| Core M5–M7: Paired Comparisons, Power/MDE/`P_correct_sign`, Certified D-Study Integer Allocation, PPI, Sequential CS, EvalCards | `STABLE` | Verified against Monte Carlo & convex-GP weak-duality certificates. |
| Platform & B1–B12 Expansion Modules | `STABLE` (Internal E2E verified) | Durable SQLite v3 persistence, Bearer token RBAC, honest trusted-fixture AgentEval runner (`allow_untrusted_code=True` raises `FeatureUnavailableError`), full CLI/API/dashboard. |

## Quick-Start (CPU, No GPU Required)

```bash
# Run full internal test suite (66 tests across 14 modules)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Run deterministic CPU quick reproduction
PYTHONPATH=src python3 scripts/reproduce_quick.py --output-dir repro_quick_output

# Run internal RC verifier (does NOT certify external statistical validation)
PYTHONPATH=src python3 scripts/verify_release.py --core

# Launch FastAPI service & 9-tab research dashboard
MENSURA_DB_PATH=./mensura.sqlite3 mensura serve --host 127.0.0.1 --port 8000
```

### Authentication Modes
- **Local Developer Mode** (`MENSURA_MODE=local_dev`, default): Unauthenticated local exploration uses non-admin `researcher` role when no tokens are configured; admin/owner routes (`POST /api/workspaces`, `GET /api/audit`, `DELETE /api/datasets/{id}`) require a configured server-side Bearer token. Caller-supplied `X-Mensura-Role` headers are never trusted.
- **Production Mode** (`MENSURA_MODE=production`): Fails closed (`HTTP 401`) unless `MENSURA_AUTH_TOKENS_JSON` (or a `TokenAuthProvider`) is configured and a valid `Authorization: Bearer <token>` header is presented.

## External Validation Handoff

Before tagging a final stable release, follow the step-by-step owner checklist in [`docs/release_audit/EXTERNAL_VALIDATION_HANDOFF.md`](docs/release_audit/EXTERNAL_VALIDATION_HANDOFF.md) to execute Ruff/Mypy/Pydantic 2.x, R `lme4`, NumPyro SBC/PPC, Docker, and optional real-data H-R1/H-R2 audits.

## License

Code is licensed under **Apache-2.0** (see `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md`). MENSURA does not redistribute third-party benchmark item text.
