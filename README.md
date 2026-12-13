# MENSURA

**Measurement-theoretic AI/ML evaluation & research-infrastructure platform (`v0.2.0`).**

[![Release](https://img.shields.io/badge/release-v0.2.0-blue.svg)](https://github.com/voyager67/Mensura/releases/tag/v0.2.0)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-66%2F66%20passing-brightgreen.svg)](docs/release_audit/lint_typecheck_report.json)
[![R lme4](https://img.shields.io/badge/R%20lme4-cross--validated-brightgreen.svg)](docs/release_audit/r_lme4_validation.json)
[![NumPyro SBC](https://img.shields.io/badge/NumPyro%20SBC%2FPPC-verified-brightgreen.svg)](docs/release_audit/numpyro_sbc_validation.json)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg)](compose.yaml)

Most LLM and ML leaderboards report a single mean score and ignore where evaluation noise actually comes from—prompt phrasing, decoding seeds, benchmark items, or LLM-as-a-judge bias. **MENSURA** treats AI evaluation as **measurement science**: it enforces exact mathematical identifiability before fitting crossed mixed-effects models, decomposes score variance across every evaluation facet, optimizes evaluation budgets via D-study integer allocation, and ships a complete 12-module evaluation operations platform with durable SQLite storage, Bearer-token RBAC, CLI, REST API, and a 9-tab browser dashboard.

## What MENSURA is built to solve

Most LLM and ML leaderboards compare models with a single average score—like 78.2% vs. 76.9%—and ignore where the noise came from: prompt wording, random decoding seeds, benchmark item selection, or LLM-as-a-judge bias.

I built MENSURA, a Python evaluation platform that applies crossed mixed-effects models and Generalizability Theory to decompose score variance across every facet, checks mathematical identifiability before fitting, optimizes evaluation budgets via integer D-study allocation, and wraps that statistical core in a full 12-module eval-ops platform with a FastAPI/Docker dashboard, CI regression gates, and durable SQLite persistence.

<!-- Optional: save your dashboard screenshot as docs/assets/dashboard_preview.png and uncomment the line below -->
<!-- ![MENSURA 9-Tab Research Dashboard](docs/assets/dashboard_preview.png) -->

## Why MENSURA?

- **No silent statistical garbage:** Before fitting any variance-component model, MENSURA computes the exact projected Frobenius Gram matrix (`P Z_k Z_k^T P`) to detect confounded facets (e.g., single judge or single prompt template) and blocks unidentifiable estimates up front.
- **Externally cross-validated math:** Crossed REML and Binary GLMM Laplace are cross-validated against R `lme4::lmer()` / `lme4::glmer()`, and the Bayesian NumPyro NUTS & SVI backends pass 30-replicate Simulation-Based Calibration (SBC) and Posterior Predictive Checks (PPC).
- **Research core + production eval ops in one repo:** Goes beyond notebook scripts with EvalCI regression gates, LLM-judge bias auditing, contamination/leakage guards, blinded human review workspaces, agent trajectory evaluation, multimodal metrics, cost/latency Pareto frontiers, and tamper-evident reproduction bundles.

## Verified Release Evidence (`v0.2.0`)

All **8 of 8** internal and external release gates pass under `python scripts/verify_release.py --final-release`:

| Validation Gate | Environment / Method | Measured Result | Status |
|---|---|---|---|
| **Core & Platform Test Suite** | 14 modules (`pytest` + `unittest`), Python 3.12.10, Pydantic 2.14.4 | **66 / 66 passed** (incl. 19 Golden E2E, RBAC & SQLite restart tests) | `PASSED` |
| **Static Lint & Type Safety** | `ruff check` + `mypy src/mensura` (`disallow_untyped_defs=true`) | **0 ruff errors**, **0 mypy errors** across 85 source files | `PASSED` |
| **R `lme4::lmer()` (Balanced)** | 20 seeds, 8 crossed variance components, R 4.6.2 / `lme4 2.1-0` | max $\|\Delta\hat\sigma^2\| = 3.57 \times 10^{-4}$ (tol $10^{-3}$) | `PASSED` |
| **R `lme4::lmer()` (Unbalanced)** | 5 seeds, 6 crossed components with missingness, R 4.6.2 | max $\|\Delta\hat\sigma^2\| = 5.55 \times 10^{-5}$ (tol $10^{-3}$) | `PASSED` |
| **R `lme4::glmer()` (Binary GLMM)** | 5 seeds, 4 crossed binary components, R 4.6.2 / `lme4 2.1-0` | max $\|\Delta\hat\sigma^2\| = 3.03 \times 10^{-4}$ (tol $5 \times 10^{-2}$) | `PASSED` |
| **NumPyro NUTS & SVI SBC + PPC** | 30 SBC replicates, JAX 0.12.1 / NumPyro 0.22.0 | NUTS KS $p=0.922$, SVI KS $p=0.140$, $\hat R_{\max}=1.023$, $\text{ESS}_{\min}=127.4$, **0 divergences**, PPC $p=0.500 / 0.509$ | `PASSED` |

> **Scientific Honesty & Scope:** MENSURA is research infrastructure, **not** a novel statistical-methods paper. It implements established Generalizability Theory, crossed mixed-effects models, classical D-study allocation (Woodward & Joe 1973; Sanders et al. 1989–1992; Marcoulides 1993–1995), Prediction-Powered Inference (Angelopoulos et al. 2023), and time-uniform confidence sequences (Howard et al. 2021). **Ordinal CLMM** is intentionally kept `UNAVAILABLE` (`FeatureUnavailableError` / HTTP 501), and untrusted arbitrary code execution in AgentEval raises `FeatureUnavailableError` unless isolated externally.

## Platform Architecture

### Statistical Measurement Core (M1–M8)
- **Ingestion & Schema (`mensura.schema`, `mensura.ingestion`, `mensura.adapters`):** Canonical `ScoreRecord v1` (`y[s,i,t,r,j]`), Parquet/JSONL IO, SHA-256 tamper-evident manifests, zip-slip/bomb guards, and native adapters for `lm-eval`, `inspect_ai`, `olmes`, and generic tabular logs.
- **Identifiability Gate (`mensura.design`):** Exact sparse incidence matrices, projected Gram-rank analysis, confounding detection, and design repair guidance.
- **Estimators (`mensura.estimators`):** Balanced MoM, Crossed REML with verified analytical gradients, Binary Crossed GLMM Laplace (separate logit & 21-point Gauss–Hermite marginal scales), Gaussian Parametric Bootstrap, and optional NumPyro NUTS (`target_accept_prob=0.95`) / full-rank `AutoMultivariateNormal` SVI (`ClippedAdam`).
- **Inference, Power & Allocation (`mensura.comparison`, `mensura.power`, `mensura.allocation`, `mensura.ppi`, `mensura.sequential`):** Paired contrasts with $\rho$-sensitivity curves, exact power / MDE / $P(\text{correct sign})$, certified convex-GP dual lower bound + bounded integer D-study optimizer, PPI overlap covariance, and sequential block confidence sequences.
- **Auditable Reporting (`mensura.reporting`):** Secret- and path-redacted EvalCard JSON/Markdown reports and matplotlib visualizations.

### Evaluation Operations Expansion (B1–B12) & Platform Foundation
| Module | Capability |
|---|---|
| **Platform Core (`mensura.platform`)** | Durable SQLite v3 WAL store (PostgreSQL-compatible ANSI DDL, reversible migrations), server-validated Bearer-token RBAC (`production` fail-closed + `local_dev` separation), immutable audit log, idempotent `JobManager`, `PluginRegistry`. |
| **B1 Trace Intelligence** | OpenTelemetry & MLflow span ingestion and hierarchical trace tree reconstruction. |
| **B2 DriftWatch & B3 EvalCI** | PSI / KS / BH-FDR drift monitoring and deterministic CI/CD regression gate (+ reusable GitHub Actions workflow). |
| **B4 JudgeLab & B5 BenchmarkGuard** | LLM-judge position-bias estimation, Cohen's $\kappa$, gold calibration, contamination & split-leakage audits. |
| **B6 HumanReview** | Blinded annotation workspaces, overlap assignment, adjudication records, and export. |
| **B7 AgentEval & B8 Multimodal** | Multi-step trajectory scoring + resource-limited trusted fixture runner; WER, temporal IoU, cross-modal consistency. |
| **B9 Efficiency & B10 Fairness Slices** | Cost/latency Pareto frontiers and subgroup slice disparity analysis with multiple-testing correction. |
| **B11 Workbench & B12 Reports** | Immutable experiment runs (HTTP 409 on mutation after completion) and tamper-evident HTML/JSON reproduction bundles. |

## Quick Start

### Option 1: Docker (Fastest — Launches API + 9-Tab Dashboard)
```bash
docker compose up --build -d
```
Open **`http://localhost:8000`** for the interactive 9-tab dashboard (or `http://localhost:8000/api/health` for the health endpoint).

### Option 2: Local Python Install
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -e ".[api]"          # Core + FastAPI dashboard
pip install -e ".[bayesian]"     # Optional: JAX + NumPyro NUTS/SVI
pip install -e ".[dev]"          # Optional: pytest, ruff, mypy, hypothesis

# Launch durable local server & dashboard
MENSURA_DB_PATH=./mensura.sqlite3 mensura serve --host 127.0.0.1 --port 8000
```

### Option 3: CLI & Verification Commands
```bash
mensura status                                      # Inspect module maturity & backend status
python scripts/reproduce_quick.py                   # Deterministic CPU end-to-end reproduction
python scripts/verify_release.py --final-release    # Run full 8-gate release verifier
pytest                                              # Run all 66 tests across 14 modules
```

## Security & Authentication Modes

- **No header spoofing:** Caller-supplied role headers (e.g., `X-Mensura-Role`) are never trusted.
- **Local Dev Mode (`MENSURA_MODE=local_dev`, default):** Unauthenticated local exploration uses non-admin `researcher` privileges; admin/owner routes (`POST /api/workspaces`, `GET /api/audit`, `DELETE /api/datasets/{id}`) still require a valid server-configured Bearer token.
- **Production Mode (`MENSURA_MODE=production`):** Fails closed (`HTTP 401`) unless `MENSURA_AUTH_TOKENS_JSON` is configured and every request presents a valid `Authorization: Bearer <token>` header validated via constant-time `hmac.compare_digest`.

## License

Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). MENSURA does not redistribute third-party benchmark item text.
