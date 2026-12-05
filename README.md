# MENSURA

**Measurement-theoretic evaluation infrastructure for crossed-facet ML benchmark analysis.**

MENSURA is an open-source research-infrastructure platform that normalizes evaluation logs across harnesses (`lm-evaluation-harness`, `inspect_ai`, `OLMES`, generic JSONL/Parquet), diagnoses per-component statistical identifiability before estimation, fits validated crossed random-effects models, performs paired system comparisons with correlation sensitivity and exact power/MDE/`P_correct_sign`, runs attributed classical D-study allocation and PPI overlap-covariance analysis, and emits auditable EvalCards.

> **Scope & Attribution Notice:** MENSURA is research infrastructure, **not** a novel statistical-methods paper. It implements established Generalizability Theory, mixed-effects modelling, classical D-study allocation (Woodward & Joe 1973; Sanders et al. 1989–1992; Marcoulides 1993–1995), Prediction-Powered Inference (Angelopoulos et al. 2023), and time-uniform confidence sequences (Howard et al. 2021) with explicit identifiability gates and provenance.

## Feature Maturity & Explicit Limitations (v0.1.0-rc)

| Subsystem / Backend | Evidence Status | Notes |
|---|---|---|
| Canonical Schema v1 (`y[s,i,t,r,j]`), Parquet/JSONL IO, SHA-256 Manifests | `STABLE` | Strict validation (`extra="forbid"`); missing facets preserved as `None`. |
| Upstream Adapters (`lm-eval`, `inspect_ai`, `olmes`, `generic`) | `STABLE` | Preserves pre-reducer per-sample/epoch/scorer records with lossy-source disclosures. |
| M3 Design Identifiability & Exact REML Gram-Rank Diagnostics | `STABLE` | Blocks confounded/unidentified components from reaching any estimator. |
| Balanced ANOVA / EMS Method of Moments (`fit_balanced_mom`) | `STABLE` | Exact 5D orthogonal Kronecker EMS matrix; rejects unbalanced designs. |
| Continuous Crossed REML (`fit_crossed_reml`) | `STABLE` (CPU-verified) | Exact profiled REML with analytical gradients; matches balanced MoM and passes 20-seed recovery. External R `lme4::lmer()` cross-check script included (`scripts/r_validation/validate_against_lme4.R`). |
| Parametric Bootstrap (`run_parametric_bootstrap`, Gaussian) | `STABLE` | Simulates from exact fitted model; withholds intervals when convergence < threshold. |
| Binary Crossed GLMM Laplace (`fit_binary_glmm`) | `EXPERIMENTAL` | Logit-link Laplace + Gauss-Hermite marginalization (no $\pi^2/3$ outcome residual). Blocked from default downstream gates pending external R `lme4::glmer()` cross-check. |
| **Ordinal CLMM** | **`UNAVAILABLE`** | **Ordinal variance-component estimation and MDE are unavailable in v0.1.0.** Ordinal records are ingested and reported, but variance estimation and MDE are safely blocked. |
| NumPyro NUTS / SVI (`fit_bayesian_numpyro`) | `UNAVAILABLE` / `EXPERIMENTAL` | Optional dependency (`pip install "mensura[bayesian]"`). Blocked from downstream gates until reduced-model SBC passes. |
| Paired Comparisons, Power, Exact/Approx MDE, `P_correct_sign` | `STABLE` | Reports cross-system correlation sensitivity ($\rho$ grid); never silently assumes $\rho=0$. |
| Classical D-Study & Exact Bounded Integer Allocation | `STABLE` | Reports global optimality gap (`0.0`) and structural variance floor infeasibility. |
| PPI with Exact Overlap Covariance & Sequential Block CS | `STABLE` | Includes exact subset-overlap covariance; sequential CS gated by explicit independence checklist. |
| EvalCard JSON / Markdown / Plots & CLI | `STABLE` | Redacts API keys and absolute local filesystem paths. |

## CPU Quick-Start

No GPU or gated datasets are required:

```bash
# Run full test suite (unittest or pytest)
make test

# Run deterministic CPU quick reproduction (generates synthetic fixture, manifest, EvalCard & plots)
make reproduce-quick

# Run truthful release verification
make verify-release
```

### CLI Usage

```bash
PYTHONPATH=src python3 -m mensura.cli.main status
PYTHONPATH=src python3 -m mensura.cli.main diagnose repro_quick_output/synth_crossed_v1.parquet
PYTHONPATH=src python3 -m mensura.cli.main compare repro_quick_output/synth_crossed_v1.parquet \
  --system-a model_1 --system-b model_0 --backend reml --components i,si,st,sj,run,e --output-dir out/
```

## License

Code is licensed under **Apache-2.0** (see `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md`). External benchmark datasets and model outputs carry separate licenses; MENSURA does not redistribute MMLU, GSM8K, or AI2 ARC item text.
