# MENSURA Quickstart Tutorial (CPU)

## 1. Load & Normalize Evaluation Logs
```python
from mensura.adapters import load_inspect_log, load_lm_eval_samples, load_olmes_predictions
from mensura.ingestion import write_parquet, read_parquet

records = load_inspect_log("path/to/inspect_run.eval")
write_parquet(records, "normalized_scores.parquet")
```
Missing facets (`template_id`, `run_id`, `judge_id`) are preserved as `None` and recorded in `lossy_source_flags`.

## 2. Diagnose Identifiability (M3 Hard Gate)
```python
from mensura.design import diagnose_design

structure, report = diagnose_design(records)
print("Estimable:", report.estimable_components)
print("Blocked:", report.blocked_components)
print("Structural floors:", report.structural_floors)
```

## 3. Estimate Variance Components (M4)
```python
from mensura.estimators import fit_crossed_reml, fit_balanced_mom, run_parametric_bootstrap

fit = fit_crossed_reml(records, components=["i", "si", "run", "e"])
boot = run_parametric_bootstrap(records, fit, n_replicates=100, seed=42)
```
Note: Ordinal records raise `FeatureUnavailableError` (`UNAVAILABLE` in v0.1.0). Binary GLMM (`fit_binary_glmm`) is `EXPERIMENTAL` pending external R `lme4::glmer()` cross-check.

## 4. Paired Comparison, Power, MDE & Allocation (M5–M6)
```python
from mensura.comparison import compare_systems_paired
from mensura.power import summarize_power
from mensura.allocation import EvaluationCostModel, AllocationBounds, optimize_allocation_for_mde
from mensura.reporting import EvalCard

comp = compare_systems_paired(fit, "model_1", "model_0")
pw = summarize_power(comp.se_rho0, delta=comp.delta_hat)
alloc = optimize_allocation_for_mde(
    fit,
    EvaluationCostModel(cost_per_generation=0.04, cost_per_judge_call=0.01),
    target_mde=0.40,
    bounds=AllocationBounds(min_i=20, max_i=200, step_i=20, max_t=2, max_r=3, max_j=4),
)

card = EvalCard(
    title="Model 1 vs Model 0",
    benchmark_id="my_bench",
    metric_name="rubric_score",
    design_report=fit.design_report,
    estimation=fit,
    comparison=comp,
    power=pw,
    allocation=alloc,
)
card.write_markdown("evalcard.md")
card.write_json("evalcard.json")
```
