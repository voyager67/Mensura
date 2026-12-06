"""MENSURA Command-Line Interface (Click)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from mensura import __version__
from mensura.allocation import (
    AllocationBounds,
    EvaluationCostModel,
    optimize_allocation_for_mde,
)
from mensura.comparison import compare_systems_paired
from mensura.core.errors import MensuraError
from mensura.core.registry import EvidenceStatus
from mensura.design import diagnose_design
from mensura.estimators import (
    fit_balanced_mom,
    fit_binary_glmm,
    fit_crossed_reml,
    is_bayesian_backend_available,
)
from mensura.ingestion import read_jsonl, read_parquet
from mensura.power import summarize_power
from mensura.reporting import EvalCard, plot_rho_sensitivity, plot_variance_decomposition
from mensura.schema import ScoreRecord


def _load_records(path: str) -> list[ScoreRecord]:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return read_parquet(p)
    return read_jsonl(p)


def _handle_error(exc: MensuraError) -> None:
    click.echo(exc.format_user_message(), err=True)
    sys.exit(exc.exit_code)


@click.group()
@click.version_option(version=__version__, prog_name="mensura")
def cli() -> None:
    """MENSURA: Measurement-theoretic evaluation infrastructure CLI."""


@cli.command()
def status() -> None:
    """Print evidence maturity labels for all MENSURA backends and subsystems."""
    table = {
        "schema_v1_and_io": EvidenceStatus.STABLE.value,
        "adapters_lm_eval_inspect_olmes_generic": EvidenceStatus.STABLE.value,
        "design_identifiability_diagnostics": EvidenceStatus.STABLE.value,
        "estimator_balanced_mom": EvidenceStatus.STABLE.value,
        "estimator_crossed_reml": EvidenceStatus.STABLE.value,
        "estimator_parametric_bootstrap_gaussian": EvidenceStatus.STABLE.value,
        "estimator_binary_glmm_laplace": EvidenceStatus.EXPERIMENTAL.value,
        "estimator_ordinal_clmm": EvidenceStatus.UNAVAILABLE.value,
        "estimator_numpyro_nuts_svi": (
            EvidenceStatus.EXPERIMENTAL.value
            if is_bayesian_backend_available()
            else EvidenceStatus.UNAVAILABLE.value
        ),
        "comparison_power_mde_p_correct_sign": EvidenceStatus.STABLE.value,
        "allocation_classical_dstudy_integer": EvidenceStatus.STABLE.value,
        "ppi_overlap_covariance": EvidenceStatus.STABLE.value,
        "sequential_independent_block_cs": EvidenceStatus.STABLE.value,
        "reporting_evalcard": EvidenceStatus.STABLE.value,
    }
    click.echo(json.dumps(table, indent=2, sort_keys=True))


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
def diagnose(input_path: str) -> None:
    """Run M3 design identifiability and structural-floor diagnostics."""
    try:
        recs = _load_records(input_path)
        _, report = diagnose_design(recs)
        click.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--backend", type=click.Choice(["reml", "mom", "glmm"]), default="reml")
@click.option("--components", type=str, default=None, help="Comma-separated variance components.")
def estimate(input_path: str, backend: str, components: str | None) -> None:
    """Run M3 gate + M4 variance-component estimation."""
    try:
        recs = _load_records(input_path)
        comp_list = [c.strip() for c in components.split(",") if c.strip()] if components else None
        if backend == "mom":
            res = fit_balanced_mom(recs, components=comp_list)
        elif backend == "reml":
            res = fit_crossed_reml(recs, components=comp_list)
        else:
            res = fit_binary_glmm(recs, components=comp_list)
        click.echo(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--system-a", required=True, type=str)
@click.option("--system-b", required=True, type=str)
@click.option("--backend", type=click.Choice(["reml", "mom"]), default="reml")
@click.option("--components", type=str, default=None)
@click.option("--output-dir", type=click.Path(), default=None)
def compare(
    input_path: str,
    system_a: str,
    system_b: str,
    backend: str,
    components: str | None,
    output_dir: str | None,
) -> None:
    """Run M3 -> M4 -> M5 paired comparison and optionally write an EvalCard."""
    try:
        recs = _load_records(input_path)
        comp_list = [c.strip() for c in components.split(",") if c.strip()] if components else None
        fit = (
            fit_balanced_mom(recs, components=comp_list)
            if backend == "mom"
            else fit_crossed_reml(recs, components=comp_list)
        )
        comp = compare_systems_paired(fit, system_a, system_b)
        pw = summarize_power(comp.se_rho0, delta=comp.delta_hat)
        card = EvalCard(
            title=f"{system_a} vs {system_b}",
            benchmark_id=recs[0].benchmark_id,
            metric_name=recs[0].metric_name,
            design_report=fit.design_report,
            estimation=fit,
            comparison=comp,
            power=pw,
        )
        if output_dir is not None:
            out = Path(output_dir)
            card.write_json(out / "evalcard.json")
            card.write_markdown(out / "evalcard.md")
            plot_variance_decomposition(fit, out / "variance_decomposition.png")
            plot_rho_sensitivity(comp, out / "rho_sensitivity.png")
        click.echo(json.dumps(card.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--target-mde", required=True, type=float)
@click.option("--cost-gen", default=0.05, type=float)
@click.option("--cost-judge", default=0.02, type=float)
@click.option("--max-items", default=100, type=int)
@click.option("--max-judges", default=4, type=int)
@click.option("--components", type=str, default=None)
def allocate(
    input_path: str,
    target_mde: float,
    cost_gen: float,
    cost_judge: float,
    max_items: int,
    max_judges: int,
    components: str | None,
) -> None:
    """Run M3 -> M4 -> M6 classical bounded integer D-study allocation."""
    try:
        recs = _load_records(input_path)
        comp_list = [c.strip() for c in components.split(",") if c.strip()] if components else None
        fit = fit_crossed_reml(recs, components=comp_list)
        cost = EvaluationCostModel(cost_per_generation=cost_gen, cost_per_judge_call=cost_judge)
        bounds = AllocationBounds(min_i=10, max_i=max_items, step_i=10, max_t=1, max_r=3, max_j=max_judges)
        alloc = optimize_allocation_for_mde(fit, cost, target_mde=target_mde, bounds=bounds)
        click.echo(json.dumps(alloc.to_dict(), indent=2, sort_keys=True))
    except MensuraError as exc:
        _handle_error(exc)



@cli.command()
@click.option("--host", default="127.0.0.1", type=str, help="Bind host (default localhost).")
@click.option("--port", default=8000, type=int, help="Bind port.")
def serve(host: str, port: int) -> None:
    """Launch the MENSURA FastAPI service and browser research dashboard."""
    try:
        import uvicorn
    except ImportError:
        click.echo('Install API extras first: pip install "mensura[api]"', err=True)
        sys.exit(7)
    from mensura.api.service import create_app

    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    cli()
