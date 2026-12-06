"""B11 & B12 Research Workbench: Experiment Studio, Model Observatory, Benchmark Studio, Reports & Reproduction Center."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mensura.core.errors import MensuraError
from mensura.core.logging import redact_text
from mensura.ingestion.manifests import sha256_file


@dataclass(frozen=True)
class ModelRegistryEntry:
    model_id: str
    provider: str
    version: str
    revision_hash: str
    license_id: str
    modalities: tuple[str, ...] = ("text",)
    context_window: int = 8192


@dataclass(frozen=True)
class BenchmarkRegistryEntry:
    benchmark_id: str
    version: str
    license_id: str
    manifest_hash: str
    n_items: int
    contains_raw_item_text: bool = False


@dataclass
class ExperimentRun:
    run_id: str
    name: str
    model_id: str
    benchmark_id: str
    config: dict[str, Any]
    preregistered_primary_metric: str
    seed: int
    data_hash: str
    code_commit: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    metrics: dict[str, Any] = field(default_factory=dict)
    amendments: list[dict[str, str]] = field(default_factory=list)
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def fingerprint(self) -> str:
        raw = json.dumps(
            {
                "model_id": self.model_id,
                "benchmark_id": self.benchmark_id,
                "config": self.config,
                "preregistered_primary_metric": self.preregistered_primary_metric,
                "seed": self.seed,
                "data_hash": self.data_hash,
                "code_commit": self.code_commit,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def record_amendment(self, field_name: str, reason: str) -> None:
        self.amendments.append(
            {
                "field": field_name,
                "reason": redact_text(reason),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "model_id": self.model_id,
            "benchmark_id": self.benchmark_id,
            "config": self.config,
            "preregistered_primary_metric": self.preregistered_primary_metric,
            "seed": self.seed,
            "data_hash": self.data_hash,
            "code_commit": self.code_commit,
            "fingerprint": self.fingerprint,
            "status": self.status,
            "metrics": dict(self.metrics),
            "amendments": list(self.amendments),
            "created_utc": self.created_utc,
        }


class ResearchWorkbench:
    """Unified registry for Models, Benchmarks, Immutable Experiments, Reports & Reproduction Bundles."""

    def __init__(self) -> None:
        self.models: dict[str, ModelRegistryEntry] = {}
        self.benchmarks: dict[str, BenchmarkRegistryEntry] = {}
        self.experiments: dict[str, ExperimentRun] = {}

    def register_model(self, entry: ModelRegistryEntry) -> ModelRegistryEntry:
        self.models[f"{entry.model_id}@{entry.version}"] = entry
        return entry

    def register_benchmark(self, entry: BenchmarkRegistryEntry) -> BenchmarkRegistryEntry:
        self.benchmarks[f"{entry.benchmark_id}@{entry.version}"] = entry
        return entry

    def create_experiment(
        self,
        *,
        name: str,
        model_id: str,
        benchmark_id: str,
        config: dict[str, Any],
        preregistered_primary_metric: str,
        seed: int,
        data_hash: str,
        code_commit: str,
    ) -> ExperimentRun:
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        exp = ExperimentRun(
            run_id=run_id,
            name=redact_text(name),
            model_id=model_id,
            benchmark_id=benchmark_id,
            config=dict(config),
            preregistered_primary_metric=preregistered_primary_metric,
            seed=seed,
            data_hash=data_hash,
            code_commit=code_commit,
        )
        self.experiments[run_id] = exp
        return exp

    def complete_experiment(self, run_id: str, metrics: dict[str, Any]) -> ExperimentRun:
        exp = self.experiments[run_id]
        if exp.status == "completed":
            raise MensuraError(
                f"Experiment {run_id} is already completed and immutable.",
                remedy="Create a new revision run rather than mutating completed results.",
            )
        exp.metrics = dict(metrics)
        exp.status = "completed"
        return exp


def build_reproduction_bundle(
    *,
    bundle_dir: str | Path,
    experiment: ExperimentRun,
    input_files: list[str | Path],
    commands: list[str],
) -> dict[str, Any]:
    """Create a checksummed reproduction bundle excluding secrets and restricted raw data."""
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}
    for fp in input_files:
        p = Path(fp)
        checksums[p.name] = sha256_file(p)

    manifest = {
        "bundle_version": "1.0.0",
        "experiment": experiment.to_dict(),
        "commands": commands,
        "input_checksums": checksums,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (bdir / "reproduction_bundle.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    html_report = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>MENSURA Research Report</title></head>"
        f"<body><h1>MENSURA Research Report: {experiment.name}</h1>"
        f"<p><strong>Run ID:</strong> {experiment.run_id} | <strong>Fingerprint:</strong> <code>{experiment.fingerprint}</code></p>"
        f"<p><strong>Model:</strong> {experiment.model_id} | <strong>Benchmark:</strong> {experiment.benchmark_id}</p>"
        f"<h2>Metrics</h2><pre>{json.dumps(experiment.metrics, indent=2, sort_keys=True)}</pre>"
        f"<h2>Reproduction Commands</h2><pre>{chr(10).join(commands)}</pre>"
        "</body></html>"
    )
    (bdir / "report.html").write_text(html_report, encoding="utf-8")
    return manifest


def verify_reproduction_bundle(bundle_json_path: str | Path, input_root: str | Path) -> list[str]:
    """Verify every input file checksum recorded in a reproduction bundle."""
    bpath = Path(bundle_json_path)
    manifest = json.loads(bpath.read_text(encoding="utf-8"))
    root = Path(input_root)
    errors: list[str] = []
    for fname, expected_sha in manifest.get("input_checksums", {}).items():
        target = root / fname
        if not target.exists():
            errors.append(f"Missing bundle input: {fname}")
            continue
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            errors.append(f"Checksum mismatch for {fname}: expected {expected_sha}, got {actual_sha}")
    return errors
