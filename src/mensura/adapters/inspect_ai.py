"""Adapter for UKGovernmentBEIS/inspect_ai EvalLog (.json and .eval zip) files.

Pinned upstream reference from M0: UKGovernmentBEIS/inspect_ai @ 987f9fa (v0.3.295, MIT).
Reads pre-reducer `samples` (preserving `epoch` as `run_id` and each scorer key in
`sample.scores` as `judge_id`) rather than collapsed post-reducer summary metrics.
Enforces archive path-traversal and uncompressed-size limits when reading `.eval` archives.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from mensura.core.errors import AdapterError
from mensura.schema.records import OutcomeType, ScoreRecord

INSPECT_PINNED_COMMIT = "987f9fa"
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MiB zip-bomb guard


def _parse_inspect_value(value: Any) -> tuple[float, OutcomeType]:
    if isinstance(value, bool):
        return (1.0 if value else 0.0), OutcomeType.BINARY
    if isinstance(value, str):
        upper = value.strip().upper()
        if upper == "C":
            return 1.0, OutcomeType.BINARY
        if upper == "I":
            return 0.0, OutcomeType.BINARY
        if upper == "P":
            return 0.5, OutcomeType.CONTINUOUS
        raise AdapterError(
            f"Unsupported Inspect categorical score value {value!r}.",
            remedy="Map custom Inspect string scores to numeric values before ingestion.",
        )
    if isinstance(value, (int, float)):
        fval = float(value)
        otype = OutcomeType.BINARY if fval in (0.0, 1.0) else OutcomeType.CONTINUOUS
        return fval, otype
    raise AdapterError(
        f"Unsupported Inspect score value type: {type(value).__name__}.",
        remedy="Ensure Inspect sample scores contain scalar values.",
    )


def _validate_zip_member_safe(info: zipfile.ZipInfo, running_total: int) -> int:
    """Reject archive path traversal (zip-slip) and oversized uncompressed entries."""
    member_path = PurePosixPath(info.filename)
    if member_path.is_absolute() or ".." in member_path.parts or "\\" in info.filename:
        raise AdapterError(
            f"Unsafe archive member path rejected: {info.filename!r}.",
            remedy="Inspect .eval archives must only contain safe relative paths without '..'.",
        )
    new_total = running_total + int(info.file_size)
    if new_total > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        raise AdapterError(
            f"Archive uncompressed size exceeds safety cap ({MAX_ARCHIVE_UNCOMPRESSED_BYTES} bytes).",
            remedy="Split oversized Inspect archives before ingestion.",
        )
    return new_total


def _load_inspect_payload(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if path.suffix == ".eval" or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            total_bytes = 0
            for info in zf.infolist():
                total_bytes = _validate_zip_member_safe(info, total_bytes)
            names = zf.namelist()
            header: dict[str, Any] = {}
            if "header.json" in names:
                header = json.loads(zf.read("header.json").decode("utf-8"))
            sample_files = sorted(
                n for n in names if n.startswith("samples/") and n.endswith(".json")
            )
            samples = [json.loads(zf.read(sf).decode("utf-8")) for sf in sample_files]
            return header, samples
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AdapterError(
            f"Inspect log {path.name} must be a JSON object.",
            remedy="Pass a valid Inspect EvalLog .json or .eval archive.",
        )
    return raw, list(raw.get("samples") or [])


def load_inspect_log(
    path: str | Path,
    *,
    system_id: str | None = None,
    benchmark_id: str | None = None,
    scorer_name: str | None = None,
    template_id: str | None = None,
    outcome_type: OutcomeType | None = None,
) -> list[ScoreRecord]:
    """Ingest pre-reducer per-sample, per-epoch, per-scorer Inspect AI logs."""
    p = Path(path)
    if not p.exists():
        raise AdapterError(
            f"Inspect log file not found: {p.name}",
            remedy="Provide an existing Inspect .json or .eval log file.",
        )
    header, samples = _load_inspect_payload(p)
    eval_meta = header.get("eval") or {}
    resolved_system = system_id or eval_meta.get("model")
    resolved_benchmark = benchmark_id or eval_meta.get("task")
    if not resolved_system or not resolved_benchmark:
        raise AdapterError(
            "Inspect log missing `eval.model` or `eval.task` and no override provided.",
            remedy="Pass explicit `system_id` and `benchmark_id` arguments.",
        )
    if not samples:
        raise AdapterError(
            f"Inspect log {p.name} contains no pre-reducer `samples`.",
            remedy="Ensure the Inspect log was saved with full samples, not header-only reductions.",
        )

    records: list[ScoreRecord] = []
    for sample in samples:
        item_id = sample.get("id")
        if item_id is None:
            raise AdapterError(
                f"Inspect sample missing `id` in {p.name}.",
                remedy="Verify the Inspect EvalLog contains valid EvalSample entries.",
            )
        epoch = sample.get("epoch")
        run_id = f"epoch_{epoch}" if epoch is not None else None
        sample_meta = sample.get("metadata") or {}
        resolved_template = template_id or sample_meta.get("template_id")

        scores_map: dict[str, Any] = sample.get("scores") or {}
        if not scores_map:
            continue

        for sc_name, sc_obj in scores_map.items():
            if scorer_name is not None and sc_name != scorer_name:
                continue
            raw_val = sc_obj.get("value") if isinstance(sc_obj, dict) else sc_obj
            val, inferred_otype = _parse_inspect_value(raw_val)
            lossy_flags: list[str] = []
            if resolved_template is None:
                lossy_flags.append("inspect_missing_template_id")
            if run_id is None:
                lossy_flags.append("inspect_missing_epoch_run_id")

            records.append(
                ScoreRecord(
                    benchmark_id=str(resolved_benchmark),
                    metric_name=str(sc_name),
                    system_id=str(resolved_system),
                    item_id=str(item_id),
                    template_id=str(resolved_template) if resolved_template is not None else None,
                    run_id=run_id,
                    judge_id=str(sc_name),
                    score=val,
                    outcome_type=outcome_type or inferred_otype,
                    source_harness=f"inspect_ai@{INSPECT_PINNED_COMMIT}",
                    source_record_id=f"sample:{item_id}:epoch:{epoch}:scorer:{sc_name}",
                    lossy_source_flags=lossy_flags,
                    metadata={"epoch": epoch} if epoch is not None else {},
                )
            )

    if not records:
        raise AdapterError(
            f"No matching scorer records extracted from Inspect log {p.name}.",
            remedy="Check `scorer_name` or ensure samples contain `scores` entries.",
        )
    return records
