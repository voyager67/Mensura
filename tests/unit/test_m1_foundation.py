"""Unit tests for M1 Foundation: schema v1, Parquet/JSONL IO, manifests, config, logging."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mensura.core._pydantic import model_to_dict
from mensura.core.config import MensuraConfig, make_rng
from mensura.core.errors import ConfigurationError, SchemaValidationError
from mensura.core.logging import redact_text
from mensura.ingestion.jsonl import read_jsonl, write_jsonl
from mensura.ingestion.manifests import build_manifest, verify_manifest
from mensura.ingestion.parquet_io import read_parquet, write_parquet
from mensura.schema.records import OutcomeType, ScoreRecord
from mensura.schema.validation import (
    export_json_schema,
    validate_against_json_schema,
    validate_record_dict,
)


class TestM1Foundation(unittest.TestCase):
    def _sample_records(self) -> list[ScoreRecord]:
        return [
            ScoreRecord(
                benchmark_id="synth_math",
                metric_name="exact_match",
                system_id="model_a",
                item_id="item_001",
                template_id="tpl_0",
                run_id="run_0",
                judge_id="judge_0",
                score=1.0,
                outcome_type=OutcomeType.BINARY,
                source_harness="generic",
            ),
            ScoreRecord(
                benchmark_id="synth_math",
                metric_name="rubric_score",
                system_id="model_b",
                item_id="item_001",
                template_id=None,
                run_id=None,
                judge_id="judge_0",
                score=0.72,
                outcome_type=OutcomeType.CONTINUOUS,
                lossy_source_flags=["missing_template_id", "missing_run_id"],
            ),
            ScoreRecord(
                benchmark_id="synth_rubric",
                metric_name="likert_5",
                system_id="model_a",
                item_id="item_002",
                template_id="tpl_0",
                run_id="run_0",
                judge_id="judge_1",
                score=4.0,
                outcome_type=OutcomeType.ORDINAL,
                ordinal_levels=5,
            ),
        ]

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            validate_record_dict(
                {
                    "benchmark_id": "b1",
                    "metric_name": "acc",
                    "system_id": "s1",
                    "item_id": "i1",
                    "score": 0.5,
                    "unexpected_extra_key": "nope",
                }
            )

    def test_binary_and_ordinal_validation(self) -> None:
        with self.assertRaises(SchemaValidationError):
            validate_record_dict(
                {
                    "benchmark_id": "b1",
                    "metric_name": "acc",
                    "system_id": "s1",
                    "item_id": "i1",
                    "score": 0.5,
                    "outcome_type": "binary",
                }
            )
        with self.assertRaises(SchemaValidationError):
            validate_record_dict(
                {
                    "benchmark_id": "b1",
                    "metric_name": "likert",
                    "system_id": "s1",
                    "item_id": "i1",
                    "score": 2.5,
                    "outcome_type": "ordinal",
                    "ordinal_levels": 5,
                }
            )

    def test_json_schema_export_and_validation(self) -> None:
        schema = export_json_schema()
        self.assertEqual(schema["additionalProperties"], False)
        rec = self._sample_records()[0]
        validate_against_json_schema(model_to_dict(rec))
        bad = model_to_dict(rec)
        bad["extra"] = 123
        with self.assertRaises(SchemaValidationError):
            validate_against_json_schema(bad)

    def test_parquet_and_jsonl_roundtrip_preserves_none(self) -> None:
        records = self._sample_records()
        with tempfile.TemporaryDirectory() as tmp:
            p_pq = Path(tmp) / "scores.parquet"
            p_jl = Path(tmp) / "scores.jsonl"
            write_parquet(records, p_pq)
            write_jsonl(records, p_jl)

            rt_pq = read_parquet(p_pq)
            rt_jl = read_jsonl(p_jl)

            self.assertEqual([model_to_dict(r) for r in rt_pq], [model_to_dict(r) for r in records])
            self.assertEqual([model_to_dict(r) for r in rt_jl], [model_to_dict(r) for r in records])
            self.assertIsNone(rt_pq[1].template_id)
            self.assertIsNone(rt_pq[1].run_id)

    def test_manifest_checksum_and_tamper_detection(self) -> None:
        records = self._sample_records()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_pq = root / "data" / "scores.parquet"
            write_parquet(records, p_pq)
            manifest = build_manifest(
                name="unit_test_fixture",
                license_id="Apache-2.0",
                source_description="Synthetic unit test fixture",
                root_dir=root,
                file_paths=[p_pq],
                record_count=len(records),
            )
            m_path = manifest.write(root / "manifest.json")
            reloaded = manifest.read(m_path)
            self.assertEqual(verify_manifest(reloaded, root), [])

            # Tamper with file and verify detection
            p_pq.write_bytes(p_pq.read_bytes() + b"tamper")
            errors = verify_manifest(reloaded, root)
            self.assertEqual(len(errors), 1)
            self.assertIn("Checksum mismatch", errors[0])

    def test_config_rng_and_log_redaction(self) -> None:
        cfg = MensuraConfig(seed=123, alpha=0.05)
        r1 = make_rng(cfg.seed).normal(size=5)
        r2 = make_rng(cfg.seed).normal(size=5)
        self.assertTrue((r1 == r2).all())

        with self.assertRaises(ConfigurationError):
            make_rng(-1)

        redacted = redact_text("key sk-1234567890abcdef at /working_dir/secret/file.txt")
        self.assertNotIn("sk-1234567890abcdef", redacted)
        self.assertNotIn("/working_dir/secret/file.txt", redacted)


if __name__ == "__main__":
    unittest.main()
