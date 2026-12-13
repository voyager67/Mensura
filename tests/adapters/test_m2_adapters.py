"""Contract tests for M2 upstream adapters (lm-eval, Inspect AI, OLMES, generic)."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from mensura.adapters import (
    load_generic_jsonl,
    load_inspect_log,
    load_lm_eval_samples,
    load_olmes_predictions,
)
from mensura.core._pydantic import model_to_dict
from mensura.core.errors import AdapterError
from mensura.schema.records import OutcomeType


class TestM2Adapters(unittest.TestCase):
    def test_lm_eval_contract_and_aggregate_match(self) -> None:
        rows = [
            {"doc_id": 0, "filter": "strict-match", "exact_match": 1.0},
            {"doc_id": 1, "filter": "strict-match", "exact_match": 0.0},
            {"doc_id": 2, "filter": "strict-match", "exact_match": 1.0},
            {"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "samples_gsm8k.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            recs = load_lm_eval_samples(
                p,
                system_id="qwen2.5-7b",
                benchmark_id="gsm8k",
                metric_name="exact_match",
                filter_name="strict-match",
            )
            self.assertEqual(len(recs), 3)
            self.assertAlmostEqual(float(np.mean([r.score for r in recs])), 2.0 / 3.0, places=8)
            for r in recs:
                self.assertIsNone(r.template_id)
                self.assertIsNone(r.run_id)
                self.assertIsNone(r.judge_id)
                self.assertIn("lm_eval_missing_template_id", r.lossy_source_flags)
                self.assertEqual(r.outcome_type, OutcomeType.BINARY.value)

    def test_inspect_json_and_eval_zip_preserve_epochs_and_scorers(self) -> None:
        header = {"eval": {"model": "olmo-2-7b", "task": "synth_task"}}
        samples = [
            {
                "id": "item_1",
                "epoch": 1,
                "scores": {"judge_a": {"value": "C"}, "judge_b": {"value": 0.8}},
            },
            {
                "id": "item_1",
                "epoch": 2,
                "scores": {"judge_a": {"value": "I"}, "judge_b": {"value": 0.2}},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p_json = Path(tmp) / "log.json"
            p_json.write_text(json.dumps({**header, "samples": samples}), encoding="utf-8")
            recs_json = load_inspect_log(p_json)
            self.assertEqual(len(recs_json), 4)
            self.assertEqual({r.run_id for r in recs_json}, {"epoch_1", "epoch_2"})
            self.assertEqual({r.judge_id for r in recs_json}, {"judge_a", "judge_b"})
            self.assertTrue(all(r.template_id is None for r in recs_json))

            p_zip = Path(tmp) / "log.eval"
            with zipfile.ZipFile(p_zip, "w") as zf:
                zf.writestr("header.json", json.dumps(header))
                for idx, s in enumerate(samples):
                    zf.writestr(f"samples/sample_{idx}.json", json.dumps(s))
            recs_zip = load_inspect_log(p_zip)
            self.assertEqual(
                [model_to_dict(r) for r in recs_zip], [model_to_dict(r) for r in recs_json]
            )

    def test_olmes_contract_and_native_id(self) -> None:
        rows = [
            {
                "doc_id": 0,
                "native_id": "Mercury_1",
                "metrics": {"primary_score": 1.0, "acc_raw": 1.0},
            },
            {
                "doc_id": 1,
                "native_id": "Mercury_2",
                "metrics": {"primary_score": 0.0, "acc_raw": 0.0},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "task-000-arc-predictions.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            recs = load_olmes_predictions(
                p, system_id="olmo-2-7b", benchmark_id="arc_challenge", metric_name="primary_score"
            )
            self.assertEqual([r.item_id for r in recs], ["Mercury_1", "Mercury_2"])
            self.assertAlmostEqual(float(np.mean([r.score for r in recs])), 0.5)
            self.assertIsNone(recs[0].run_id)
            self.assertIn("olmes_missing_run_id", recs[0].lossy_source_flags)

    def test_generic_adapter_rejects_missing_required_col(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"
            p.write_text(json.dumps({"item_id": "i1", "score": 0.5}) + "\n", encoding="utf-8")
            with self.assertRaises(AdapterError):
                load_generic_jsonl(p, benchmark_id="b", metric_name="m")


if __name__ == "__main__":
    unittest.main()
