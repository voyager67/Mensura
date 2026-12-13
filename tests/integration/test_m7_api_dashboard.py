"""Contract, security, and integration tests for MENSURA FastAPI service and browser dashboard."""

from __future__ import annotations

import json
import unittest

from fastapi.testclient import TestClient

from mensura import __version__
from mensura.api.service import MAX_UPLOAD_BYTES, create_app


class TestM7ApiAndDashboard(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(create_app())

    def test_dashboard_html_and_health(self) -> None:
        r_dash = self.client.get("/")
        self.assertEqual(r_dash.status_code, 200)
        self.assertIn("MENSURA", r_dash.text)
        self.assertIn("Load Synthetic Crossed Sample", r_dash.text)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        data = r_health.json()
        self.assertEqual(data["version"], __version__)
        self.assertEqual(data["backends"]["ordinal_clmm"], "UNAVAILABLE")

    def test_sample_workflow_end_to_end_and_history(self) -> None:
        r_sample = self.client.post("/api/datasets/sample")
        self.assertEqual(r_sample.status_code, 200)
        ds_id = r_sample.json()["dataset_id"]

        r_diag = self.client.get(f"/api/datasets/{ds_id}/diagnose")
        self.assertEqual(r_diag.status_code, 200)
        self.assertTrue(r_diag.json()["is_balanced"])

        r_run = self.client.post(
            "/api/analyze",
            json={
                "dataset_id": ds_id,
                "backend": "reml",
                "components": ["i", "t", "j", "si", "st", "sj", "run", "e"],
                "target_mde": 1.2,
            },
        )
        self.assertEqual(r_run.status_code, 200, msg=r_run.text)
        payload = r_run.json()
        self.assertEqual(payload["evidence_status"], "STABLE")
        self.assertIn("EvalCard", payload["evalcard_markdown"])
        self.assertIsNotNone(payload["plots_png_base64"]["variance_decomposition"])
        self.assertIsNotNone(payload["plots_png_base64"]["rho_sensitivity"])

        r_hist = self.client.get("/api/experiments")
        self.assertEqual(r_hist.status_code, 200)
        self.assertEqual(len(r_hist.json()["experiments"]), 1)

    def test_security_upload_limit_ordinal_block_and_secret_redaction(self) -> None:
        # 1. Oversized payload rejected with HTTP 413
        big_payload = b" " * (MAX_UPLOAD_BYTES + 10)
        r_big = self.client.post("/api/datasets/import", content=big_payload)
        self.assertEqual(r_big.status_code, 413)

        # 2. Ordinal records ingest cleanly, but estimation returns HTTP 501 UNAVAILABLE
        ordinal_recs = [
            {
                "benchmark_id": "b1",
                "metric_name": "likert",
                "system_id": f"s{s}",
                "item_id": f"i{i}",
                "score": 3.0,
                "outcome_type": "ordinal",
                "ordinal_levels": 5,
            }
            for s in range(2)
            for i in range(4)
        ]
        r_imp = self.client.post(
            "/api/datasets/import",
            json={
                "name": "secret sk-1234567890abcdef /working_dir/private",
                "records": ordinal_recs,
            },
        )
        self.assertEqual(r_imp.status_code, 200)
        imp_json = json.dumps(r_imp.json())
        self.assertNotIn("sk-1234567890abcdef", imp_json)
        self.assertNotIn("/working_dir/private", imp_json)

        ds_id = r_imp.json()["dataset_id"]
        r_ord = self.client.post("/api/analyze", json={"dataset_id": ds_id, "backend": "reml"})
        self.assertEqual(r_ord.status_code, 501)
        self.assertIn("UNAVAILABLE", r_ord.json()["detail"])


if __name__ == "__main__":
    unittest.main()
