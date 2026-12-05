"""Integration tests for M7 EvalCard reporting, plots, redaction, and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from mensura.cli.main import cli
from mensura.ingestion import write_parquet
from mensura.reporting import EvalCard
from mensura.estimators import fit_balanced_mom
from mensura.comparison import compare_systems_paired
from mensura.power import summarize_power
from tests.statistical.test_m4_estimators import simulate_crossed_dataset


class TestM7EvalCardAndCLI(unittest.TestCase):
    def test_cli_end_to_end_compare_and_evalcard_outputs(self) -> None:
        true_vc = {"i": 0.40, "si": 0.25, "run": 0.18, "e": 0.12}
        recs = simulate_crossed_dataset(
            seed=303, n_s=2, n_i=16, n_t=1, n_r=2, n_j=2, fixed_means=(0.1, 0.6), true_vc=true_vc
        )
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "eval.parquet"
            out_dir = Path(tmp) / "report"
            write_parquet(recs, data_path)

            res_status = runner.invoke(cli, ["status"])
            self.assertEqual(res_status.exit_code, 0)
            status_payload = json.loads(res_status.output)
            self.assertEqual(status_payload["estimator_ordinal_clmm"], "UNAVAILABLE")

            res_diag = runner.invoke(cli, ["diagnose", str(data_path)])
            self.assertEqual(res_diag.exit_code, 0)

            res_cmp = runner.invoke(
                cli,
                [
                    "compare",
                    str(data_path),
                    "--system-a",
                    "sys_1",
                    "--system-b",
                    "sys_0",
                    "--backend",
                    "reml",
                    "--components",
                    "i,si,run,e",
                    "--output-dir",
                    str(out_dir),
                ],
            )
            self.assertEqual(res_cmp.exit_code, 0, msg=res_cmp.output)
            self.assertTrue((out_dir / "evalcard.json").exists())
            self.assertTrue((out_dir / "evalcard.md").exists())
            self.assertTrue((out_dir / "variance_decomposition.png").exists())
            self.assertTrue((out_dir / "rho_sensitivity.png").exists())

            md_text = (out_dir / "evalcard.md").read_text(encoding="utf-8")
            self.assertIn("Cross-System Correlation Sensitivity", md_text)
            self.assertIn("P(correct sign)", md_text)
            self.assertNotIn("/working_dir/", md_text)

    def test_evalcard_redacts_secrets_and_abs_paths(self) -> None:
        recs = simulate_crossed_dataset(seed=11, n_s=2, n_i=10, n_t=1, n_r=2, n_j=2)
        fit = fit_balanced_mom(recs, components=["i", "si", "run", "e"])
        comp = compare_systems_paired(fit, "sys_1", "sys_0")
        pw = summarize_power(comp.se_rho0, delta=comp.delta_hat)
        card = EvalCard(
            title="Test sk-secretkey1234567890",
            benchmark_id="b",
            metric_name="m",
            design_report=fit.design_report,
            estimation=fit,
            comparison=comp,
            power=pw,
            notes=("Loaded from /working_dir/private/file.parquet",),
        )
        dumped = json.dumps(card.to_dict())
        self.assertNotIn("sk-secretkey1234567890", dumped)
        self.assertNotIn("/working_dir/private/file.parquet", dumped)


if __name__ == "__main__":
    unittest.main()
