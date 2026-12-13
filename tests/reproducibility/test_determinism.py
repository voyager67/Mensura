"""Reproducibility tests verifying bit-identical outputs across repeated CPU runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mensura.ingestion import DatasetManifest, verify_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestReproducibility(unittest.TestCase):
    def test_reproduce_quick_is_deterministic_and_manifest_valid(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            for td in (t1, t2):
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "reproduce_quick.py"),
                        "--output-dir",
                        td,
                        "--seed",
                        "2026",
                    ],
                    cwd=str(REPO_ROOT),
                    env=env,
                    check=True,
                    capture_output=True,
                )
            s1 = json.loads((Path(t1) / "quick_repro_summary.json").read_text(encoding="utf-8"))
            s2 = json.loads((Path(t2) / "quick_repro_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s1, s2)

            m1 = DatasetManifest.read(Path(t1) / "synth_crossed_v1.manifest.json")
            m2 = DatasetManifest.read(Path(t2) / "synth_crossed_v1.manifest.json")
            self.assertEqual(verify_manifest(m1, Path(t1)), [])
            self.assertEqual(m1.files[0].sha256, m2.files[0].sha256)


if __name__ == "__main__":
    unittest.main()
