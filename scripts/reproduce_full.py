#!/usr/bin/env python3
"""Full local reproduction pipeline (CPU core + H-R1/H-R2 audits + optional R/NumPyro gates)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def main() -> int:
    _run([sys.executable, "scripts/reproduce_quick.py", "--output-dir", "repro_quick_output"])
    _run([sys.executable, "experiments/H-R1/run_hr1_audit.py"])
    _run([sys.executable, "experiments/H-R2/run_hr2_audit.py"])

    if shutil.which("Rscript") is not None:
        _run([sys.executable, "scripts/r_validation/run_r_crosscheck.py"])
    else:
        print("Skipping R lme4 cross-check (Rscript not found in PATH).")

    try:
        import jax  # noqa: F401
        import numpyro  # noqa: F401

        _run([sys.executable, "scripts/run_numpyro_sbc.py"])
    except ImportError:
        print("Skipping NumPyro SBC (jax/numpyro not installed).")

    _run([sys.executable, "scripts/verify_release.py"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
