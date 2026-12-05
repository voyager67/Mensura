#!/usr/bin/env python3
"""Truthful release verification script for MENSURA v0.1.0.

Checks:
1. Required governance, license, and documentation files exist.
2. Zero TODO/FIXME placeholders in claimed STABLE source modules.
3. Full unit, adapter, statistical, and integration test suite passes.
4. External M4 validation gates (R lme4 cross-check log, NumPyro/JAX SBC log).
   Reports NOT READY FOR FULL v0.1.0 truthfully if external gates are unexecuted.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "Makefile",
    "docs/implementation_state.md",
    "docs/limitations.md",
    "docs/architecture/overview.md",
    "docs/methodology/statistical_specification.md",
    "scripts/reproduce_quick.py",
    "scripts/r_validation/validate_against_lme4.R",
    ".github/workflows/ci.yml",
]

STABLE_MODULES = [
    "src/mensura/core",
    "src/mensura/schema",
    "src/mensura/ingestion",
    "src/mensura/adapters",
    "src/mensura/design",
    "src/mensura/estimators/base.py",
    "src/mensura/estimators/moments.py",
    "src/mensura/estimators/reml.py",
    "src/mensura/estimators/bootstrap.py",
    "src/mensura/comparison",
    "src/mensura/power",
    "src/mensura/allocation",
    "src/mensura/ppi",
    "src/mensura/sequential",
    "src/mensura/reporting",
    "src/mensura/provenance",
    "src/mensura/cli",
]


def _check_todos() -> list[str]:
    hits: list[str] = []
    for rel in STABLE_MODULES:
        target = REPO_ROOT / rel
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for f in files:
            for line_no, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
                if "TODO" in line or "FIXME" in line:
                    hits.append(f"{f.relative_to(REPO_ROOT)}:{line_no}: {line.strip()}")
    return hits


def main() -> int:
    missing = [f for f in REQUIRED_FILES if not (REPO_ROOT / f).exists()]
    todo_hits = _check_todos()

    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )

    r_log_exists = (REPO_ROOT / "docs" / "results" / "r_lme4_validation.json").exists()
    sbc_log_exists = (REPO_ROOT / "docs" / "results" / "numpyro_sbc_validation.json").exists()

    blockers: list[str] = []
    if missing:
        blockers.append(f"Missing required files: {missing}")
    if todo_hits:
        blockers.append(f"TODO/FIXME found in STABLE modules: {todo_hits}")
    if test_proc.returncode != 0:
        blockers.append("Test suite failed.")
    if not r_log_exists:
        blockers.append(
            "External R lme4::lmer()/glmer() cross-validation has not been executed "
            "(Rscript/lme4 unavailable in this offline sandbox; run scripts/r_validation/validate_against_lme4.R on an R host)."
        )
    if not sbc_log_exists:
        blockers.append(
            "NumPyro/JAX NUTS & SVI reduced-model SBC has not been executed "
            "(jax/numpyro unavailable in this offline sandbox)."
        )

    core_cpu_ready = (not missing) and (not todo_hits) and (test_proc.returncode == 0)
    full_v010_ready = core_cpu_ready and r_log_exists and sbc_log_exists

    report = {
        "core_cpu_suite_passed": core_cpu_ready,
        "full_v0_1_0_ready": full_v010_ready,
        "verdict": "READY" if full_v010_ready else "NOT READY (partial core release; external M4 gates pending)",
        "missing_files": missing,
        "todo_hits_in_stable": todo_hits,
        "r_lme4_external_validation_present": r_log_exists,
        "numpyro_sbc_validation_present": sbc_log_exists,
        "blockers": blockers,
    }
    print(json.dumps(report, indent=2))
    return 0 if core_cpu_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
