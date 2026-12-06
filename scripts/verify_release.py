#!/usr/bin/env python3
"""Truthful release verification script for MENSURA with --core and --final-release modes.

Validates actual contents of:
- docs/release_audit/r_lme4_validation.json (balanced/unbalanced lmer + binary glmer)
- docs/release_audit/numpyro_sbc_validation.json (NUTS SBC, SVI SBC, R-hat, ESS, divergences, PPC)
- docs/release_audit/lint_typecheck_report.json (ruff, mypy, pytest, Pydantic v2)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    "docs/negative-results.md",
    "docs/architecture/overview.md",
    "docs/methodology/statistical_specification.md",
    "docs/tutorials/quickstart.md",
    "docs/API/reference.md",
    "docs/prior-art/attribution.md",
    "docs/release_audit/inventory.md",
    "docs/release_audit/known_issues.md",
    "docs/release_audit/test_matrix.md",
    "docs/release_audit/empirical_audits_status.md",
    "docs/release_audit/license_audit.md",
    "docs/release_audit/security_audit.md",
    "docs/release_audit/final_release_report.md",
    "scripts/reproduce_quick.py",
    "scripts/reproduce_full.py",
    "scripts/r_validation/validate_against_lme4.R",
    "scripts/r_validation/run_r_crosscheck.py",
    "scripts/run_numpyro_sbc.py",
    "scripts/run_lint_typecheck.py",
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
    "src/mensura/api",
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


def _validate_r_evidence(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Missing {path.relative_to(REPO_ROOT)} (run scripts/r_validation/run_r_crosscheck.py on an R host)."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cont_ok = (
            bool(data.get("continuous_passed_tol_1e_3"))
            and int(data.get("n_balanced_continuous_seeds", 0)) >= 20
            and int(data.get("n_unbalanced_continuous_seeds", 0)) >= 5
        )
        bin_ok = bool(data.get("binary_passed_tol_5e_2")) and int(data.get("n_binary_seeds", 0)) >= 5
        if cont_ok and bin_ok:
            return True, "R lme4::lmer() (balanced+unbalanced) and lme4::glmer() cross-validation passed."
        return False, f"R validation failed criteria: continuous_ok={cont_ok}, binary_ok={bin_ok}."
    except Exception as exc:
        return False, f"Invalid R validation JSON: {exc}"


def _validate_bayesian_evidence(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Missing {path.relative_to(REPO_ROOT)} (run scripts/run_numpyro_sbc.py with mensura[bayesian])."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        n_rep = int(data.get("n_sbc_replicates", 0))
        nuts_ks = float(data.get("nuts_sbc_ks_uniform_pvalue", 0.0))
        svi_ks = float(data.get("svi_sbc_ks_uniform_pvalue", 0.0))
        rhat = float(data.get("nuts_max_rhat", 99.0))
        ess = float(data.get("nuts_min_ess", 0.0))
        divs = int(data.get("nuts_total_divergences", 999))
        ppc_m = float(data.get("ppc_mean_pvalue_median", 0.0))
        ppc_v = float(data.get("ppc_var_pvalue_median", 0.0))

        checks = {
            "n_sbc>=20": n_rep >= 20,
            "nuts_sbc_ks>=0.05": nuts_ks >= 0.05,
            "svi_sbc_ks>=0.05": svi_ks >= 0.05,
            "max_rhat<=1.05": rhat <= 1.05,
            "min_ess>=100": ess >= 100.0,
            "divergences==0": divs == 0,
            "ppc_mean_in_[0.05,0.95]": 0.05 <= ppc_m <= 0.95,
            "ppc_var_in_[0.05,0.95]": 0.05 <= ppc_v <= 0.95,
        }
        if all(checks.values()):
            return True, "NumPyro NUTS & SVI SBC, PPC, R-hat, ESS, and zero-divergence criteria passed."
        failed = [k for k, v in checks.items() if not v]
        return False, f"NumPyro SBC failed criteria: {failed}"
    except Exception as exc:
        return False, f"Invalid NumPyro SBC JSON: {exc}"


def _validate_lint_typecheck_evidence(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Missing {path.relative_to(REPO_ROOT)} (run scripts/run_lint_typecheck.py in a dev host with ruff/mypy/pytest/pydantic 2.x)."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ok = (
            bool(data.get("ruff_passed"))
            and bool(data.get("mypy_passed"))
            and bool(data.get("pytest_passed"))
            and bool(data.get("pydantic_v2_tested"))
        )
        if ok:
            return True, "Ruff, mypy, pytest, and Pydantic v2 runtime verification passed."
        return False, f"Lint/typecheck evidence incomplete: {data}"
    except Exception as exc:
        return False, f"Invalid lint/typecheck JSON: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="MENSURA Release Verifier")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--core", action="store_true", help="Verify local core/RC gates only.")
    mode.add_argument("--final-release", action="store_true", help="Require ALL mandatory v0.1.0 gates (default).")
    args = parser.parse_args()
    is_core_mode = bool(args.core)

    missing = [f for f in REQUIRED_FILES if not (REPO_ROOT / f).exists()]
    todo_hits = _check_todos()

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    api_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests/integration", "-p", "test_m7_api_*.py", "-v"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )

    r_ok, r_reason = _validate_r_evidence(REPO_ROOT / "docs" / "release_audit" / "r_lme4_validation.json")
    sbc_ok, sbc_reason = _validate_bayesian_evidence(REPO_ROOT / "docs" / "release_audit" / "numpyro_sbc_validation.json")
    lint_ok, lint_reason = _validate_lint_typecheck_evidence(REPO_ROOT / "docs" / "release_audit" / "lint_typecheck_report.json")

    dist_dir = REPO_ROOT / "dist"
    has_wheel = dist_dir.exists() and any(dist_dir.glob("*.whl"))
    has_sdist = dist_dir.exists() and any(dist_dir.glob("*.tar.gz"))
    package_ready = bool(has_wheel and has_sdist)

    core_cpu_ready = (not missing) and (not todo_hits) and (test_proc.returncode == 0)
    api_dashboard_ready = api_proc.returncode == 0
    final_ready = core_cpu_ready and api_dashboard_ready and package_ready and r_ok and sbc_ok and lint_ok

    gates: dict[str, dict[str, Any]] = {
        "core_cpu_tests": {
            "passed": test_proc.returncode == 0,
            "evidence": "tests/",
            "detail": f"All {len(list(Path('tests').rglob('test_*.py')))} test modules passed." if test_proc.returncode == 0 else "Test suite failed.",
        },
        "api_dashboard": {
            "passed": api_dashboard_ready,
            "evidence": "tests/integration/test_m7_api_dashboard.py",
            "detail": "FastAPI & dashboard contract/security tests passed." if api_dashboard_ready else "API tests failed.",
        },
        "required_files_and_clean_stable": {
            "passed": (not missing) and (not todo_hits),
            "evidence": "docs/release_audit/",
            "detail": "OK" if (not missing and not todo_hits) else f"missing={missing}, todos={todo_hits}",
        },
        "package_wheel_sdist": {
            "passed": package_ready,
            "evidence": "dist/",
            "detail": "Wheel and sdist present in dist/." if package_ready else "Run wheel/sdist build first.",
        },
        "lint_typecheck_pydantic_v2": {
            "passed": lint_ok,
            "evidence": "docs/release_audit/lint_typecheck_report.json",
            "detail": lint_reason,
        },
        "external_r_lme4_validation": {
            "passed": r_ok,
            "evidence": "docs/release_audit/r_lme4_validation.json",
            "detail": r_reason,
        },
        "bayesian_numpyro_sbc": {
            "passed": sbc_ok,
            "evidence": "docs/release_audit/numpyro_sbc_validation.json",
            "detail": sbc_reason,
        },
    }

    report = {
        "mode": "core" if is_core_mode else "final-release",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "core_cpu_ready": core_cpu_ready,
        "api_dashboard_ready": api_dashboard_ready,
        "package_ready": package_ready,
        "lint_typecheck_ready": lint_ok,
        "external_statistical_validation_ready": r_ok,
        "bayesian_validation_ready": sbc_ok,
        "empirical_audits_status": "NOT_RUN_ON_REAL_DATA (synthetic harnesses executed)",
        "final_v0_1_0_ready": final_ready,
        "verdict": (
            "READY FOR FINAL v0.1.0"
            if final_ready
            else "NOT READY FOR FINAL v0.1.0 (RC core ready; external validation gates pending)"
            if (core_cpu_ready and api_dashboard_ready)
            else "FAILED"
        ),
        "gates": gates,
    }
    print(json.dumps(report, indent=2))
    if is_core_mode:
        return 0 if (core_cpu_ready and api_dashboard_ready) else 1
    return 0 if final_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
