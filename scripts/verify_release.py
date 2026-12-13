#!/usr/bin/env python3
"""Truthful release verification script for MENSURA (v0.2.0rc2).

Explicitly distinguishes five gate states:
- INTERNAL_PASSED   : Internal suite/check executed and passed.
- INTERNAL_FAILED   : Internal suite/check executed and failed.
- ENV_BLOCKED       : Check could not execute due to missing local runtime/tool (e.g., R, JAX, Ruff, Docker).
- EXTERNAL_PASSED   : External validation evidence JSON present and meets all preregistered criteria.
- EXTERNAL_NOT_RUN  : External validation evidence JSON not yet produced.

Passing internal verification NEVER certifies external statistical validation.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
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
    "Dockerfile",
    "compose.yaml",
    "docs/implementation_state.md",
    "docs/limitations.md",
    "docs/negative-results.md",
    "docs/architecture/overview.md",
    "docs/methodology/statistical_specification.md",
    "docs/tutorials/quickstart.md",
    "docs/API/reference.md",
    "docs/prior-art/attribution.md",
    "docs/expansion/adr_and_migration.md",
    "docs/expansion/source_register.md",
    "docs/expansion/upgrade_guide.md",
    "docs/expansion/sbom.json",
    "docs/release_audit/inventory.md",
    "docs/release_audit/known_issues.md",
    "docs/release_audit/test_matrix.md",
    "docs/release_audit/empirical_audits_status.md",
    "docs/release_audit/license_audit.md",
    "docs/release_audit/security_audit.md",
    "docs/release_audit/final_release_report.md",
    "docs/release_audit/EXTERNAL_VALIDATION_HANDOFF.md",
    "docs/release_audit/INTERNAL_CLOSURE_AUDIT_v0.2.0rc2.md",
    "infra/github-actions/evalci-reusable.yml",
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
    # Platform Foundation + Expansion B1-B12
    "src/mensura/platform",
    "src/mensura/traces",
    "src/mensura/drift",
    "src/mensura/ci",
    "src/mensura/judges",
    "src/mensura/integrity",
    "src/mensura/annotation",
    "src/mensura/agents",
    "src/mensura/multimodal",
    "src/mensura/efficiency",
    "src/mensura/slices",
    "src/mensura/workbench",
]


def _get_package_version() -> str:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import mensura

    return str(mensura.__version__)


def _check_todos() -> list[str]:
    hits: list[str] = []
    for rel in STABLE_MODULES:
        target = REPO_ROOT / rel
        if not target.exists():
            hits.append(f"MISSING_MODULE: {rel}")
            continue
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for f in files:
            for line_no, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
                if "TODO" in line or "FIXME" in line:
                    hits.append(f"{f.relative_to(REPO_ROOT)}:{line_no}: {line.strip()}")
    return hits


def _parse_unittest_count(stderr_text: str) -> int:
    m = re.search(r"Ran\s+(\d+)\s+test", stderr_text)
    return int(m.group(1)) if m else 0


def _validate_r_evidence(path: Path) -> tuple[str, bool, str]:
    if not path.exists():
        status = "ENV_BLOCKED" if shutil.which("Rscript") is None else "EXTERNAL_NOT_RUN"
        return (
            status,
            False,
            f"Missing {path.relative_to(REPO_ROOT)} (run scripts/r_validation/run_r_crosscheck.py on a host with R + lme4).",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cont_ok = (
            bool(data.get("continuous_passed_tol_1e_3"))
            and int(data.get("n_balanced_continuous_seeds", 0)) >= 20
            and int(data.get("n_unbalanced_continuous_seeds", 0)) >= 5
        )
        bin_ok = (
            bool(data.get("binary_passed_tol_5e_2")) and int(data.get("n_binary_seeds", 0)) >= 5
        )
        if cont_ok and bin_ok:
            return (
                "EXTERNAL_PASSED",
                True,
                "R lme4::lmer() (balanced+unbalanced) and lme4::glmer() cross-validation passed.",
            )
        return (
            "INTERNAL_FAILED",
            False,
            f"R validation failed criteria: continuous_ok={cont_ok}, binary_ok={bin_ok}.",
        )
    except Exception as exc:
        return "INTERNAL_FAILED", False, f"Invalid R validation JSON: {exc}"


def _validate_bayesian_evidence(path: Path) -> tuple[str, bool, str]:
    if not path.exists():
        try:
            import jax  # noqa: F401
            import numpyro  # noqa: F401

            status = "EXTERNAL_NOT_RUN"
        except ImportError:
            status = "ENV_BLOCKED"
        return (
            status,
            False,
            f"Missing {path.relative_to(REPO_ROOT)} (run scripts/run_numpyro_sbc.py with mensura[bayesian]).",
        )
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
            return (
                "EXTERNAL_PASSED",
                True,
                "NumPyro NUTS & SVI SBC, PPC, R-hat, ESS, and zero-divergence criteria passed.",
            )
        failed = [k for k, v in checks.items() if not v]
        return "INTERNAL_FAILED", False, f"NumPyro SBC failed criteria: {failed}"
    except Exception as exc:
        return "INTERNAL_FAILED", False, f"Invalid NumPyro SBC JSON: {exc}"


def _validate_lint_typecheck_evidence(path: Path) -> tuple[str, bool, str]:
    if not path.exists():
        has_tools = shutil.which("ruff") is not None and shutil.which("mypy") is not None
        status = "EXTERNAL_NOT_RUN" if has_tools else "ENV_BLOCKED"
        return (
            status,
            False,
            f"Missing {path.relative_to(REPO_ROOT)} (run scripts/run_lint_typecheck.py in a dev host with ruff/mypy/pytest/pydantic 2.x).",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ok = (
            bool(data.get("ruff_passed"))
            and bool(data.get("mypy_passed"))
            and bool(data.get("pytest_passed"))
            and bool(data.get("pydantic_v2_tested"))
        )
        if ok:
            return (
                "EXTERNAL_PASSED",
                True,
                "Ruff, mypy, pytest, and Pydantic v2 runtime verification passed.",
            )
        return "INTERNAL_FAILED", False, f"Lint/typecheck evidence incomplete: {data}"
    except Exception as exc:
        return "INTERNAL_FAILED", False, f"Invalid lint/typecheck JSON: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="MENSURA Release Verifier (v0.2.0rc2)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--core",
        action="store_true",
        help="Verify internal RC gates only (never certifies external validation).",
    )
    mode.add_argument(
        "--final-release",
        action="store_true",
        help="Require ALL internal + external gates for final stable release.",
    )
    args = parser.parse_args()
    is_core_mode = bool(args.core)

    version = _get_package_version()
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
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests/integration",
            "-p",
            "test_m7_api_*.py",
            "-v",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    e2e_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests/e2e", "-p", "test_*.py", "-v"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )

    n_test_modules = len(list((REPO_ROOT / "tests").rglob("test_*.py")))
    n_tests_executed = _parse_unittest_count(test_proc.stderr)
    n_e2e_executed = _parse_unittest_count(e2e_proc.stderr)

    r_status, r_ok, r_reason = _validate_r_evidence(
        REPO_ROOT / "docs" / "release_audit" / "r_lme4_validation.json"
    )
    sbc_status, sbc_ok, sbc_reason = _validate_bayesian_evidence(
        REPO_ROOT / "docs" / "release_audit" / "numpyro_sbc_validation.json"
    )
    lint_status, lint_ok, lint_reason = _validate_lint_typecheck_evidence(
        REPO_ROOT / "docs" / "release_audit" / "lint_typecheck_report.json"
    )

    dist_dir = REPO_ROOT / "dist"
    has_wheel = dist_dir.exists() and any(dist_dir.glob(f"mensura-{version}-*.whl"))
    has_sdist = dist_dir.exists() and any(dist_dir.glob(f"mensura-{version}.tar.gz"))
    package_ready = bool(has_wheel and has_sdist)

    internal_tests_ok = test_proc.returncode == 0
    api_dashboard_ok = api_proc.returncode == 0
    e2e_expansion_ok = e2e_proc.returncode == 0
    files_clean_ok = (not missing) and (not todo_hits)

    internal_rc_ready = (
        internal_tests_ok
        and api_dashboard_ok
        and e2e_expansion_ok
        and files_clean_ok
        and package_ready
    )
    final_stable_ready = internal_rc_ready and r_ok and sbc_ok and lint_ok

    gates: dict[str, dict[str, Any]] = {
        "internal_full_test_suite": {
            "status": "INTERNAL_PASSED" if internal_tests_ok else "INTERNAL_FAILED",
            "passed": internal_tests_ok,
            "test_modules": n_test_modules,
            "tests_executed": n_tests_executed,
            "evidence": "tests/",
            "detail": f"Executed {n_tests_executed} tests across {n_test_modules} modules."
            if internal_tests_ok
            else "Test suite failed.",
        },
        "internal_api_dashboard": {
            "status": "INTERNAL_PASSED" if api_dashboard_ok else "INTERNAL_FAILED",
            "passed": api_dashboard_ok,
            "evidence": "tests/integration/test_m7_api_dashboard.py",
            "detail": "FastAPI & dashboard contract/security tests passed."
            if api_dashboard_ok
            else "API tests failed.",
        },
        "internal_b1_b12_e2e_security_persistence": {
            "status": "INTERNAL_PASSED" if e2e_expansion_ok else "INTERNAL_FAILED",
            "passed": e2e_expansion_ok,
            "tests_executed": n_e2e_executed,
            "evidence": "tests/e2e/test_golden_scenarios.py",
            "detail": f"All {n_e2e_executed} Golden E2E, Bearer Auth RBAC, sandbox & durable SQLite persistence tests passed."
            if e2e_expansion_ok
            else "E2E expansion tests failed.",
        },
        "internal_required_files_and_clean_modules": {
            "status": "INTERNAL_PASSED" if files_clean_ok else "INTERNAL_FAILED",
            "passed": files_clean_ok,
            "evidence": "src/mensura/ & docs/",
            "detail": "All M1-M8 + B1-B12 modules & release docs present with zero TODO/FIXME markers."
            if files_clean_ok
            else f"missing={missing}, todos={todo_hits}",
        },
        "internal_package_wheel_sdist": {
            "status": "INTERNAL_PASSED" if package_ready else "INTERNAL_FAILED",
            "passed": package_ready,
            "evidence": "dist/",
            "detail": f"Wheel and sdist for {version} present in dist/."
            if package_ready
            else f"Build wheel/sdist for {version} first.",
        },
        "external_lint_typecheck_pydantic_v2": {
            "status": lint_status,
            "passed": lint_ok,
            "evidence": "docs/release_audit/lint_typecheck_report.json",
            "detail": lint_reason,
        },
        "external_r_lme4_validation": {
            "status": r_status,
            "passed": r_ok,
            "evidence": "docs/release_audit/r_lme4_validation.json",
            "detail": r_reason,
        },
        "external_bayesian_numpyro_sbc": {
            "status": sbc_status,
            "passed": sbc_ok,
            "evidence": "docs/release_audit/numpyro_sbc_validation.json",
            "detail": sbc_reason,
        },
    }

    report = {
        "version": version,
        "mode": "core" if is_core_mode else "final-release",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "internal_rc_ready": internal_rc_ready,
        "external_validation_ready": bool(r_ok and sbc_ok and lint_ok),
        "empirical_audits_status": "EXTERNAL_NOT_RUN (synthetic H-R1/H-R2 harnesses executed only)",
        "final_stable_release_ready": final_stable_ready,
        "verdict": (
            f"READY FOR FINAL STABLE RELEASE ({version})"
            if final_stable_ready
            else f"INTERNAL RC READY FOR EXTERNAL VALIDATION ({version}; external validation gates pending)"
            if internal_rc_ready
            else f"INTERNAL VERIFICATION FAILED ({version})"
        ),
        "gates": gates,
    }
    print(json.dumps(report, indent=2))
    if is_core_mode:
        return 0 if internal_rc_ready else 1
    return 0 if final_stable_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
