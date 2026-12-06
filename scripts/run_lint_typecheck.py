#!/usr/bin/env python3
"""Run ruff, mypy, and pytest in a dev environment and emit docs/release_audit/lint_typecheck_report.json."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pydantic

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> tuple[bool, str]:
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr).strip()
    except FileNotFoundError as exc:
        return False, str(exc)


def main() -> int:
    ruff_ok, ruff_out = _run(["ruff", "check", "src", "tests", "scripts"])
    mypy_ok, mypy_out = _run(["mypy", "src/mensura"])
    pytest_ok, pytest_out = _run(["pytest"])
    pyd_major = int(pydantic.__version__.split(".")[0])

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "pydantic_version": pydantic.__version__,
        "pydantic_v2_tested": pyd_major >= 2 and pytest_ok,
        "ruff_passed": ruff_ok,
        "mypy_passed": mypy_ok,
        "pytest_passed": pytest_ok,
        "ruff_output_tail": ruff_out[-1000:],
        "mypy_output_tail": mypy_out[-1000:],
        "pytest_output_tail": pytest_out[-1000:],
    }
    out_path = REPO_ROOT / "docs" / "release_audit" / "lint_typecheck_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if (ruff_ok and mypy_ok and pytest_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
