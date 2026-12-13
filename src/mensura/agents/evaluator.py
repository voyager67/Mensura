"""B7 AgentEval: Trajectory evaluation, failure taxonomy, sandboxed execution & paired comparison."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mensura.core.errors import FeatureUnavailableError
from mensura.core.logging import redact_text

FAILURE_TAXONOMY: tuple[str, ...] = (
    "planning_error",
    "tool_selection_error",
    "invalid_arguments",
    "environment_mismatch",
    "timeout",
    "loop",
    "policy_violation",
    "unrecovered_tool_failure",
)


@dataclass(frozen=True)
class EnvironmentVersion:
    env_name: str
    version: str
    image_digest: str | None = None
    seed: int = 0


@dataclass(frozen=True)
class ToolCallRecord:
    tool_name: str
    arguments_valid: bool
    succeeded: bool
    expected_tool: str | None = None
    error_type: str | None = None
    latency_ms: float = 0.0


@dataclass(frozen=True)
class AgentStep:
    step_index: int
    action_type: str  # plan | tool_call | observation | final_answer
    tool_call: ToolCallRecord | None = None
    constraint_violated: bool = False
    recovered_from_error: bool = False
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class AgentTrajectory:
    run_id: str
    agent_id: str
    task_id: str
    environment: EnvironmentVersion
    steps: tuple[AgentStep, ...]
    task_completed: bool
    partial_score: float = 0.0
    timed_out: bool = False
    loop_detected: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrajectoryEvaluation:
    run_id: str
    agent_id: str
    task_id: str
    task_completed: bool
    partial_score: float
    constraint_compliant: bool
    tool_selection_accuracy: float | None
    tool_call_validity_rate: float | None
    error_recovery_rate: float | None
    failure_categories: tuple[str, ...]
    total_tokens: int
    total_tool_calls: int
    total_latency_ms: float
    total_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "task_id": self.task_id,
            "task_completed": self.task_completed,
            "partial_score": self.partial_score,
            "constraint_compliant": self.constraint_compliant,
            "tool_selection_accuracy": self.tool_selection_accuracy,
            "tool_call_validity_rate": self.tool_call_validity_rate,
            "error_recovery_rate": self.error_recovery_rate,
            "failure_categories": list(self.failure_categories),
            "total_tokens": self.total_tokens,
            "total_tool_calls": self.total_tool_calls,
            "total_latency_ms": self.total_latency_ms,
            "total_cost_usd": self.total_cost_usd,
        }


def evaluate_trajectory(traj: AgentTrajectory) -> TrajectoryEvaluation:
    """Score an agent execution trajectory and classify failures without conflating final answer with safe steps."""
    tool_calls = [s.tool_call for s in traj.steps if s.tool_call is not None]
    n_tools = len(tool_calls)
    expected_tools = [tc for tc in tool_calls if tc.expected_tool is not None]
    tool_sel_acc = (
        sum(1 for tc in expected_tools if tc.tool_name == tc.expected_tool)
        / float(len(expected_tools))
        if expected_tools
        else None
    )
    tool_val_rate = (
        sum(1 for tc in tool_calls if tc.arguments_valid) / float(n_tools) if n_tools > 0 else None
    )
    failed_tools = [tc for tc in tool_calls if not tc.succeeded]
    recovered_steps = sum(1 for s in traj.steps if s.recovered_from_error)
    recovery_rate = min(1.0, recovered_steps / float(len(failed_tools))) if failed_tools else None
    constraint_compliant = not any(s.constraint_violated for s in traj.steps)

    failures: list[str] = []
    if traj.timed_out:
        failures.append("timeout")
    if traj.loop_detected:
        failures.append("loop")
    if not constraint_compliant:
        failures.append("policy_violation")
    if any(not tc.arguments_valid for tc in tool_calls):
        failures.append("invalid_arguments")
    if expected_tools and tool_sel_acc is not None and tool_sel_acc < 1.0:
        failures.append("tool_selection_error")
    if failed_tools and (recovery_rate or 0.0) < 1.0:
        failures.append("unrecovered_tool_failure")
    if not traj.task_completed and not failures:
        failures.append("planning_error")

    return TrajectoryEvaluation(
        run_id=traj.run_id,
        agent_id=traj.agent_id,
        task_id=traj.task_id,
        task_completed=traj.task_completed,
        partial_score=float(traj.partial_score),
        constraint_compliant=constraint_compliant,
        tool_selection_accuracy=tool_sel_acc,
        tool_call_validity_rate=tool_val_rate,
        error_recovery_rate=recovery_rate,
        failure_categories=tuple(sorted(set(failures))),
        total_tokens=sum(s.tokens for s in traj.steps),
        total_tool_calls=n_tools,
        total_latency_ms=float(sum(s.latency_ms for s in traj.steps)),
        total_cost_usd=float(sum(s.cost_usd for s in traj.steps)),
    )


def summarize_agent_runs(trajectories: Sequence[AgentTrajectory]) -> dict[str, Any]:
    """Summarize success rate, failure taxonomy counts, and cost per successful task (safe on zero success)."""
    evals = [evaluate_trajectory(t) for t in trajectories]
    n_total = len(evals)
    n_success = sum(1 for e in evals if e.task_completed)
    total_cost = float(sum(e.total_cost_usd for e in evals))
    cost_per_success: float | None = (total_cost / float(n_success)) if n_success > 0 else None

    fail_counts: dict[str, int] = {}
    for e in evals:
        for cat in e.failure_categories:
            fail_counts[cat] = fail_counts.get(cat, 0) + 1

    return {
        "n_runs": n_total,
        "n_success": n_success,
        "success_rate": (n_success / float(n_total)) if n_total > 0 else 0.0,
        "total_cost_usd": total_cost,
        "cost_per_successful_task_usd": cost_per_success,
        "zero_success_censored": n_success == 0,
        "failure_taxonomy_counts": fail_counts,
        "evaluations": [e.to_dict() for e in evals],
    }


def compare_agent_runs(
    runs_a: Sequence[AgentTrajectory],
    runs_b: Sequence[AgentTrajectory],
) -> dict[str, Any]:
    """Paired agent comparison; automatically downgrades if EnvironmentVersion mismatches."""
    envs_a = {(t.environment.env_name, t.environment.version) for t in runs_a}
    envs_b = {(t.environment.env_name, t.environment.version) for t in runs_b}
    compatible = envs_a == envs_b

    map_a = {t.task_id: evaluate_trajectory(t) for t in runs_a}
    map_b = {t.task_id: evaluate_trajectory(t) for t in runs_b}
    shared = sorted(set(map_a.keys()) & set(map_b.keys()))

    if not compatible or not shared:
        return {
            "paired_comparison_valid": False,
            "reason": (
                f"Incompatible EnvironmentVersion ({sorted(envs_a)} vs {sorted(envs_b)}) or no shared tasks."
            ),
            "shared_tasks": len(shared),
        }

    diffs = np.array(
        [
            (1.0 if map_a[tid].task_completed else 0.0)
            - (1.0 if map_b[tid].task_completed else 0.0)
            for tid in shared
        ],
        dtype=np.float64,
    )
    return {
        "paired_comparison_valid": True,
        "shared_tasks": len(shared),
        "success_rate_diff_a_minus_b": float(np.mean(diffs)),
        "sd_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
    }


def run_sandboxed_agent_fixture(
    code_snippet: str,
    *,
    timeout_seconds: float = 3.0,
    allow_untrusted_code: bool = False,
    max_cpu_seconds: int = 2,
    max_file_bytes: int = 1024 * 1024,
) -> dict[str, Any]:
    """Execute a TRUSTED local agent fixture in a resource-limited subprocess.

    Security honesty invariant:
    - Arbitrary untrusted code execution (`allow_untrusted_code=True`) requires a hardened
      container/seccomp/network-isolated sandbox backend and raises FeatureUnavailableError
      rather than silently downgrading to an ordinary subprocess.
    - Trusted local fixtures run in a fresh temp directory with stripped environment variables
      and POSIX RLIMIT_CPU / RLIMIT_FSIZE / RLIMIT_CORE caps.
    """
    if allow_untrusted_code:
        raise FeatureUnavailableError(
            "Arbitrary untrusted code execution is UNAVAILABLE: no hardened container/seccomp/network-isolated sandbox backend is configured.",
            remedy="Restrict execution to trusted local fixtures (`allow_untrusted_code=False`) or run inside an external hardened container sandbox.",
        )

    preexec = None
    if sys.platform != "win32":
        import resource

        def _apply_limits() -> None:
            resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_seconds, max_cpu_seconds))
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        preexec = _apply_limits

    with tempfile.TemporaryDirectory() as tmp_cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code_snippet],
                cwd=tmp_cwd,
                env={"PYTHONUNBUFFERED": "1"},
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                preexec_fn=preexec,
            )
            return {
                "returncode": proc.returncode,
                "timed_out": False,
                "stdout": redact_text(proc.stdout.strip()),
                "stderr": redact_text(proc.stderr.strip()),
                "sandbox_isolated_env": True,
                "isolation_level": "trusted_fixture_rlimit_subprocess",
                "safe_for_untrusted_code": False,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "returncode": -1,
                "timed_out": True,
                "stdout": redact_text(
                    (exc.stdout or "").strip() if isinstance(exc.stdout, str) else ""
                ),
                "stderr": f"Execution timed out after {timeout_seconds}s.",
                "sandbox_isolated_env": True,
                "isolation_level": "trusted_fixture_rlimit_subprocess",
                "safe_for_untrusted_code": False,
            }
