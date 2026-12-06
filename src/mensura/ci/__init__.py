"""EvalCI exports (B3)."""

from mensura.ci.gate import (
    EXIT_FAIL_REGRESSION,
    EXIT_INCONCLUSIVE,
    EXIT_INFRA_ERROR,
    EXIT_INVALID_CONFIG,
    EXIT_PASS,
    EvalCIConfig,
    EvalCIGateResult,
    evaluate_ci_gate,
)

__all__ = [
    "EXIT_FAIL_REGRESSION",
    "EXIT_INCONCLUSIVE",
    "EXIT_INFRA_ERROR",
    "EXIT_INVALID_CONFIG",
    "EXIT_PASS",
    "EvalCIConfig",
    "EvalCIGateResult",
    "evaluate_ci_gate",
]
