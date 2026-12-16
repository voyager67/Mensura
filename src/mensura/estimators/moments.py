"""Exact Balanced ANOVA / Expected Mean Squares (EMS) Method-of-Moments estimator.

Replaces the rejected M4 draft `_compute_ms()` implementation.
Uses exact orthogonal Kronecker projections across the 5-index balanced tensor
Y[s, i, t, r, j] and solves the exact linear system E[MS] = A * sigma^2 where
A[k, m] = tr(Q_k Z_m Z_m^T) / df_k.

For any subset of estimable random components plus residual `e`, the residual
subspace Q_e is computed as the exact orthogonal complement:
    Q_e = P_fixed_perp - sum_{k != e} Q_k
so all residual degrees of freedom are properly pooled and exact balanced interior
MoM matches exact REML identically.

Unbalanced designs and non-continuous outcomes are strictly rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from mensura.core.errors import EstimationError
from mensura.core.registry import EvidenceStatus
from mensura.design.incidence import DesignStructure
from mensura.design.pipeline import run_design_gate
from mensura.estimators.base import EstimationResult
from mensura.schema.records import OutcomeType, ScoreRecord

# Axis order in the balanced 5D tensor: (s=0, i=1, t=2, r=3, j=4)
# For each component:
#   - projector_ops: tuple of 5 ops in {"I", "C", "J"} defining orthogonal subspace Q_k
#   - cov_ops: tuple of 5 ops in {"I", "1"} where "I" means axis is in Z_m's key and "1" means shared
_COMPONENT_TENSOR_SPECS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "i": (("J", "C", "J", "J", "J"), ("1", "I", "1", "1", "1")),
    "t": (("J", "J", "C", "J", "J"), ("1", "1", "I", "1", "1")),
    "j": (("J", "J", "J", "J", "C"), ("1", "1", "1", "1", "I")),
    "si": (("C", "C", "J", "J", "J"), ("I", "I", "1", "1", "1")),
    "st": (("C", "J", "C", "J", "J"), ("I", "1", "I", "1", "1")),
    "sj": (("C", "J", "J", "J", "C"), ("I", "1", "1", "1", "I")),
    "it": (("J", "C", "C", "J", "J"), ("1", "I", "I", "1", "1")),
    "ij": (("J", "C", "J", "J", "C"), ("1", "I", "1", "1", "I")),
    "tj": (("J", "J", "C", "J", "C"), ("1", "1", "I", "1", "I")),
    "sit": (("C", "C", "C", "J", "J"), ("I", "I", "I", "1", "1")),
    "sij": (("C", "C", "J", "J", "C"), ("I", "I", "1", "1", "I")),
    "stj": (("C", "J", "C", "J", "C"), ("I", "1", "I", "1", "I")),
    "itj": (("J", "C", "C", "J", "C"), ("1", "I", "I", "1", "I")),
    "sitj": (("C", "C", "C", "J", "C"), ("I", "I", "I", "1", "I")),
    "run": (("I", "I", "I", "C", "J"), ("I", "I", "I", "I", "1")),
    "e": (("I", "I", "I", "C", "C"), ("I", "I", "I", "I", "I")),
}

_FIXED_PROJ_OPS: tuple[str, ...] = ("I", "J", "J", "J", "J")
_IDENTITY_PROJ_OPS: tuple[str, ...] = ("I", "I", "I", "I", "I")


def _apply_axis_op(arr: np.ndarray, axis: int, op: str) -> np.ndarray:
    if op == "I":
        return arr
    mean = np.mean(arr, axis=axis, keepdims=True)
    if op == "J":
        return np.broadcast_to(mean, arr.shape).copy()
    if op == "C":
        return cast(np.ndarray, arr - mean)
    raise ValueError(f"Unknown projector op: {op!r}")


def _axis_df(n_d: int, op: str) -> int:
    if op == "I":
        return n_d
    if op == "C":
        return n_d - 1
    if op == "J":
        return 1
    raise ValueError(f"Unknown op: {op!r}")


def _axis_trace(n_d: int, proj_op: str, cov_op: str) -> float:
    """Compute tr(P_d K_d) for a single balanced axis of size n_d."""
    if cov_op == "I":
        return float(_axis_df(n_d, proj_op))
    if proj_op == "C":
        return 0.0
    if proj_op in ("I", "J"):
        return float(n_d)
    raise ValueError(f"Unknown ops: {proj_op!r}, {cov_op!r}")


def _kronecker_trace(
    dims: tuple[int, int, int, int, int],
    proj_ops: tuple[str, ...],
    cov_ops: tuple[str, ...],
) -> float:
    tr_val = 1.0
    for d, pop, cop in zip(dims, proj_ops, cov_ops, strict=True):
        tr_val *= _axis_trace(d, pop, cop)
    return tr_val


def _records_to_balanced_tensor(
    records: Sequence[ScoreRecord],
    structure: DesignStructure,
) -> tuple[np.ndarray, tuple[int, int, int, int, int]]:
    """Arrange balanced records into a 5D array Y[s, i, t, r, j]."""
    sys_idx = {s: idx for idx, s in enumerate(structure.systems)}
    item_idx = {i: idx for idx, i in enumerate(structure.items)}
    templates = structure.templates if structure.templates else (None,)
    judges = structure.judges if structure.judges else (None,)
    tpl_idx = {t: idx for idx, t in enumerate(templates)}
    jdg_idx = {j: idx for idx, j in enumerate(judges)}

    n_s = len(structure.systems)
    n_i = len(structure.items)
    n_t = len(templates)
    n_r = structure.runs_per_cell_max
    n_j = len(judges)

    cell_run_maps: dict[tuple[int, int, int], dict[str | None, int]] = {}
    tensor = np.full((n_s, n_i, n_t, n_r, n_j), np.nan, dtype=np.float64)

    for rec in records:
        si = sys_idx[rec.system_id]
        ii = item_idx[rec.item_id]
        ti = tpl_idx[rec.template_id]
        ji = jdg_idx[rec.judge_id]
        cell = (si, ii, ti)
        rmap = cell_run_maps.setdefault(cell, {})
        if rec.run_id not in rmap:
            rmap[rec.run_id] = len(rmap)
        ri = rmap[rec.run_id]
        tensor[si, ii, ti, ri, ji] = float(rec.score)

    if np.isnan(tensor).any():
        raise EstimationError(
            "Internal error: balanced tensor contains NaN entries after indexing.",
            remedy="Verify the dataset is strictly balanced across (s, i, t, r, j).",
        )
    return tensor, (n_s, n_i, n_t, n_r, n_j)


def compute_balanced_ems_matrix(
    components: Sequence[str],
    dims: tuple[int, int, int, int, int],
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute exact EMS matrix A[k, m] = tr(Q_k Z_m Z_m^T) / df_k and dfs for balanced dims.

    For `e`, Q_e = (I - Q_fixed) - sum_{k != e} Q_k is the exact orthogonal complement
    so reduced models pool all non-modeled orthogonal degrees of freedom into residual.
    """
    m = len(components)
    A = np.zeros((m, m), dtype=np.float64)
    dfs: dict[str, int] = {}

    non_e = [c for c in components if c != "e"]
    n_total = int(np.prod(dims))
    n_s = dims[0]

    # First compute dfs and trace rows for all non-e components
    non_e_traces: dict[tuple[str, str], float] = {}
    sum_non_e_df = 0
    for ck in non_e:
        p_ops = _COMPONENT_TENSOR_SPECS[ck][0]
        df_k = 1
        for d, op in zip(dims, p_ops, strict=True):
            df_k *= _axis_df(d, op)
        if df_k <= 0:
            raise EstimationError(
                f"Component `{ck}` has zero degrees of freedom for dims={dims}.",
                remedy="Remove non-identifiable components via M3 diagnostics before MoM estimation.",
            )
        dfs[ck] = df_k
        sum_non_e_df += df_k
        for cm in components:
            c_ops = _COMPONENT_TENSOR_SPECS[cm][1]
            non_e_traces[(ck, cm)] = _kronecker_trace(dims, p_ops, c_ops)

    if "e" in components:
        df_e = (n_total - n_s) - sum_non_e_df
        if df_e <= 0:
            raise EstimationError(
                f"Residual `e` has non-positive degrees of freedom (df_e={df_e}) for dims={dims}.",
                remedy="Collect additional replicates or drop confounded components.",
            )
        dfs["e"] = df_e

    for r_idx, ck in enumerate(components):
        for c_idx, cm in enumerate(components):
            if ck != "e":
                A[r_idx, c_idx] = non_e_traces[(ck, cm)] / float(dfs[ck])
            else:
                c_ops = _COMPONENT_TENSOR_SPECS[cm][1]
                tr_total = _kronecker_trace(dims, _IDENTITY_PROJ_OPS, c_ops)
                tr_fixed = _kronecker_trace(dims, _FIXED_PROJ_OPS, c_ops)
                tr_other = sum(non_e_traces[(k, cm)] for k in non_e)
                tr_e = (tr_total - tr_fixed) - tr_other
                A[r_idx, c_idx] = tr_e / float(dfs["e"])

    return A, dfs


def fit_balanced_mom(
    records: Sequence[ScoreRecord],
    *,
    components: Sequence[str] | None = None,
) -> EstimationResult:
    """Fit exact balanced ANOVA / EMS Method-of-Moments variance components."""
    structure, diag, estimable = run_design_gate(
        records,
        requested_components=components,
        require_balanced=True,
        allow_ordinal=False,
    )
    outcome_type = diag.outcome_types[0]
    if outcome_type != OutcomeType.CONTINUOUS.value:
        raise EstimationError(
            f"Balanced ANOVA MoM requires continuous outcomes, got {outcome_type!r}.",
            remedy="Use the binary crossed GLMM estimator for binary outcomes.",
        )

    active = list(components) if components is not None else list(estimable)
    if "e" not in active:
        active.append("e")

    tensor, dims = _records_to_balanced_tensor(records, structure)
    A, dfs = compute_balanced_ems_matrix(active, dims)

    cond = float(np.linalg.cond(A))
    if not np.isfinite(cond) or cond > 1e10:
        raise EstimationError(
            f"EMS matrix is singular/ill-conditioned (cond={cond:.2e}) for components={active}.",
            remedy="Check M3 design diagnostics; some requested components are confounded.",
        )

    # Compute exact orthogonal sums of squares; SS_e = SS_after_fixed - sum_{k != e} SS_k
    fixed_proj = tensor
    for axis, op in enumerate(_FIXED_PROJ_OPS):
        fixed_proj = _apply_axis_op(fixed_proj, axis, op)
    ss_after_fixed = float(np.sum((tensor - fixed_proj) ** 2))

    ss_map: dict[str, float] = {}
    for comp in active:
        if comp == "e":
            continue
        p_ops = _COMPONENT_TENSOR_SPECS[comp][0]
        projected = tensor
        for axis, op in enumerate(p_ops):
            projected = _apply_axis_op(projected, axis, op)
        ss_map[comp] = float(np.sum(projected * projected))

    ss_map["e"] = max(0.0, ss_after_fixed - sum(ss_map.values()))
    ms_vec = np.array([ss_map[c] / float(dfs[c]) for c in active], dtype=np.float64)

    raw_sigma2 = np.linalg.solve(A, ms_vec)
    raw_dict = {comp: float(val) for comp, val in zip(active, raw_sigma2, strict=True)}
    trunc_dict = {comp: float(max(0.0, val)) for comp, val in zip(active, raw_sigma2, strict=True)}

    warnings: list[str] = []
    neg_comps = [c for c, v in raw_dict.items() if v < 0.0]
    if neg_comps:
        warnings.append(
            f"Negative unconstrained MoM estimates truncated to 0.0 for {neg_comps}; "
            "inspect `raw_unconstrained_variance_components`."
        )

    sys_means = np.mean(tensor, axis=(1, 2, 3, 4))
    fixed_effects = {s: float(val) for s, val in zip(structure.systems, sys_means, strict=True)}

    return EstimationResult(
        backend_name="balanced_mom",
        evidence_status=EvidenceStatus.STABLE,
        validated_for_downstream=True,
        outcome_type=outcome_type,
        scale="identity",
        n_obs=structure.n_obs,
        converged=True,
        fixed_effects=fixed_effects,
        variance_components=trunc_dict,
        raw_unconstrained_variance_components=raw_dict,
        log_likelihood=None,
        design_report=diag,
        warnings=tuple(warnings),
    )
