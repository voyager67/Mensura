"""Design incidence matrices, connectedness, and balance checks for y[s, i, t, r, j]."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from mensura.schema.records import ScoreRecord

# All canonical random-effect components in the M0 corrected hierarchy.
# System (s) is fixed; remaining main effects, interactions, nested run, and residual are random.
ALL_VARIANCE_COMPONENTS: tuple[str, ...] = (
    "i",
    "t",
    "j",
    "si",
    "st",
    "sj",
    "it",
    "ij",
    "tj",
    "sit",
    "sij",
    "stj",
    "itj",
    "sitj",
    "run",
    "e",
)

# The 9 paired-comparison system-relevant components in M0's Var(Delta_hat) expression.
PAIRED_VARIANCE_COMPONENTS: tuple[str, ...] = (
    "si",
    "st",
    "sj",
    "sit",
    "sij",
    "stj",
    "sitj",
    "run",
    "e",
)


def _component_key(rec: ScoreRecord, component: str) -> tuple[str, ...] | None:
    """Return the grouping key for a variance component, or None if a required facet is absent."""
    s = rec.system_id
    i = rec.item_id
    t = rec.template_id
    r = rec.run_id
    j = rec.judge_id

    if component == "i":
        return (i,)
    if component == "t":
        return (t,) if t is not None else None
    if component == "j":
        return (j,) if j is not None else None
    if component == "si":
        return (s, i)
    if component == "st":
        return (s, t) if t is not None else None
    if component == "sj":
        return (s, j) if j is not None else None
    if component == "it":
        return (i, t) if t is not None else None
    if component == "ij":
        return (i, j) if j is not None else None
    if component == "tj":
        return (t, j) if (t is not None and j is not None) else None
    if component == "sit":
        return (s, i, t) if t is not None else None
    if component == "sij":
        return (s, i, j) if j is not None else None
    if component == "stj":
        return (s, t, j) if (t is not None and j is not None) else None
    if component == "itj":
        return (i, t, j) if (t is not None and j is not None) else None
    if component == "sitj":
        return (s, i, t, j) if (t is not None and j is not None) else None
    if component == "run":
        # Generated output u[s, i, t, r] nested within (s, i, t), shared by all judges j.
        if r is None:
            return None
        return (s, i, t if t is not None else "__SINGLE_TEMPLATE__", r)
    if component == "e":
        return None  # Residual is identity I_n
    raise ValueError(f"Unknown variance component: {component!r}")


@dataclass(frozen=True)
class DesignStructure:
    """Incidence matrices and structural metadata for a collection of ScoreRecords."""

    n_obs: int
    systems: tuple[str, ...]
    items: tuple[str, ...]
    templates: tuple[str, ...]
    runs_per_cell_min: int
    runs_per_cell_max: int
    judges: tuple[str, ...]
    missing_facets: tuple[str, ...]
    has_partial_missing_facets: tuple[str, ...]
    is_balanced: bool
    balance_issues: tuple[str, ...]
    fixed_X: np.ndarray  # (n_obs, n_systems) one-hot system fixed-effect matrix
    incidence: dict[str, sparse.csr_matrix]  # component -> (n_obs, n_levels)
    connected_components: dict[str, int]  # e.g. {"s-i": 1, "s-t": 1, "s-j": 1}


def _bipartite_connected_components(edges: list[tuple[str, str]]) -> int:
    """Count connected components in a bipartite graph between left and right node sets."""
    if not edges:
        return 0
    adj: dict[str, set[str]] = defaultdict(set)
    for u, v in edges:
        lu, rv = f"L:{u}", f"R:{v}"
        adj[lu].add(rv)
        adj[rv].add(lu)
    visited: set[str] = set()
    comps = 0
    for node in adj:
        if node in visited:
            continue
        comps += 1
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
    return comps


def build_design_structure(records: Sequence[ScoreRecord]) -> DesignStructure:
    """Construct fixed-effect X, sparse incidence matrices Z_k, connectedness, and balance flags."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot build design structure from empty record sequence.")

    systems = tuple(sorted({r.system_id for r in records}))
    items = tuple(sorted({r.item_id for r in records}))
    templates = tuple(sorted({r.template_id for r in records if r.template_id is not None}))
    judges = tuple(sorted({r.judge_id for r in records if r.judge_id is not None}))

    missing_facets: list[str] = []
    partial_missing: list[str] = []
    for fname, getter in (
        ("template_id", lambda rec: rec.template_id),
        ("run_id", lambda rec: rec.run_id),
        ("judge_id", lambda rec: rec.judge_id),
    ):
        n_none = sum(1 for rec in records if getter(rec) is None)
        if n_none == n:
            missing_facets.append(fname)
        elif n_none > 0:
            partial_missing.append(fname)

    # Fixed-effect matrix X (one-hot indicator per system s)
    sys_to_idx = {s: idx for idx, s in enumerate(systems)}
    fixed_X = np.zeros((n, len(systems)), dtype=np.float64)
    for row_idx, rec in enumerate(records):
        fixed_X[row_idx, sys_to_idx[rec.system_id]] = 1.0

    # Sparse incidence matrices for each component
    incidence: dict[str, sparse.csr_matrix] = {}
    for comp in ALL_VARIANCE_COMPONENTS:
        if comp == "e":
            incidence["e"] = sparse.identity(n, format="csr", dtype=np.float64)
            continue
        keys = [_component_key(rec, comp) for rec in records]
        if any(k is None for k in keys):
            continue
        unique_keys = sorted(set(keys))  # type: ignore[type-var]
        key_to_col = {k: c for c, k in enumerate(unique_keys)}
        rows = np.arange(n, dtype=np.int64)
        cols = np.array([key_to_col[k] for k in keys], dtype=np.int64)
        data = np.ones(n, dtype=np.float64)
        incidence[comp] = sparse.csr_matrix((data, (rows, cols)), shape=(n, len(unique_keys)))

    # Runs per (s, i, t) cell and balance check
    sit_runs: dict[tuple[str, str, str | None], set[str | None]] = defaultdict(set)
    full_keys: list[tuple[str, str, str | None, str | None, str | None]] = []
    output_judges: dict[tuple[str, str, str | None, str | None], set[str | None]] = defaultdict(set)

    for rec in records:
        sit_runs[(rec.system_id, rec.item_id, rec.template_id)].add(rec.run_id)
        output_judges[(rec.system_id, rec.item_id, rec.template_id, rec.run_id)].add(rec.judge_id)
        full_keys.append((rec.system_id, rec.item_id, rec.template_id, rec.run_id, rec.judge_id))

    run_counts = [len(v) for v in sit_runs.values()]
    runs_min = min(run_counts) if run_counts else 0
    runs_max = max(run_counts) if run_counts else 0

    balance_issues: list[str] = []
    if partial_missing:
        balance_issues.append(f"Partially missing facets: {partial_missing}")
    if len(set(full_keys)) != n:
        balance_issues.append("Duplicate (s, i, t, r, j) observation keys detected.")

    n_s = len(systems)
    n_i = len(items)
    n_t = max(len(templates), 1)
    n_j = max(len(judges), 1)

    if len(sit_runs) != n_s * n_i * n_t:
        balance_issues.append(
            f"Incomplete (s, i, t) grid: observed {len(sit_runs)} of {n_s * n_i * n_t} cells."
        )
    if runs_min != runs_max:
        balance_issues.append(
            f"Unequal run counts across (s, i, t) cells: min={runs_min}, max={runs_max}."
        )
    judge_counts = {len(v) for v in output_judges.values()}
    if judge_counts != {n_j}:
        balance_issues.append(
            f"Unequal judge counts per generated output (s, i, t, r): observed {sorted(judge_counts)}, expected {n_j}."
        )
    expected_n = n_s * n_i * n_t * runs_max * n_j
    if n != expected_n:
        balance_issues.append(f"Observation count {n} != balanced product {expected_n}.")

    connected: dict[str, int] = {
        "s-i": _bipartite_connected_components([(r.system_id, r.item_id) for r in records]),
    }
    if templates:
        connected["s-t"] = _bipartite_connected_components(
            [(r.system_id, r.template_id) for r in records if r.template_id is not None]
        )
    if judges:
        connected["s-j"] = _bipartite_connected_components(
            [(r.system_id, r.judge_id) for r in records if r.judge_id is not None]
        )

    return DesignStructure(
        n_obs=n,
        systems=systems,
        items=items,
        templates=templates,
        runs_per_cell_min=runs_min,
        runs_per_cell_max=runs_max,
        judges=judges,
        missing_facets=tuple(missing_facets),
        has_partial_missing_facets=tuple(partial_missing),
        is_balanced=(len(balance_issues) == 0),
        balance_issues=tuple(balance_issues),
        fixed_X=fixed_X,
        incidence=incidence,
        connected_components=connected,
    )
