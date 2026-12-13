"""Exact REML covariance-basis rank and confounding analysis via projected Gram matrices.

In a linear mixed model y = X beta + sum_k Z_k u_k + e with REML residual projector
P = I - X (X^T X)^+ X^T, a collection of variance components {K_k = Z_k Z_k^T} is
locally identifiable if and only if the projected covariance matrices {P K_k P}
are linearly independent.

We compute the exact Frobenius Gram matrix:
    G[a, b] = tr((P K_a P)(P K_b P)) = || Z_a^T P Z_b ||_F^2
without ever forming N^2-sized dense matrices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from mensura.design.incidence import DesignStructure


@dataclass(frozen=True)
class RankAnalysisResult:
    """Exact REML variance-component identifiability and confounding diagnostics."""

    components_checked: tuple[str, ...]
    gram_matrix: np.ndarray
    gram_rank: int
    zero_energy_components: tuple[str, ...]
    collinear_pairs: tuple[tuple[str, str, float], ...]
    linearly_dependent_components: tuple[str, ...]


def _project_sparse_left(X_ortho: np.ndarray, Z: sparse.csr_matrix) -> np.ndarray:
    """Compute P Z = Z - Q (Q^T Z) where Q = X_ortho has orthonormal columns."""
    Z_dense = Z.toarray()
    return np.asarray(Z_dense - X_ortho @ (X_ortho.T @ Z_dense), dtype=np.float64)


def compute_reml_gram_rank(
    structure: DesignStructure,
    components: list[str],
    *,
    tol: float = 1e-8,
) -> RankAnalysisResult:
    """Compute the exact Frobenius Gram matrix of {P Z_k Z_k^T P} and detect confounding."""
    X = structure.fixed_X
    # Orthonormal basis Q for col(X) via QR
    Q, _ = np.linalg.qr(X, mode="reduced")
    n = structure.n_obs
    m = len(components)
    G = np.zeros((m, m), dtype=np.float64)

    # Precompute projected matrices PZ_k for non-residual components
    # For K_e = I_n: tr(P I P I) = tr(P) = n - rank(X)
    # tr(P Z_a Z_a^T P I) = || P Z_a ||_F^2
    # tr(P Z_a Z_a^T P Z_b Z_b^T) = || (P Z_a)^T (P Z_b) ||_F^2
    rank_X = Q.shape[1]
    pz_map: dict[str, np.ndarray] = {}
    for comp in components:
        if comp == "e":
            continue
        Z = structure.incidence.get(comp)
        if Z is not None:
            pz_map[comp] = _project_sparse_left(Q, Z)

    for a, ca in enumerate(components):
        for b in range(a, m):
            cb = components[b]
            if ca == "e" and cb == "e":
                val = float(n - rank_X)
            elif ca == "e":
                pzb = pz_map.get(cb)
                val = float(np.sum(pzb * pzb)) if pzb is not None else 0.0
            elif cb == "e":
                pza = pz_map.get(ca)
                val = float(np.sum(pza * pza)) if pza is not None else 0.0
            else:
                pza = pz_map.get(ca)
                pzb = pz_map.get(cb)
                if pza is None or pzb is None:
                    val = 0.0
                else:
                    cross = pza.T @ pzb
                    val = float(np.sum(cross * cross))
            G[a, b] = val
            G[b, a] = val

    diag = np.diag(G)
    zero_energy = tuple(components[idx] for idx in range(m) if diag[idx] <= tol)

    # Pairwise cosine similarity in Frobenius space detects exact 1-to-1 confounding
    collinear_pairs: list[tuple[str, str, float]] = []
    for a in range(m):
        if diag[a] <= tol:
            continue
        for b in range(a + 1, m):
            if diag[b] <= tol:
                continue
            cos_sim = G[a, b] / np.sqrt(diag[a] * diag[b])
            if cos_sim >= 1.0 - 1e-6:
                collinear_pairs.append((components[a], components[b], float(cos_sim)))

    # Normalize non-zero rows/cols for stable rank & nullspace detection
    active_indices = [idx for idx in range(m) if diag[idx] > tol]
    if not active_indices:
        return RankAnalysisResult(
            components_checked=tuple(components),
            gram_matrix=G,
            gram_rank=0,
            zero_energy_components=zero_energy,
            collinear_pairs=tuple(collinear_pairs),
            linearly_dependent_components=tuple(components),
        )

    G_sub = G[np.ix_(active_indices, active_indices)]
    scales = np.sqrt(np.diag(G_sub))
    G_norm = G_sub / np.outer(scales, scales)
    eigvals, eigvecs = np.linalg.eigh(G_norm)
    rank = int(np.sum(eigvals > tol))

    # Any component with non-trivial support in the nullspace of G_norm is confounded
    null_vecs = eigvecs[:, eigvals <= tol]
    dependent: list[str] = list(zero_energy)
    if null_vecs.shape[1] > 0:
        support = np.linalg.norm(null_vecs, axis=1)
        for local_idx, global_idx in enumerate(active_indices):
            if support[local_idx] > 1e-4:
                dependent.append(components[global_idx])

    return RankAnalysisResult(
        components_checked=tuple(components),
        gram_matrix=G,
        gram_rank=rank,
        zero_energy_components=zero_energy,
        collinear_pairs=tuple(collinear_pairs),
        linearly_dependent_components=tuple(sorted(set(dependent))),
    )
