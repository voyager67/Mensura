"""B5 BenchmarkGuard: Exact/near-duplicate detection, split leakage, and evidence-tier contamination audit.

Stores only derived cryptographic fingerprints/hashes in integrity cards so license-restricted
benchmark text is never redistributed. Uses evidence tiers (DIRECT_EVIDENCE, INDIRECT_SIGNAL, UNKNOWN)
and never certifies a benchmark as definitively uncontaminated.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def canonicalize_text(text: str) -> str:
    """Normalize case, punctuation, and whitespace for exact/near-duplicate fingerprinting."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def fingerprint_text(text: str) -> str:
    """Return SHA-256 fingerprint of canonicalized text (no raw text retained)."""
    return hashlib.sha256(canonicalize_text(text).encode("utf-8")).hexdigest()


def token_shingles(text: str, k: int = 3) -> frozenset[str]:
    toks = canonicalize_text(text).split()
    if len(toks) < k:
        return frozenset({" ".join(toks)}) if toks else frozenset()
    return frozenset(" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / float(len(a | b)))


def detect_exact_duplicates(items: Mapping[str, str]) -> dict[str, Any]:
    """Detect exact duplicates via canonicalized SHA-256 hashes (zero false negatives on exact matches)."""
    by_hash: dict[str, list[str]] = {}
    for item_id, text in items.items():
        h = fingerprint_text(text)
        by_hash.setdefault(h, []).append(item_id)
    clusters = {h: sorted(ids) for h, ids in by_hash.items() if len(ids) > 1}
    return {
        "detector": "canonical_sha256_v1",
        "n_items": len(items),
        "n_duplicate_clusters": len(clusters),
        "n_duplicate_items": sum(len(v) - 1 for v in clusters.values()),
        "duplicate_clusters": clusters,
    }


def detect_near_duplicates(
    items: Mapping[str, str],
    *,
    shingle_k: int = 3,
    threshold: float = 0.60,
) -> dict[str, Any]:
    """Detect near-duplicate pairs using token k-shingles and Jaccard similarity."""
    ids = sorted(items.keys())
    shingles = {iid: token_shingles(items[iid], k=shingle_k) for iid in ids}
    pairs: list[dict[str, Any]] = []
    for a_idx in range(len(ids)):
        for b_idx in range(a_idx + 1, len(ids)):
            ia, ib = ids[a_idx], ids[b_idx]
            sim = jaccard_similarity(shingles[ia], shingles[ib])
            if sim >= threshold:
                pairs.append({"item_a": ia, "item_b": ib, "jaccard": round(sim, 4)})
    return {
        "detector": f"token_{shingle_k}shingle_jaccard_v1",
        "threshold": threshold,
        "n_items": len(items),
        "n_near_duplicate_pairs": len(pairs),
        "pairs": pairs,
    }


def audit_split_leakage(
    train_items: Mapping[str, str],
    eval_items: Mapping[str, str],
    *,
    train_groups: Mapping[str, str] | None = None,
    eval_groups: Mapping[str, str] | None = None,
    train_timestamps: Mapping[str, float] | None = None,
    eval_timestamps: Mapping[str, float] | None = None,
    near_threshold: float = 0.70,
) -> dict[str, Any]:
    """Audit exact, near-duplicate, group-level, and temporal split leakage."""
    train_hashes = {fingerprint_text(txt): iid for iid, txt in train_items.items()}
    exact_leaks: list[dict[str, str]] = []
    near_leaks: list[dict[str, Any]] = []

    train_shingles = {iid: token_shingles(txt, k=3) for iid, txt in train_items.items()}
    for eid, etxt in eval_items.items():
        eh = fingerprint_text(etxt)
        if eh in train_hashes:
            exact_leaks.append(
                {"eval_item": eid, "train_item": train_hashes[eh], "fingerprint": eh}
            )
            continue
        es = token_shingles(etxt, k=3)
        for tid, ts in train_shingles.items():
            sim = jaccard_similarity(es, ts)
            if sim >= near_threshold:
                near_leaks.append({"eval_item": eid, "train_item": tid, "jaccard": round(sim, 4)})

    group_leaks: list[str] = []
    if train_groups and eval_groups:
        group_leaks = sorted(set(train_groups.values()) & set(eval_groups.values()))

    temporal_violations: list[dict[str, Any]] = []
    if train_timestamps and eval_timestamps:
        max_train_t = max(train_timestamps.values())
        for eid, et in eval_timestamps.items():
            if et < max_train_t:
                temporal_violations.append(
                    {"eval_item": eid, "eval_time": et, "max_train_time": max_train_t}
                )

    return {
        "n_exact_leaks": len(exact_leaks),
        "n_near_leaks": len(near_leaks),
        "n_group_leaks": len(group_leaks),
        "n_temporal_violations": len(temporal_violations),
        "exact_leaks": exact_leaks,
        "near_leaks": near_leaks,
        "group_leaks": group_leaks,
        "temporal_violations": temporal_violations,
    }


def audit_contamination(
    eval_items: Mapping[str, str],
    *,
    known_corpus_hashes: set[str] | None = None,
    known_corpus_shingles: Sequence[frozenset[str]] | None = None,
    indirect_threshold: float = 0.65,
) -> dict[str, Any]:
    """Classify contamination risk by evidence tier; NEVER certifies absence of contamination."""
    corpus_hashes = known_corpus_hashes or set()
    corpus_shingles = known_corpus_shingles or ()
    direct: list[str] = []
    indirect: list[dict[str, Any]] = []
    unknown: list[str] = []

    for iid, txt in sorted(eval_items.items()):
        h = fingerprint_text(txt)
        if h in corpus_hashes:
            direct.append(iid)
            continue
        es = token_shingles(txt, k=3)
        max_sim = max((jaccard_similarity(es, cs) for cs in corpus_shingles), default=0.0)
        if max_sim >= indirect_threshold:
            indirect.append({"item_id": iid, "max_shingle_jaccard": round(max_sim, 4)})
        else:
            unknown.append(iid)

    return {
        "direct_evidence_items": direct,
        "indirect_signal_items": indirect,
        "unknown_exposure_count": len(unknown),
        "n_eval_items": len(eval_items),
        "disclaimer": (
            "Contamination detection is inherently incomplete. Items in `unknown` lack observed "
            "overlap with the supplied reference corpus and are NOT certified uncontaminated."
        ),
    }


@dataclass(frozen=True)
class BenchmarkIntegrityCard:
    benchmark_id: str
    version: str
    license_id: str
    n_items: int
    manifest_fingerprint: str
    exact_duplicates: dict[str, Any]
    near_duplicates: dict[str, Any]
    contamination: dict[str, Any]
    contains_raw_item_text: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "version": self.version,
            "license_id": self.license_id,
            "n_items": self.n_items,
            "manifest_fingerprint": self.manifest_fingerprint,
            "contains_raw_item_text": self.contains_raw_item_text,
            "exact_duplicates": self.exact_duplicates,
            "near_duplicates": self.near_duplicates,
            "contamination": self.contamination,
        }


def build_benchmark_integrity_card(
    *,
    benchmark_id: str,
    version: str,
    license_id: str,
    items: Mapping[str, str],
    known_corpus_hashes: set[str] | None = None,
    near_threshold: float = 0.65,
) -> BenchmarkIntegrityCard:
    """Build a license-safe Benchmark Integrity Card containing fingerprints only (no raw text)."""
    all_hashes = sorted(f"{iid}:{fingerprint_text(txt)}" for iid, txt in items.items())
    manifest_fp = hashlib.sha256("\n".join(all_hashes).encode("utf-8")).hexdigest()
    return BenchmarkIntegrityCard(
        benchmark_id=benchmark_id,
        version=version,
        license_id=license_id,
        n_items=len(items),
        manifest_fingerprint=manifest_fp,
        exact_duplicates=detect_exact_duplicates(items),
        near_duplicates=detect_near_duplicates(items, threshold=near_threshold),
        contamination=audit_contamination(items, known_corpus_hashes=known_corpus_hashes),
        contains_raw_item_text=False,
    )
