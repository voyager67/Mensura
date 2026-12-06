"""BenchmarkGuard exports (B5)."""

from mensura.integrity.guard import (
    BenchmarkIntegrityCard,
    audit_contamination,
    audit_split_leakage,
    build_benchmark_integrity_card,
    canonicalize_text,
    detect_exact_duplicates,
    detect_near_duplicates,
    fingerprint_text,
)

__all__ = [
    "BenchmarkIntegrityCard",
    "audit_contamination",
    "audit_split_leakage",
    "build_benchmark_integrity_card",
    "canonicalize_text",
    "detect_exact_duplicates",
    "detect_near_duplicates",
    "fingerprint_text",
]
