"""Comparison package exports."""

from mensura.comparison.covariance import (
    estimate_empirical_item_correlation,
    general_component_paired_variance,
)
from mensura.comparison.paired import (
    PairedComparisonResult,
    compare_systems_paired,
    compute_g_and_phi_coefficients,
    compute_paired_contrast_variance,
    paired_variance_divisors,
)

__all__ = [
    "PairedComparisonResult",
    "compare_systems_paired",
    "compute_g_and_phi_coefficients",
    "compute_paired_contrast_variance",
    "estimate_empirical_item_correlation",
    "general_component_paired_variance",
    "paired_variance_divisors",
]
