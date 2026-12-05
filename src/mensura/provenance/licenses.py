"""Dataset, model-output, and upstream dependency provenance & licensing registry (M0/M0c)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AssetLicensePolicy:
    """Recorded M0/M0c licensing and redistribution policy for an external asset."""

    asset: str
    license_id: str
    gated: bool
    redistribute_item_text: bool
    pinned_ref: str
    operational_rule: str


ASSET_POLICIES: tuple[AssetLicensePolicy, ...] = (
    AssetLicensePolicy(
        asset="DOVE_Lite",
        license_id="CDLA-Permissive-2.0",
        gated=True,
        redistribute_item_text=False,
        pinned_ref="bc1129e223f3f48f0e4180694cde261e02da685e",
        operational_rule="Gated dataset; keep agreement text if redistributed; do not assume run/seed facet without schema proof; never require in CI.",
    ),
    AssetLicensePolicy(
        asset="MMLU",
        license_id="MIT (metadata tag; third-party compiled items)",
        gated=False,
        redistribute_item_text=False,
        pinned_ref="M0-pinned",
        operational_rule="Do not redistribute question text; publish item IDs, scores, and derived statistics only.",
    ),
    AssetLicensePolicy(
        asset="GSM8K",
        license_id="MIT",
        gated=False,
        redistribute_item_text=False,
        pinned_ref="M0-pinned",
        operational_rule="Conservative no-item-text redistribution policy; publish IDs/scores/statistics only.",
    ),
    AssetLicensePolicy(
        asset="AI2_ARC",
        license_id="CC-BY-SA-4.0",
        gated=False,
        redistribute_item_text=False,
        pinned_ref="M0-pinned",
        operational_rule="Avoid republishing items or derived item sets unless share-alike obligations are met; IDs/scores/statistics only.",
    ),
    AssetLicensePolicy(
        asset="Qwen2.5-7B-Instruct / OLMo-2-1124-7B-Instruct",
        license_id="Apache-2.0",
        gated=False,
        redistribute_item_text=True,
        pinned_ref="Apache-2.0 model families",
        operational_rule="Preferred for public generated-text pilot logs; keep Llama/Gemma raw text out of public artifacts unless separately reviewed.",
    ),
    AssetLicensePolicy(
        asset="EleutherAI/lm-evaluation-harness",
        license_id="MIT",
        gated=False,
        redistribute_item_text=False,
        pinned_ref="d6de816",
        operational_rule="Adapter/baseline reference; preserve pre-reduction per-sample records.",
    ),
    AssetLicensePolicy(
        asset="UKGovernmentBEIS/inspect_ai",
        license_id="MIT",
        gated=False,
        redistribute_item_text=False,
        pinned_ref="987f9fa (v0.3.295)",
        operational_rule="Adapter/baseline reference; preserve pre-reducer per-epoch and per-scorer records.",
    ),
    AssetLicensePolicy(
        asset="allenai/OLMES",
        license_id="Apache-2.0",
        gated=False,
        redistribute_item_text=False,
        pinned_ref="5a51f50",
        operational_rule="Schema reference only; preserve NOTICE if any code is ever reused.",
    ),
)
