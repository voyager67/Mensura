"""B8 Multimodal Evaluation: Media artifacts, MIME/size guards, lineage transforms, and modality scorers.

CPU-first deterministic pipelines for image, audio, video, and document fixtures.
Explicitly raises `FeatureUnavailableError` when a requested modality is missing or
requires an unconfigured GPU/model adapter. Never treats cross-modal consistency as proof
of factual correctness without independent labels.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from mensura.core.errors import FeatureUnavailableError, IngestionError

ALLOWED_MIME_TYPES: dict[str, frozenset[str]] = {
    "image": frozenset({"image/png", "image/jpeg", "image/webp"}),
    "audio": frozenset({"audio/wav", "audio/mpeg", "audio/flac"}),
    "video": frozenset({"video/mp4", "video/webm"}),
    "document": frozenset({"application/pdf", "text/plain", "application/json"}),
}
MAX_MEDIA_BYTES = 25 * 1024 * 1024  # 25 MiB cap


class Modality(StrEnum):
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    DOCUMENT = "document"


@dataclass(frozen=True)
class TransformManifest:
    transform_name: str
    parameters: dict[str, Any]
    parent_artifact_id: str


@dataclass(frozen=True)
class MediaArtifact:
    artifact_id: str
    modality: Modality
    mime_type: str
    sha256: str
    size_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)
    lineage: TransformManifest | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "modality": self.modality.value,
            "mime_type": self.mime_type,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "metadata": dict(self.metadata),
            "lineage": (
                {
                    "transform_name": self.lineage.transform_name,
                    "parameters": dict(self.lineage.parameters),
                    "parent_artifact_id": self.lineage.parent_artifact_id,
                }
                if self.lineage
                else None
            ),
        }


def register_media_artifact(
    *,
    modality: Modality,
    mime_type: str,
    raw_bytes: bytes,
    metadata: dict[str, Any] | None = None,
) -> MediaArtifact:
    """Validate MIME type and size cap, compute SHA-256 hash, and register an immutable artifact."""
    if mime_type not in ALLOWED_MIME_TYPES[modality.value]:
        raise IngestionError(
            f"Unsupported MIME type {mime_type!r} for modality {modality.value!r}.",
            remedy=f"Allowed MIME types: {sorted(ALLOWED_MIME_TYPES[modality.value])}",
        )
    if len(raw_bytes) > MAX_MEDIA_BYTES:
        raise IngestionError(
            f"Media artifact exceeds {MAX_MEDIA_BYTES} byte limit.",
            remedy="Compress or split oversized media artifacts before ingestion.",
        )
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return MediaArtifact(
        artifact_id=f"art_{uuid.uuid4().hex[:10]}",
        modality=modality,
        mime_type=mime_type,
        sha256=digest,
        size_bytes=len(raw_bytes),
        metadata=dict(metadata or {}),
    )


def apply_corruption_transform(
    artifact: MediaArtifact,
    *,
    raw_bytes: bytes,
    transform_name: str,
    parameters: dict[str, Any],
) -> tuple[MediaArtifact, bytes]:
    """Apply a deterministic corruption/ablation transform and record immutable parent lineage."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
    if transform_name == "byte_mask":
        frac = float(parameters.get("mask_fraction", 0.1))
        n_mask = int(len(arr) * min(max(frac, 0.0), 1.0))
        arr[:n_mask] = 0
    elif transform_name == "downsample_stride":
        stride = max(1, int(parameters.get("stride", 2)))
        arr = arr[::stride]
    elif transform_name == "modality_drop":
        arr = np.array([], dtype=np.uint8)
    else:
        raise ValueError(f"Unsupported transform_name: {transform_name!r}")

    derived_bytes = arr.tobytes()
    derived = MediaArtifact(
        artifact_id=f"art_{uuid.uuid4().hex[:10]}",
        modality=artifact.modality,
        mime_type=artifact.mime_type,
        sha256=hashlib.sha256(derived_bytes).hexdigest(),
        size_bytes=len(derived_bytes),
        metadata={**artifact.metadata, "derived": True},
        lineage=TransformManifest(
            transform_name=transform_name,
            parameters=dict(parameters),
            parent_artifact_id=artifact.artifact_id,
        ),
    )
    return derived, derived_bytes


def score_word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute exact Levenshtein Word Error Rate (WER) for audio/OCR transcripts."""
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int64)
    dp[:, 0] = np.arange(len(ref) + 1)
    dp[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[len(ref), len(hyp)] / float(len(ref)))


def score_temporal_iou(
    pred_interval: tuple[float, float], true_interval: tuple[float, float]
) -> float:
    """Compute 1D temporal Intersection-over-Union for video event localization."""
    inter = max(
        0.0, min(pred_interval[1], true_interval[1]) - max(pred_interval[0], true_interval[0])
    )
    union = max(pred_interval[1], true_interval[1]) - min(pred_interval[0], true_interval[0])
    return float(inter / union) if union > 0.0 else 0.0


def evaluate_cross_modal_consistency(
    *,
    available_modalities: set[Modality],
    required_modalities: set[Modality],
    text_a: str,
    text_b: str,
) -> dict[str, Any]:
    """Compute token-overlap cross-modal consistency; blocks on missing required modalities."""
    missing = required_modalities - available_modalities
    if missing:
        raise FeatureUnavailableError(
            f"Missing required modalities for cross-modal evaluation: {sorted(m.value for m in missing)}.",
            remedy="Supply all required modalities or run a single-modality scorer.",
        )
    toks_a = set(text_a.lower().split())
    toks_b = set(text_b.lower().split())
    union = toks_a | toks_b
    jaccard = (len(toks_a & toks_b) / float(len(union))) if union else 1.0
    return {
        "token_jaccard_consistency": float(jaccard),
        "caveat": "Cross-modal consistency measures agreement between outputs, not factual correctness without ground-truth labels.",
    }
