"""Evidence labels and feature/component status registry."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class EvidenceStatus(StrEnum):
    """Authoritative MENSURA evidence and maturity labels."""

    STABLE = "STABLE"
    EXPERIMENTAL = "EXPERIMENTAL"
    PLANNED = "PLANNED"
    UNAVAILABLE = "UNAVAILABLE"
    UNIDENTIFIED = "UNIDENTIFIED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class FeatureRegistration:
    """Metadata and validation status for a MENSURA subsystem or backend."""

    name: str
    milestone: str
    status: EvidenceStatus
    summary: str
    limitations: tuple[str, ...] = ()
    can_feed_downstream: bool = False


class FeatureRegistry:
    """In-memory registry of MENSURA components and their validation gates."""

    def __init__(self) -> None:
        self._items: dict[str, FeatureRegistration] = {}

    def register(self, reg: FeatureRegistration) -> None:
        self._items[reg.name] = reg

    def get(self, name: str) -> FeatureRegistration:
        if name not in self._items:
            raise KeyError(f"Unknown feature registration: {name}")
        return self._items[name]

    def list_all(self) -> list[FeatureRegistration]:
        return list(self._items.values())

    def as_dict(self) -> dict[str, dict[str, object]]:
        return {
            name: {
                "milestone": reg.milestone,
                "status": reg.status.value,
                "summary": reg.summary,
                "limitations": list(reg.limitations),
                "can_feed_downstream": reg.can_feed_downstream,
            }
            for name, reg in self._items.items()
        }


DEFAULT_REGISTRY = FeatureRegistry()
