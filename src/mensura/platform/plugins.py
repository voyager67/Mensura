"""Typed plugin registry for extensible MENSURA platform adapters and scorers (Part C8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PluginDescriptor:
    category: str  # IngestionAdapter, TraceImporter, Scorer, DriftDetector, ArtifactStore, Notifier
    name: str
    version: str
    handler: Any
    metadata: dict[str, Any]


class PluginRegistry:
    """Central registry for MENSURA plugin contracts."""

    def __init__(self) -> None:
        self._plugins: dict[tuple[str, str], PluginDescriptor] = {}

    def register(
        self,
        category: str,
        name: str,
        handler: Any,
        *,
        version: str = "1.0.0",
        metadata: dict[str, Any] | None = None,
    ) -> PluginDescriptor:
        desc = PluginDescriptor(
            category=category,
            name=name,
            version=version,
            handler=handler,
            metadata=dict(metadata or {}),
        )
        self._plugins[(category, name)] = desc
        return desc

    def get(self, category: str, name: str) -> PluginDescriptor:
        key = (category, name)
        if key not in self._plugins:
            raise KeyError(f"Plugin not registered: {category}/{name}")
        return self._plugins[key]

    def list_all(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cat, items in sorted(self._plugins.items()):
            for name, desc in sorted(items.items()):
                out.append({"category": cat, "name": name, "version": desc.version, "metadata": desc.metadata})
        return out

    def list_category(self, category: str) -> list[PluginDescriptor]:
        return [d for (cat, _), d in self._plugins.items() if cat == category]


DEFAULT_PLUGIN_REGISTRY = PluginRegistry()
