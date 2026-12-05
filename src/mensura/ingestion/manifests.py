"""SHA-256 checksums and immutable dataset/artifact manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mensura.core.errors import IngestionError
from mensura.schema.versions import SCHEMA_VERSION_V1


def sha256_file(path: str | Path, chunk_size: int = 65536) -> str:
    """Compute hex SHA-256 checksum of a file."""
    p = Path(path)
    if not p.exists():
        raise IngestionError(
            f"Cannot hash missing file: {p.name}",
            remedy="Ensure the target artifact exists before generating a manifest.",
        )
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class FileChecksum(BaseModel):
    """Single file integrity entry using relative path only (no absolute local paths)."""

    relative_path: str
    sha256: str
    size_bytes: int

    class Config:
        extra = "forbid"


class DatasetManifest(BaseModel):
    """Immutable manifest for datasets, fixtures, or derived artifacts."""

    manifest_version: str = Field(default="1.0.0")
    schema_version: str = Field(default=SCHEMA_VERSION_V1)
    name: str
    license: str
    created_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_description: str
    contains_item_text: bool = Field(
        default=False,
        description="Must be False for restricted benchmarks (MMLU, GSM8K, AI2 ARC).",
    )
    gated_source: bool = Field(default=False)
    record_count: int = Field(default=0, ge=0)
    files: list[FileChecksum] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    class Config:
        extra = "forbid"

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.dict(), indent=2, sort_keys=True), encoding="utf-8")
        return p

    @classmethod
    def read(cls, path: str | Path) -> "DatasetManifest":
        p = Path(path)
        if not p.exists():
            raise IngestionError(
                f"Manifest file not found: {p.name}",
                remedy="Generate or provide a valid manifest JSON file.",
            )
        raw: Any = json.loads(p.read_text(encoding="utf-8"))
        return cls(**raw)


def build_manifest(
    *,
    name: str,
    license_id: str,
    source_description: str,
    root_dir: str | Path,
    file_paths: list[str | Path],
    record_count: int = 0,
    contains_item_text: bool = False,
    gated_source: bool = False,
    notes: list[str] | None = None,
) -> DatasetManifest:
    """Create a DatasetManifest with SHA-256 checksums relative to root_dir."""
    root = Path(root_dir).resolve()
    entries: list[FileChecksum] = []
    for fp in file_paths:
        p = Path(fp).resolve()
        try:
            rel = str(p.relative_to(root))
        except ValueError:
            rel = p.name
        entries.append(
            FileChecksum(
                relative_path=rel,
                sha256=sha256_file(p),
                size_bytes=p.stat().st_size,
            )
        )
    return DatasetManifest(
        name=name,
        license=license_id,
        source_description=source_description,
        contains_item_text=contains_item_text,
        gated_source=gated_source,
        record_count=record_count,
        files=entries,
        notes=notes or [],
    )


def verify_manifest(manifest: DatasetManifest, root_dir: str | Path) -> list[str]:
    """Verify all files listed in a manifest; returns list of mismatch errors (empty if valid)."""
    root = Path(root_dir).resolve()
    errors: list[str] = []
    for entry in manifest.files:
        target = root / entry.relative_path
        if not target.exists():
            errors.append(f"Missing file: {entry.relative_path}")
            continue
        actual_hash = sha256_file(target)
        if actual_hash != entry.sha256:
            errors.append(
                f"Checksum mismatch for {entry.relative_path}: expected {entry.sha256}, got {actual_hash}"
            )
    return errors
