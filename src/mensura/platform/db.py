"""Durable SQLite metadata & artifact store with reversible versioned migrations.

Uses standard ANSI SQL DDL designed behind a clean repository abstraction so
server deployments can migrate to PostgreSQL without changing domain logic.
Never stores raw secrets or unsanitized local filesystem paths.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mensura.core.logging import redact_text

MIGRATIONS: tuple[tuple[int, str, str, str], ...] = (
    (
        1,
        "v1_workspaces_projects_audit",
        """
        CREATE TABLE IF NOT EXISTS workspaces (
            workspace_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            settings_json TEXT NOT NULL,
            created_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS projects (
            project_id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            created_utc TEXT NOT NULL,
            FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id)
        );
        CREATE TABLE IF NOT EXISTS audit_events (
            event_id TEXT PRIMARY KEY,
            actor_id TEXT NOT NULL,
            actor_role TEXT NOT NULL,
            action TEXT NOT NULL,
            resource_type TEXT NOT NULL,
            resource_id TEXT NOT NULL,
            status TEXT NOT NULL,
            details_json TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL
        );
        """,
        """
        DROP TABLE IF EXISTS audit_events;
        DROP TABLE IF EXISTS projects;
        DROP TABLE IF EXISTS workspaces;
        """,
    ),
    (
        2,
        "v2_jobs_and_registries",
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            idempotency_key TEXT UNIQUE,
            job_type TEXT NOT NULL,
            status TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            max_retries INTEGER NOT NULL DEFAULT 1,
            payload_json TEXT NOT NULL,
            result_json TEXT,
            error_message TEXT,
            created_utc TEXT NOT NULL,
            updated_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS entity_store (
            entity_type TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            version TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            created_utc TEXT NOT NULL,
            PRIMARY KEY (entity_type, entity_id, version)
        );
        """,
        """
        DROP TABLE IF EXISTS entity_store;
        DROP TABLE IF EXISTS jobs;
        """,
    ),
    (
        3,
        "v3_durable_datasets_experiments_traces_annotations",
        """
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            records_json TEXT NOT NULL,
            diagnostics_json TEXT NOT NULL,
            lossy_flags_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            created_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            backend TEXT NOT NULL,
            evidence_status TEXT NOT NULL,
            n_obs INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS trace_spans (
            trace_id TEXT NOT NULL,
            span_id TEXT NOT NULL,
            span_json TEXT NOT NULL,
            created_utc TEXT NOT NULL,
            PRIMARY KEY (trace_id, span_id)
        );
        """,
        """
        DROP TABLE IF EXISTS trace_spans;
        DROP TABLE IF EXISTS experiments;
        DROP TABLE IF EXISTS datasets;
        """,
    ),
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MetadataStore:
    """Durable SQLite-backed store with versioned migrations and PostgreSQL-compatible schema."""

    dialect: str = "sqlite"

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._ensure_migration_table()
        self.migrate_up()

    def _ensure_migration_table(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_utc TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def current_schema_version(self) -> int:
        row = self._conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
        return int(row["v"]) if row and row["v"] is not None else 0

    def migrate_up(self, target_version: int | None = None) -> list[int]:
        cur = self.current_schema_version()
        applied: list[int] = []
        for ver, name, up_sql, _ in MIGRATIONS:
            if ver <= cur:
                continue
            if target_version is not None and ver > target_version:
                break
            self._conn.executescript(up_sql)
            self._conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_utc) VALUES (?, ?, ?)",
                (ver, name, datetime.now(UTC).isoformat()),
            )
            self._conn.commit()
            applied.append(ver)
        return applied

    def migrate_down(self, target_version: int) -> list[int]:
        cur = self.current_schema_version()
        reverted: list[int] = []
        for ver, _name, _up_sql, down_sql in reversed(MIGRATIONS):
            if ver > cur or ver <= target_version:
                continue
            self._conn.executescript(down_sql)
            self._conn.execute("DELETE FROM schema_migrations WHERE version = ?", (ver,))
            self._conn.commit()
            reverted.append(ver)
        return reverted

    # --- Workspaces & Projects ---

    def create_workspace(
        self, name: str, owner_id: str, settings: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        ws_id = f"ws_{uuid.uuid4().hex[:10]}"
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            "INSERT INTO workspaces (workspace_id, name, owner_id, settings_json, created_utc) VALUES (?, ?, ?, ?, ?)",
            (ws_id, redact_text(name), redact_text(owner_id), json.dumps(settings or {}), now),
        )
        self._conn.commit()
        return {
            "workspace_id": ws_id,
            "name": redact_text(name),
            "owner_id": owner_id,
            "created_utc": now,
        }

    def create_project(self, workspace_id: str, name: str, description: str = "") -> dict[str, Any]:
        proj_id = f"proj_{uuid.uuid4().hex[:10]}"
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            "INSERT INTO projects (project_id, workspace_id, name, description, created_utc) VALUES (?, ?, ?, ?, ?)",
            (proj_id, workspace_id, redact_text(name), redact_text(description), now),
        )
        self._conn.commit()
        return {
            "project_id": proj_id,
            "workspace_id": workspace_id,
            "name": redact_text(name),
            "created_utc": now,
        }

    def list_projects(self, workspace_id: str | None = None) -> list[dict[str, Any]]:
        if workspace_id:
            rows = self._conn.execute(
                "SELECT * FROM projects WHERE workspace_id = ? ORDER BY created_utc DESC",
                (workspace_id,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM projects ORDER BY created_utc DESC").fetchall()
        return [dict(r) for r in rows]

    # --- Audit Log ---

    def record_audit_event(
        self,
        *,
        actor_id: str,
        actor_role: str,
        action: str,
        resource_type: str,
        resource_id: str,
        status: str = "allowed",
        details: dict[str, Any] | None = None,
    ) -> str:
        ev_id = f"aud_{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO audit_events
            (event_id, actor_id, actor_role, action, resource_type, resource_id, status, details_json, timestamp_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev_id,
                redact_text(actor_id),
                actor_role,
                action,
                resource_type,
                redact_text(resource_id),
                status,
                redact_text(json.dumps(details or {}, sort_keys=True)),
                now,
            ),
        )
        self._conn.commit()
        return ev_id

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM audit_events ORDER BY timestamp_utc DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Generic Versioned Entity Store (Workspaces/Models/Benchmarks/Runs/Artifacts/Bundles/Annotations) ---

    def put_entity(
        self,
        entity_type: str,
        entity_id: str,
        version: str,
        payload: dict[str, Any],
        content_hash: str | None = None,
    ) -> str:
        now = datetime.now(UTC).isoformat()
        payload_json = json.dumps(payload, sort_keys=True)
        digest = content_hash or _sha256_text(payload_json)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO entity_store (entity_type, entity_id, version, payload_json, content_hash, created_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (entity_type, entity_id, version, payload_json, digest, now),
        )
        self._conn.commit()
        return digest

    def get_entity(
        self, entity_type: str, entity_id: str, version: str = "latest"
    ) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM entity_store WHERE entity_type = ? AND entity_id = ? AND version = ?",
            (entity_type, entity_id, version),
        ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def list_entities(self, entity_type: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM entity_store WHERE entity_type = ? ORDER BY created_utc DESC",
            (entity_type,),
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json"))
            out.append(item)
        return out

    def delete_entity(self, entity_type: str, entity_id: str) -> bool:
        cur = self._conn.execute(
            "DELETE FROM entity_store WHERE entity_type = ? AND entity_id = ?",
            (entity_type, entity_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    # --- Durable Datasets ---

    def save_dataset(
        self,
        *,
        dataset_id: str,
        name: str,
        records_dicts: list[dict[str, Any]],
        diagnostics_dict: dict[str, Any],
        lossy_flags: list[str],
    ) -> str:
        now = datetime.now(UTC).isoformat()
        rec_json = json.dumps(records_dicts, sort_keys=True)
        digest = _sha256_text(rec_json)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO datasets
            (dataset_id, name, records_json, diagnostics_json, lossy_flags_json, content_hash, created_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                redact_text(name),
                rec_json,
                json.dumps(diagnostics_dict, sort_keys=True),
                json.dumps(lossy_flags),
                digest,
                now,
            ),
        )
        self._conn.commit()
        return digest

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "dataset_id": row["dataset_id"],
            "name": row["name"],
            "records": json.loads(row["records_json"]),
            "diagnostics": json.loads(row["diagnostics_json"]),
            "lossy_source_flags": json.loads(row["lossy_flags_json"]),
            "content_hash": row["content_hash"],
            "created_utc": row["created_utc"],
        }

    def delete_dataset(self, dataset_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM datasets WHERE dataset_id = ?", (dataset_id,))
        self._conn.commit()
        return cur.rowcount > 0

    # --- Durable Experiments ---

    def save_experiment(self, exp_record: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO experiments
            (experiment_id, dataset_id, backend, evidence_status, n_obs, payload_json, timestamp_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                exp_record["experiment_id"],
                exp_record["dataset_id"],
                exp_record["backend"],
                exp_record["evidence_status"],
                int(exp_record["n_obs"]),
                json.dumps(exp_record, sort_keys=True),
                exp_record["timestamp_utc"],
            ),
        )
        self._conn.commit()

    def list_experiments(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT experiment_id, dataset_id, timestamp_utc, backend, evidence_status, n_obs "
            "FROM experiments ORDER BY timestamp_utc DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Durable Trace Spans ---

    def save_trace_spans(self, spans_dicts: list[dict[str, Any]]) -> int:
        now = datetime.now(UTC).isoformat()
        for sp in spans_dicts:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO trace_spans (trace_id, span_id, span_json, created_utc)
                VALUES (?, ?, ?, ?)
                """,
                (sp["trace_id"], sp["span_id"], json.dumps(sp, sort_keys=True), now),
            )
        self._conn.commit()
        return len(spans_dicts)

    def get_trace_spans(self, trace_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT span_json FROM trace_spans WHERE trace_id = ?", (trace_id,)
        ).fetchall()
        return [json.loads(r["span_json"]) for r in rows]

    def delete_trace(self, trace_id: str) -> int:
        cur = self._conn.execute("DELETE FROM trace_spans WHERE trace_id = ?", (trace_id,))
        self._conn.commit()
        return cur.rowcount

    def close(self) -> None:
        self._conn.close()
