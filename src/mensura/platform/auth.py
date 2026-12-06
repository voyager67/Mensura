"""Server-side Role-Based Access Control (RBAC) and immutable audit logging (Part D1)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from mensura.core.errors import MensuraError
from mensura.platform.db import MetadataStore


class Role(str, Enum):
    OWNER = "owner"
    ADMIN = "admin"
    RESEARCHER = "researcher"
    ANNOTATOR = "annotator"
    VIEWER = "viewer"
    SERVICE_ACCOUNT = "service_account"


class PermissionErrorMensura(MensuraError):
    """Raised when an actor lacks required RBAC permissions."""

    exit_code = 14
    code = "PERMISSION_DENIED"


_ROLE_PERMISSIONS: dict[Role, frozenset[str]] = {
    Role.OWNER: frozenset({"*"}),
    Role.ADMIN: frozenset(
        {
            "workspace:manage",
            "project:write",
            "project:read",
            "dataset:write",
            "dataset:read",
            "dataset:delete",
            "trace:write",
            "trace:read",
            "experiment:run",
            "experiment:read",
            "annotation:manage",
            "annotation:submit",
            "annotation:adjudicate",
            "monitor:write",
            "monitor:read",
            "export:run",
            "audit:read",
        }
    ),
    Role.RESEARCHER: frozenset(
        {
            "project:write",
            "project:read",
            "dataset:write",
            "dataset:read",
            "trace:write",
            "trace:read",
            "experiment:run",
            "experiment:read",
            "annotation:manage",
            "annotation:adjudicate",
            "monitor:write",
            "monitor:read",
            "export:run",
        }
    ),
    Role.ANNOTATOR: frozenset(
        {
            "project:read",
            "annotation:submit",
        }
    ),
    Role.VIEWER: frozenset(
        {
            "project:read",
            "dataset:read",
            "trace:read",
            "experiment:read",
            "monitor:read",
        }
    ),
    Role.SERVICE_ACCOUNT: frozenset(
        {
            "project:read",
            "dataset:write",
            "dataset:read",
            "trace:write",
            "trace:read",
            "experiment:run",
            "experiment:read",
            "monitor:write",
            "monitor:read",
        }
    ),
}


@dataclass(frozen=True)
class Actor:
    actor_id: str
    role: Role


def has_permission(actor: Actor, permission: str) -> bool:
    perms = _ROLE_PERMISSIONS.get(actor.role, frozenset())
    return "*" in perms or permission in perms


def require_permission(
    actor: Actor,
    permission: str,
    *,
    resource_type: str = "resource",
    resource_id: str = "*",
    audit_store: MetadataStore | None = None,
) -> None:
    """Enforce server-side RBAC and record an immutable audit event."""
    allowed = has_permission(actor, permission)
    if audit_store is not None:
        audit_store.record_audit_event(
            actor_id=actor.actor_id,
            actor_role=actor.role.value,
            action=permission,
            resource_type=resource_type,
            resource_id=resource_id,
            status="allowed" if allowed else "denied",
        )
    if not allowed:
        raise PermissionErrorMensura(
            f"Actor `{actor.actor_id}` (role={actor.role.value}) lacks required permission `{permission}`.",
            remedy="Request an authorized role from a workspace admin or owner.",
        )
