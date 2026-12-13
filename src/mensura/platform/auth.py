"""Server-side Authentication, Role-Based Access Control (RBAC), and immutable audit logging.

Security invariants:
- Caller-supplied role headers (e.g., X-Mensura-Role) are NEVER trusted.
- Identity-to-role mapping is controlled exclusively by a server-side AuthProvider
  (Bearer token verified in constant time via hmac.compare_digest).
- Network-facing `production` mode fails closed (HTTP 401) if no auth tokens are configured
  or if a request omits/forges a Bearer token.
- `local_dev` mode is explicitly separated and only allows unauthenticated local fallback
  when zero tokens are configured, defaulting to least-privilege non-admin access
  (admin/owner operations such as workspace management, dataset deletion, and audit-log
  inspection still require an authenticated admin/owner token).
"""

from __future__ import annotations

import hmac
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from mensura.core.errors import MensuraError
from mensura.platform.db import MetadataStore


class Role(StrEnum):
    OWNER = "owner"
    ADMIN = "admin"
    RESEARCHER = "researcher"
    ANNOTATOR = "annotator"
    VIEWER = "viewer"
    SERVICE_ACCOUNT = "service_account"


class AuthenticationErrorMensura(MensuraError):
    """Raised when a request lacks valid server-verified credentials (HTTP 401)."""

    exit_code = 13
    code = "UNAUTHENTICATED"


class PermissionErrorMensura(MensuraError):
    """Raised when an authenticated actor lacks required RBAC permissions (HTTP 403)."""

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
            "trace:delete",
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
            "annotation:submit",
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


class TokenAuthProvider:
    """Server-side Bearer token authentication provider using constant-time comparison."""

    def __init__(
        self,
        tokens: Mapping[str, Actor] | None = None,
        *,
        mode: str = "local_dev",
        local_dev_actor: Actor | None = None,
    ) -> None:
        if mode not in ("local_dev", "production"):
            raise ValueError(
                f"Unsupported deployment mode: {mode!r}. Expected 'local_dev' or 'production'."
            )
        self.mode = mode
        self._tokens: dict[str, Actor] = dict(tokens or {})
        # In local_dev mode without configured tokens, default to non-admin researcher
        # so single-user local exploration works while admin/owner routes stay protected.
        self._local_dev_actor = local_dev_actor or Actor(actor_id="local_dev", role=Role.RESEARCHER)

    @classmethod
    def from_env(cls, *, mode: str | None = None) -> TokenAuthProvider:
        resolved_mode = (mode or os.environ.get("MENSURA_MODE", "local_dev")).strip().lower()
        raw_json = os.environ.get("MENSURA_AUTH_TOKENS_JSON", "").strip()
        tokens: dict[str, Actor] = {}
        if raw_json:
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                raise ValueError(
                    "MENSURA_AUTH_TOKENS_JSON must be a JSON object mapping token -> {actor_id, role}."
                )
            for tok, spec in parsed.items():
                if not isinstance(tok, str) or not tok or not isinstance(spec, dict):
                    raise ValueError("Invalid token entry in MENSURA_AUTH_TOKENS_JSON.")
                tokens[tok] = Actor(actor_id=str(spec["actor_id"]), role=Role(str(spec["role"])))
        return cls(tokens=tokens, mode=resolved_mode)

    @property
    def is_enforced(self) -> bool:
        return self.mode == "production" or len(self._tokens) > 0

    def authenticate(
        self,
        authorization_header: str | None,
        *,
        audit_store: MetadataStore | None = None,
        resource_type: str = "api",
    ) -> Actor:
        """Resolve an Actor from a server-verified Authorization: Bearer <token> header."""
        header = (authorization_header or "").strip()

        if self.mode == "production" and not self._tokens:
            if audit_store is not None:
                audit_store.record_audit_event(
                    actor_id="anonymous",
                    actor_role="none",
                    action="authenticate",
                    resource_type=resource_type,
                    resource_id="*",
                    status="unauthenticated",
                    details={"reason": "production_auth_not_configured"},
                )
            raise AuthenticationErrorMensura(
                "Authentication provider is not configured for production mode.",
                remedy="Configure MENSURA_AUTH_TOKENS_JSON or pass a TokenAuthProvider to create_app().",
            )

        if header:
            if not header.lower().startswith("bearer "):
                if audit_store is not None:
                    audit_store.record_audit_event(
                        actor_id="anonymous",
                        actor_role="none",
                        action="authenticate",
                        resource_type=resource_type,
                        resource_id="*",
                        status="unauthenticated",
                        details={"reason": "malformed_authorization_header"},
                    )
                raise AuthenticationErrorMensura(
                    "Invalid Authorization header format; expected `Bearer <token>`.",
                    remedy="Provide a valid server-issued Bearer token.",
                )
            presented = header[7:].strip()
            for expected_tok, actor in self._tokens.items():
                if hmac.compare_digest(presented, expected_tok):
                    return actor
            if audit_store is not None:
                audit_store.record_audit_event(
                    actor_id="anonymous",
                    actor_role="none",
                    action="authenticate",
                    resource_type=resource_type,
                    resource_id="*",
                    status="unauthenticated",
                    details={"reason": "invalid_bearer_token"},
                )
            raise AuthenticationErrorMensura(
                "Invalid or expired Bearer token.",
                remedy="Supply a valid Bearer token configured on the MENSURA server.",
            )

        # No Authorization header provided
        if self.is_enforced:
            if audit_store is not None:
                audit_store.record_audit_event(
                    actor_id="anonymous",
                    actor_role="none",
                    action="authenticate",
                    resource_type=resource_type,
                    resource_id="*",
                    status="unauthenticated",
                    details={"reason": "missing_bearer_token"},
                )
            raise AuthenticationErrorMensura(
                "Missing Authorization: Bearer <token> header.",
                remedy="Authenticate with a valid server-issued Bearer token.",
            )

        return self._local_dev_actor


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
