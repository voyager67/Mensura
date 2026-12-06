"""MENSURA Shared Platform Foundation: SQLite/PostgreSQL-ready Metadata Store, Auth/RBAC, Jobs, Plugins."""

from mensura.platform.auth import (
    Actor,
    AuthenticationErrorMensura,
    PermissionErrorMensura,
    Role,
    TokenAuthProvider,
    has_permission,
    require_permission,
)
from mensura.platform.db import MIGRATIONS, MetadataStore
from mensura.platform.jobs import JobManager, JobRecord, JobStatus
from mensura.platform.plugins import DEFAULT_PLUGIN_REGISTRY, PluginDescriptor, PluginRegistry

__all__ = [
    "Actor",
    "AuthenticationErrorMensura",
    "DEFAULT_PLUGIN_REGISTRY",
    "JobManager",
    "JobRecord",
    "JobStatus",
    "MIGRATIONS",
    "MetadataStore",
    "PermissionErrorMensura",
    "PluginDescriptor",
    "PluginRegistry",
    "Role",
    "TokenAuthProvider",
    "has_permission",
    "require_permission",
]
