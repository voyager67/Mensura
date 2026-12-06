"""Platform foundation exports (Workstream 1)."""

from mensura.platform.auth import Actor, PermissionErrorMensura, Role, has_permission, require_permission
from mensura.platform.db import MIGRATIONS, MetadataStore
from mensura.platform.jobs import JobManager, JobRecord, JobStatus
from mensura.platform.plugins import DEFAULT_PLUGIN_REGISTRY, PluginDescriptor, PluginRegistry

__all__ = [
    "Actor",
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
    "has_permission",
    "require_permission",
]
