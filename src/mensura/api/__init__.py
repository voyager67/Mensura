"""Optional FastAPI service and browser dashboard exports."""

from mensura.api.service import MAX_RECORDS, MAX_UPLOAD_BYTES, create_app

__all__ = ["MAX_RECORDS", "MAX_UPLOAD_BYTES", "create_app"]
