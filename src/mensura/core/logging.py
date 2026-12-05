"""Structured JSON logging with run IDs and secret/path redaction."""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any

_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{15,})"
)
_ABS_PATH_PATTERN = re.compile(r"(/home/[^\s\"']+|/Users/[^\s\"']+|/working_dir/[^\s\"']+)")


def redact_text(value: str) -> str:
    """Redact potential API keys and absolute local filesystem paths."""
    cleaned = _SECRET_PATTERN.sub("[REDACTED_SECRET]", value)
    cleaned = _ABS_PATH_PATTERN.sub("[REDACTED_PATH]", cleaned)
    return cleaned


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_obj(v) for v in obj]
    return obj


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON with run_id and redaction."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self.run_id = run_id

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "run_id": getattr(record, "run_id", self.run_id),
            "message": redact_text(record.getMessage()),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload["fields"] = _sanitize_obj(extra_fields)
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, sort_keys=True)


def get_logger(name: str = "mensura", *, run_id: str | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return a logger configured with structured JSON formatting."""
    effective_run_id = run_id or uuid.uuid4().hex[:12]
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter(effective_run_id))
        logger.addHandler(handler)
        logger.propagate = False
    return logger
