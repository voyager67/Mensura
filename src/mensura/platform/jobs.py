"""Idempotent local job execution framework with states, retries, and cancellation (Part C5)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobRecord:
    job_id: str
    job_type: str
    idempotency_key: str | None
    status: JobStatus = JobStatus.QUEUED
    attempts: int = 0
    max_retries: int = 1
    result: Any = None
    error: str | None = None
    progress_events: list[str] = field(default_factory=list)
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "idempotency_key": self.idempotency_key,
            "status": self.status.value,
            "attempts": self.attempts,
            "max_retries": self.max_retries,
            "error": self.error,
            "progress_events": list(self.progress_events),
            "created_utc": self.created_utc,
            "updated_utc": self.updated_utc,
        }


class JobManager:
    """In-process deterministic job manager with idempotency keys, retries, and cancellation."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._by_key: dict[str, str] = {}

    def submit(
        self,
        job_type: str,
        fn: Callable[[], Any],
        *,
        idempotency_key: str | None = None,
        max_retries: int = 1,
    ) -> JobRecord:
        if idempotency_key is not None and idempotency_key in self._by_key:
            return self._jobs[self._by_key[idempotency_key]]

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        rec = JobRecord(
            job_id=job_id,
            job_type=job_type,
            idempotency_key=idempotency_key,
            max_retries=max(1, max_retries),
        )
        self._jobs[job_id] = rec
        if idempotency_key is not None:
            self._by_key[idempotency_key] = job_id

        for attempt in range(1, rec.max_retries + 1):
            if rec.status == JobStatus.CANCELLED:
                return rec
            rec.status = JobStatus.RUNNING
            rec.attempts = attempt
            rec.progress_events.append(f"attempt_{attempt}_started")
            rec.updated_utc = datetime.now(timezone.utc).isoformat()
            try:
                rec.result = fn()
                rec.status = JobStatus.SUCCEEDED
                rec.progress_events.append(f"attempt_{attempt}_succeeded")
                rec.updated_utc = datetime.now(timezone.utc).isoformat()
                return rec
            except Exception as exc:
                rec.error = str(exc)
                rec.progress_events.append(f"attempt_{attempt}_failed")
                rec.updated_utc = datetime.now(timezone.utc).isoformat()
                if attempt >= rec.max_retries:
                    rec.status = JobStatus.FAILED
        return rec

    def cancel(self, job_id: str) -> JobRecord:
        rec = self._jobs[job_id]
        if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            rec.status = JobStatus.CANCELLED
            rec.progress_events.append("cancelled")
            rec.updated_utc = datetime.now(timezone.utc).isoformat()
        return rec

    def get(self, job_id: str) -> JobRecord:
        return self._jobs[job_id]

    def list_jobs(self) -> list[JobRecord]:
        return list(self._jobs.values())
