"""B6 HumanReview: Blind human annotation, balanced assignment, adjudication, and pseudonymous export.

Protects blind assignments so annotators never see hidden model identities, peer responses,
or gold answers before submission. Pseudonymizes annotator IDs in all exports.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from mensura.core.config import make_rng
from mensura.core.errors import MensuraError
from mensura.schema.records import OutcomeType, ScoreRecord


def pseudonymize_annotator(annotator_id: str, salt: str = "mensura-anon-v1") -> str:
    digest = hashlib.sha256(f"{salt}:{annotator_id}".encode()).hexdigest()[:12]
    return f"anon_{digest}"


@dataclass(frozen=True)
class AnnotationTask:
    task_id: str
    item_id: str
    system_id: str  # Hidden during blind annotation!
    prompt_preview: str
    output_preview: str
    rubric_version: str
    gold_label: float | None = None  # Hidden during blind annotation!
    is_gold_check: bool = False


@dataclass(frozen=True)
class Assignment:
    assignment_id: str
    task_id: str
    annotator_id: str
    randomization_seed: int
    presentation_order: int = 0


@dataclass(frozen=True)
class AnnotatorResponse:
    assignment_id: str
    task_id: str
    annotator_id: str
    score: float
    rationale: str = ""
    submitted_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True)
class AdjudicationDecision:
    decision_id: str
    task_id: str
    reviewer_id: str
    final_score: float
    reason_code: str
    original_responses: tuple[AnnotatorResponse, ...]
    decided_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class AnnotationWorkspace:
    """Auditable blind human annotation and adjudication project workspace."""

    def __init__(
        self, project_id: str, benchmark_id: str, metric_name: str, rubric_version: str
    ) -> None:
        self.project_id = project_id
        self.benchmark_id = benchmark_id
        self.metric_name = metric_name
        self.rubric_version = rubric_version
        self.tasks: dict[str, AnnotationTask] = {}
        self.assignments: dict[str, Assignment] = {}
        self.responses: dict[str, AnnotatorResponse] = {}  # keyed by assignment_id (idempotent!)
        self.adjudications: dict[str, AdjudicationDecision] = {}
        self.audit_log: list[dict[str, Any]] = []

    def add_tasks(self, tasks: Sequence[AnnotationTask]) -> None:
        for t in tasks:
            self.tasks[t.task_id] = t

    def create_balanced_assignments(
        self,
        annotator_ids: Sequence[str],
        *,
        overlap_per_task: int = 1,
        seed: int = 42,
    ) -> list[Assignment]:
        """Randomly assign tasks with balanced workload and no duplicate annotator per task."""
        if not annotator_ids:
            raise ValueError("annotator_ids must be non-empty.")
        if overlap_per_task > len(annotator_ids):
            raise ValueError("overlap_per_task cannot exceed number of annotators.")

        rng = make_rng(seed)
        workload: dict[str, int] = {a: 0 for a in annotator_ids}
        created: list[Assignment] = []
        task_ids = sorted(self.tasks.keys())
        perm_tasks = [task_ids[int(i)] for i in rng.permutation(len(task_ids))]

        for order_idx, tid in enumerate(perm_tasks):
            # Pick lowest-workload distinct annotators with randomized tie-breaking
            ordered_ann = sorted(annotator_ids, key=lambda a: (workload[a], float(rng.random())))
            chosen = ordered_ann[:overlap_per_task]
            for ann in chosen:
                aid = f"asgn_{uuid.uuid4().hex[:10]}"
                asgn = Assignment(
                    assignment_id=aid,
                    task_id=tid,
                    annotator_id=ann,
                    randomization_seed=seed,
                    presentation_order=order_idx,
                )
                self.assignments[aid] = asgn
                workload[ann] += 1
                created.append(asgn)
        return created

    def get_blind_task_view(self, assignment_id: str, requester_id: str) -> dict[str, Any]:
        """Return strictly blinded task view hiding model identity, gold labels, and peer responses."""
        asgn = self.assignments.get(assignment_id)
        if asgn is None or asgn.annotator_id != requester_id:
            raise MensuraError(
                f"Unauthorized or unknown assignment {assignment_id!r} for annotator {requester_id!r}.",
                remedy="Annotators may only view their own active assignments.",
            )
        task = self.tasks[asgn.task_id]
        return {
            "assignment_id": asgn.assignment_id,
            "task_id": task.task_id,
            "item_id": task.item_id,
            "rubric_version": task.rubric_version,
            "prompt_preview": task.prompt_preview,
            "output_preview": task.output_preview,
            # Explicitly omitted: system_id, gold_label, peer responses!
        }

    def submit_response(
        self, assignment_id: str, annotator_id: str, score: float, rationale: str = ""
    ) -> AnnotatorResponse:
        """Idempotent response submission (prevents duplicate submissions on reconnect)."""
        asgn = self.assignments.get(assignment_id)
        if asgn is None or asgn.annotator_id != annotator_id:
            raise MensuraError("Unauthorized assignment submission.")
        if assignment_id in self.responses:
            return self.responses[assignment_id]
        resp = AnnotatorResponse(
            assignment_id=assignment_id,
            task_id=asgn.task_id,
            annotator_id=annotator_id,
            score=float(score),
            rationale=rationale,
        )
        self.responses[assignment_id] = resp
        self.audit_log.append(
            {
                "event": "response_submitted",
                "assignment_id": assignment_id,
                "task_id": asgn.task_id,
                "annotator_pseudonym": pseudonymize_annotator(annotator_id),
            }
        )
        return resp

    def disagreement_queue(self, tol: float = 1e-6) -> list[str]:
        """Return task_ids where multiple annotators disagreed beyond `tol`."""
        by_task: dict[str, list[float]] = {}
        for r in self.responses.values():
            by_task.setdefault(r.task_id, []).append(r.score)
        return sorted(
            tid for tid, vals in by_task.items() if len(vals) >= 2 and (max(vals) - min(vals)) > tol
        )

    def adjudicate(
        self, task_id: str, reviewer_id: str, final_score: float, reason_code: str
    ) -> AdjudicationDecision:
        """Record blind adjudication while preserving all original annotator responses and audit trail."""
        orig = tuple(r for r in self.responses.values() if r.task_id == task_id)
        dec = AdjudicationDecision(
            decision_id=f"adj_{uuid.uuid4().hex[:10]}",
            task_id=task_id,
            reviewer_id=pseudonymize_annotator(reviewer_id),
            final_score=float(final_score),
            reason_code=reason_code,
            original_responses=orig,
        )
        self.adjudications[task_id] = dec
        self.audit_log.append(
            {
                "event": "task_adjudicated",
                "task_id": task_id,
                "reviewer_pseudonym": dec.reviewer_id,
                "reason_code": reason_code,
                "n_original_responses": len(orig),
            }
        )
        return dec

    def export_pseudonymous_score_records(
        self, *, outcome_type: OutcomeType = OutcomeType.CONTINUOUS
    ) -> list[ScoreRecord]:
        """Materialize pseudonymized human labels into canonical ScoreRecord v1 for JudgeLab/PPI."""
        records: list[ScoreRecord] = []
        for resp in self.responses.values():
            task = self.tasks[resp.task_id]
            pseudo = pseudonymize_annotator(resp.annotator_id)
            score_val = (
                self.adjudications[resp.task_id].final_score
                if resp.task_id in self.adjudications
                else resp.score
            )
            records.append(
                ScoreRecord(
                    benchmark_id=self.benchmark_id,
                    metric_name=self.metric_name,
                    system_id=task.system_id,
                    item_id=task.item_id,
                    template_id=task.rubric_version,
                    run_id=None,
                    judge_id=pseudo,
                    score=float(score_val),
                    outcome_type=outcome_type,
                    is_gold_label=True,
                    source_harness="mensura_human_review",
                    source_record_id=f"assignment:{resp.assignment_id}",
                    lossy_source_flags=["human_review_no_generation_run_id"],
                )
            )
        return records
