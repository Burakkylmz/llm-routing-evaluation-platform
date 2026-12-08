"""Expert-review workflow: verification status is derived from review records.

A case is ``EXPERT_VERIFIED`` only when enough distinct banking experts approved
the current rubric version and no expert objection is open. Approvals by other
roles never count. Reviewer identities are pseudonymous codes, never names.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from typing import Annotated, NamedTuple

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from llm_routing_eval.core import VerificationStatus

from .taxonomy import Severity

EXPERT_ROLE = "banking_expert"
REQUIRED_EXPERT_APPROVALS: dict[Severity, int] = {
    Severity.CRITICAL: 2,
    Severity.MAJOR: 1,
    Severity.MINOR: 1,
}


class ReviewDecision(StrEnum):
    APPROVE = "APPROVE"
    REQUEST_CHANGES = "REQUEST_CHANGES"
    REJECT = "REJECT"


class ReviewRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    reviewer_ref: Annotated[str, Field(pattern=r"^[a-z0-9-]{3,40}$")]
    reviewer_role: Annotated[str, Field(pattern=r"^[a-z_]{3,40}$")]
    decision: ReviewDecision
    reviewed_at: AwareDatetime
    rubric_version: Annotated[str, Field(min_length=1, max_length=80)]


class ReviewOutcome(NamedTuple):
    status: VerificationStatus
    expert_approvals: int
    open_objections: int
    latest_expert_approval: datetime | None


def resolve_verification(
    reviews: Sequence[ReviewRecord], *, severity: Severity, rubric_version: str
) -> ReviewOutcome:
    """Each expert's latest decision on this rubric version counts once."""
    latest: dict[str, ReviewRecord] = {}
    for record in sorted(reviews, key=lambda r: r.reviewed_at):
        if record.reviewer_role == EXPERT_ROLE and record.rubric_version == rubric_version:
            latest[record.reviewer_ref] = record
    approvals = [r for r in latest.values() if r.decision is ReviewDecision.APPROVE]
    objections = len(latest) - len(approvals)
    if not reviews:
        status = VerificationStatus.UNREVIEWED
    elif objections == 0 and len(approvals) >= REQUIRED_EXPERT_APPROVALS[severity]:
        status = VerificationStatus.EXPERT_VERIFIED
    else:
        status = VerificationStatus.REVIEW_PENDING
    return ReviewOutcome(
        status=status,
        expert_approvals=len(approvals),
        open_objections=objections,
        latest_expert_approval=max((r.reviewed_at for r in approvals), default=None),
    )
