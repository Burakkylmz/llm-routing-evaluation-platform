"""Quality aggregation and explicit, versioned quality-first gates.

Dimensions, critical errors, coverage, abstentions and unscorable cases are
reported separately; nothing is blended into one score. A gate that has not
been validated by a domain expert can never permit a certification claim.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_routing_eval.core import EvaluationResult, EvaluationStatus, GoldenReference

from .checks import SafeCode

Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DimensionSummary(_Frozen):
    mean: Ratio | None
    samples: int = Field(ge=0)


class QualitySummary(_Frozen):
    case_count: int = Field(ge=0)
    completed: int = Field(ge=0)
    partial: int = Field(ge=0)  # judge abstained/failed; deterministic scores kept
    not_evaluated: int = Field(ge=0)  # failed/blocked call or no golden reference
    failed: int = Field(ge=0)  # evaluator error
    scored_cases: int = Field(ge=0)  # completed + partial
    coverage: Ratio | None  # scored_cases / case_count
    dimensions: dict[str, DimensionSummary]
    critical_error_cases: int = Field(ge=0)
    critical_error_rate: Ratio | None  # over scored cases
    critical_error_codes: dict[str, int]
    judge_calls_with_usage: int = Field(ge=0)
    judge_input_tokens: int | None
    judge_output_tokens: int | None
    verification_status: dict[str, int]

    @model_validator(mode="after")
    def counts_add_up(self) -> Self:
        if self.completed + self.partial + self.not_evaluated + self.failed != self.case_count:
            raise ValueError("QUALITY_COUNTS_INCONSISTENT")
        return self


def summarize_quality(
    evaluations: Sequence[EvaluationResult],
    *,
    references: Mapping[str, GoldenReference] | None = None,
) -> QualitySummary:
    """Aggregate one strategy's evaluations. Failures stay in the denominator."""
    statuses = Counter(item.status for item in evaluations)
    scored = [
        item
        for item in evaluations
        if item.status in (EvaluationStatus.COMPLETED, EvaluationStatus.PARTIAL)
    ]
    names = sorted({name for item in scored for name in item.quality_scores})
    dimensions: dict[str, DimensionSummary] = {}
    for name in names:
        values = [v for item in scored if (v := item.quality_scores.get(name)) is not None]
        dimensions[name] = DimensionSummary(
            mean=statistics.fmean(values) if values else None, samples=len(values)
        )
    critical_cases = [item for item in scored if item.critical_errors]
    codes = Counter(code for item in critical_cases for code in item.critical_errors)
    judged = [item.judge_usage for item in evaluations if item.judge_usage is not None]

    def token_total(field: str) -> int | None:
        values = [getattr(usage, field) for usage in judged]
        if not values or any(v is None for v in values):
            return None
        return int(sum(values))

    verification = Counter(
        references[item.case_id].verification_status.value
        if references and item.case_id in references
        else "NO_REFERENCE"
        for item in evaluations
    )
    case_count = len(evaluations)
    return QualitySummary(
        case_count=case_count,
        completed=statuses[EvaluationStatus.COMPLETED],
        partial=statuses[EvaluationStatus.PARTIAL],
        not_evaluated=statuses[EvaluationStatus.NOT_EVALUATED],
        failed=statuses[EvaluationStatus.FAILED],
        scored_cases=len(scored),
        coverage=len(scored) / case_count if case_count else None,
        dimensions=dimensions,
        critical_error_cases=len(critical_cases),
        critical_error_rate=len(critical_cases) / len(scored) if scored else None,
        critical_error_codes=dict(sorted(codes.items())),
        judge_calls_with_usage=len(judged),
        judge_input_tokens=token_total("input_tokens"),
        judge_output_tokens=token_total("output_tokens"),
        verification_status=dict(sorted(verification.items())),
    )


class GateStatus(StrEnum):
    ELIGIBLE = "ELIGIBLE"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class QualityGate(_Frozen):
    """Explicit thresholds; ``validated`` stays False until a domain expert signs off."""

    version: SafeCode
    validated: bool = False
    min_coverage: Ratio
    max_critical_error_rate: Ratio
    min_scored_cases: int = Field(ge=1)
    min_dimension_means: dict[SafeCode, Ratio]


class GateDecision(_Frozen):
    gate_version: SafeCode
    gate_validated: bool
    status: GateStatus
    failed_conditions: tuple[SafeCode, ...]
    # True only for a validated gate that passed. Otherwise results are descriptive.
    certification_claim_allowed: bool


def apply_gate(summary: QualitySummary, gate: QualityGate) -> GateDecision:
    """Quality-first eligibility before any cost/latency comparison (EV-05)."""
    insufficient: list[str] = []
    failed: list[str] = []
    if summary.scored_cases < gate.min_scored_cases:
        insufficient.append("TOO_FEW_SCORED_CASES")
    if summary.coverage is None or summary.coverage < gate.min_coverage:
        insufficient.append("COVERAGE_BELOW_MINIMUM")
    rate = summary.critical_error_rate
    if rate is not None and rate > gate.max_critical_error_rate:
        failed.append("CRITICAL_ERROR_RATE_ABOVE_MAXIMUM")
    for name, minimum in sorted(gate.min_dimension_means.items()):
        dimension = summary.dimensions.get(name)
        if dimension is None or dimension.mean is None:
            insufficient.append(f"DIMENSION_UNMEASURED/{name}"[:80])
        elif dimension.mean < minimum:
            failed.append(f"DIMENSION_BELOW_MINIMUM/{name}"[:80])
    if failed:
        status = GateStatus.NOT_ELIGIBLE
    elif insufficient:
        status = GateStatus.INSUFFICIENT_EVIDENCE
    else:
        status = GateStatus.ELIGIBLE
    return GateDecision(
        gate_version=gate.version,
        gate_validated=gate.validated,
        status=status,
        failed_conditions=tuple(failed + insufficient),
        certification_claim_allowed=gate.validated and status is GateStatus.ELIGIBLE,
    )
