"""Deterministic ``EvaluatorPort`` implementation driven by versioned check specs.

The evaluator runs after provider execution. It receives the golden reference
from the orchestrator and never feeds anything back to routing.

Status semantics:

* failed/missing model response -> ``NOT_EVALUATED`` (no scores);
* no golden reference for the case -> ``NOT_EVALUATED`` (unscorable, not zero);
* reference/spec mismatch (case, dataset or rubric version) -> ``FAILED``;
* otherwise -> ``COMPLETED`` with one score per rubric dimension (``None`` where
  no check applies) and the codes of failed critical checks.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from llm_routing_eval.core import (
    BenchmarkCase,
    CallStatus,
    EvaluationResult,
    EvaluationStatus,
    GoldenReference,
    ModelResponse,
)

from .checks import CheckSuite, SafeCode, critical_failure_codes, run_checks, score_dimensions
from .rubric import Rubric

DETERMINISTIC_METHOD = "deterministic_checks"


class CaseEvaluationSpec(BaseModel):
    """Evaluator-only check specification for one held-out case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: SafeCode
    checks: CheckSuite


class DeterministicEvaluator:
    """Scores model answers against case-specific and rubric-wide checks."""

    def __init__(
        self,
        *,
        rubric: Rubric,
        dataset_version: str,
        specs: Mapping[str, CaseEvaluationSpec],
        evaluator_version: str,
    ) -> None:
        _Config(
            rubric=rubric,
            dataset_version=dataset_version,
            specs=dict(specs),
            evaluator_version=evaluator_version,
        )
        self._rubric = rubric
        self._dataset_version = dataset_version
        self._specs = dict(specs)
        self.evaluator_version = evaluator_version

    @property
    def rubric(self) -> Rubric:
        return self._rubric

    def _result(
        self,
        case: BenchmarkCase,
        *,
        run_id: str,
        trace_id: str,
        status: EvaluationStatus,
        scores: dict[str, float | None] | None = None,
        critical: tuple[str, ...] = (),
        reference: GoldenReference | None = None,
    ) -> EvaluationResult:
        return EvaluationResult(
            run_id=run_id,
            case_id=case.case_id,
            trace_id=trace_id,
            quality_scores=scores or {},
            critical_errors=critical,
            evaluation_method=DETERMINISTIC_METHOD,
            evaluator_version=self.evaluator_version,
            status=status,
            review_status=reference.verification_status.value if reference else None,
        )

    async def evaluate(
        self,
        case: BenchmarkCase,
        response: ModelResponse | None,
        reference: GoldenReference | None,
        *,
        run_id: str,
        trace_id: str,
    ) -> EvaluationResult:
        if response is None or response.status is not CallStatus.SUCCESS or reference is None:
            return self._result(
                case, run_id=run_id, trace_id=trace_id, status=EvaluationStatus.NOT_EVALUATED
            )
        spec = self._specs.get(case.case_id)
        if (
            spec is None
            or reference.case_id != case.case_id
            or reference.dataset_version != self._dataset_version
            or reference.rubric_version != self._rubric.version
        ):
            return self._result(
                case,
                run_id=run_id,
                trace_id=trace_id,
                status=EvaluationStatus.FAILED,
                reference=reference,
            )
        content = response.content or ""
        results = run_checks(self._rubric.global_checks.combined(spec.checks), content)
        return self._result(
            case,
            status=EvaluationStatus.COMPLETED,
            scores=score_dimensions(results, self._rubric.dimension_names),
            critical=critical_failure_codes(results),
            reference=reference,
            run_id=run_id,
            trace_id=trace_id,
        )


class _Config(BaseModel):
    """Construction-time validation: fail before a benchmark starts."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    rubric: Rubric
    dataset_version: SafeCode
    specs: dict[str, CaseEvaluationSpec]
    evaluator_version: SafeCode

    @model_validator(mode="after")
    def consistent(self) -> Self:
        names = set(self.rubric.dimension_names)
        for key, spec in self.specs.items():
            if key != spec.case_id:
                raise ValueError("SPEC_KEY_MISMATCH")
            if spec.checks.dimensions() - names:
                raise ValueError("SPEC_UNKNOWN_DIMENSION")
            global_codes = {check.code for check in self.rubric.global_checks.checks}
            if global_codes & {check.code for check in spec.checks.checks}:
                raise ValueError("SPEC_SHADOWS_GLOBAL_CHECK")
        return self
