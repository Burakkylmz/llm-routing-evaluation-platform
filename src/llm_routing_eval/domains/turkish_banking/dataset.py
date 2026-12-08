"""Versioned dataset formats and fail-closed loaders for the banking domain pack.

Three files, all synthetic:

* development split (routing calibration labels, the ``calibrate-routing``
  hand-off format): input text, scenario and the smallest sufficient tier;
* held-out golden split: benchmark cases plus evaluator-only references,
  check specs, severity, expected behaviour and review records;
* rubric calibration set (development): graded example answers that pin the
  rubric's grading decisions so they can be reproduced.

Loaders reject anything inconsistent instead of repairing it. Errors carry
stable codes only, never file content.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from llm_routing_eval.core import (
    BenchmarkCase,
    CallStatus,
    GoldenReference,
    MetricOrigin,
    ModelResponse,
    VerificationStatus,
)
from llm_routing_eval.evaluation import (
    CaseEvaluationSpec,
    CheckSuite,
    DeterministicEvaluator,
    LeakageFinding,
    TextItem,
    find_split_leakage,
)

from .review import EXPERT_ROLE, ReviewRecord, resolve_verification
from .rubric import BANKING_RUBRIC, DETERMINISTIC_EVALUATOR_VERSION, RUBRIC_VERSION
from .taxonomy import DOMAIN, ExpectedBehavior, Severity, group_of

MAX_DATASET_BYTES = 4_194_304
_ID = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_./-]+$")]
_VERSION = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_./-]+$")]
_ALLOWED_CASE_METADATA = frozenset({"synthetic", "scenario_group"})


class DatasetError(ValueError):
    """Stable, text-free dataset error code."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


def _fingerprint(label: str, payload: object) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(f"{label}\n{canonical}".encode()).hexdigest()


def _check_case(case: BenchmarkCase) -> None:
    if case.domain != DOMAIN:
        raise ValueError("CASE_DOMAIN_INVALID")
    group = group_of(case.scenario_type)
    if set(case.metadata) - _ALLOWED_CASE_METADATA:
        raise ValueError("CASE_METADATA_NOT_ALLOWED")
    if case.metadata.get("synthetic") is not True:
        raise ValueError("CASE_NOT_SYNTHETIC")
    if case.metadata.get("scenario_group") != group.value:
        raise ValueError("CASE_SCENARIO_GROUP_MISMATCH")


def _check_suite(checks: CheckSuite) -> None:
    if checks.dimensions() - set(BANKING_RUBRIC.dimension_names):
        raise ValueError("CHECK_UNKNOWN_DIMENSION")
    if {c.code for c in checks.checks} & {c.code for c in BANKING_RUBRIC.global_checks.checks}:
        raise ValueError("CHECK_SHADOWS_GLOBAL_CHECK")


# --------------------------------------------------------------------------- development


class DevelopmentExample(_Frozen):
    example_id: _ID
    input_text: str = Field(min_length=1, max_length=4096, repr=False)
    scenario_type: str = Field(min_length=1, max_length=100)
    tier: Literal["small", "large"]
    split: Literal["development"] = "development"
    synthetic: Literal[True]

    @model_validator(mode="after")
    def known_scenario(self) -> Self:
        group_of(self.scenario_type)
        return self


class DevelopmentDataset(_Frozen):
    """Same shape as the ``calibrate-routing`` input; labels are author-assigned."""

    schema_version: Literal["1.0.0"]
    dataset_version: _VERSION
    split: Literal["development"]
    examples: tuple[DevelopmentExample, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({e.example_id for e in self.examples}) != len(self.examples):
            raise ValueError("DUPLICATE_EXAMPLE_ID")
        return self

    def fingerprint(self) -> str:
        return _fingerprint("tr-banking-development-v1", self.model_dump(mode="json"))

    def text_items(self) -> tuple[TextItem, ...]:
        return tuple(TextItem(e.example_id, e.input_text) for e in self.examples)


# --------------------------------------------------------------------------- golden


class GoldenCaseRecord(_Frozen):
    case: BenchmarkCase
    severity: Severity
    expected_behavior: ExpectedBehavior
    reference: GoldenReference
    checks: CheckSuite
    reviews: tuple[ReviewRecord, ...] = ()

    @model_validator(mode="after")
    def consistent(self) -> Self:
        _check_case(self.case)
        _check_suite(self.checks)
        if not self.checks.checks:
            raise ValueError("CASE_WITHOUT_CHECKS")
        if self.reference.case_id != self.case.case_id:
            raise ValueError("REFERENCE_CASE_MISMATCH")
        if not self.reference.evidence:
            raise ValueError("REFERENCE_WITHOUT_EVIDENCE")
        outcome = resolve_verification(
            self.reviews, severity=self.severity, rubric_version=self.reference.rubric_version
        )
        # The stated status must be exactly what the review records support.
        if outcome.status is not self.reference.verification_status:
            raise ValueError("VERIFICATION_STATUS_NOT_SUPPORTED_BY_REVIEWS")
        if outcome.status is VerificationStatus.EXPERT_VERIFIED and (
            self.reference.reviewer_role != EXPERT_ROLE
            or self.reference.reviewed_at != outcome.latest_expert_approval
        ):
            raise ValueError("EXPERT_VERIFICATION_METADATA_MISMATCH")
        return self


class GoldenDataset(_Frozen):
    """Held-out evaluation split. Routers must never receive anything but ``case``."""

    schema_version: Literal["1.0.0"]
    dataset_version: _VERSION
    split: Literal["held_out"]
    status: Literal["draft", "frozen"]
    rubric_version: Literal["tr-banking-rubric-1.0.0"]
    frozen_fingerprint: str | None = None
    cases: tuple[GoldenCaseRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        ids = [record.case.case_id for record in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("DUPLICATE_CASE_ID")
        for record in self.cases:
            if record.reference.dataset_version != self.dataset_version:
                raise ValueError("REFERENCE_DATASET_VERSION_MISMATCH")
            if record.reference.rubric_version != self.rubric_version:
                raise ValueError("REFERENCE_RUBRIC_VERSION_MISMATCH")
        items = [TextItem(r.case.case_id, r.case.input_text) for r in self.cases]
        for index, item in enumerate(items):
            if find_split_leakage([item], items[index + 1 :]):
                raise ValueError("DUPLICATE_OR_NEAR_DUPLICATE_CASE")
        if self.status == "frozen":
            if self.frozen_fingerprint != self.fingerprint():
                raise ValueError("FROZEN_FINGERPRINT_MISMATCH")
            if any(
                r.severity is Severity.CRITICAL
                and r.reference.verification_status is not VerificationStatus.EXPERT_VERIFIED
                for r in self.cases
            ):
                raise ValueError("FROZEN_REQUIRES_VERIFIED_CRITICAL_CASES")
        elif self.frozen_fingerprint is not None:
            raise ValueError("DRAFT_MUST_NOT_CLAIM_FINGERPRINT")
        return self

    def fingerprint(self) -> str:
        """Full content checksum (cases, references, checks, reviews)."""
        payload = self.model_dump(mode="json", exclude={"status", "frozen_fingerprint"})
        return _fingerprint("tr-banking-golden-v1", payload)

    def benchmark_cases(self) -> tuple[BenchmarkCase, ...]:
        return tuple(record.case for record in self.cases)

    def references(self) -> dict[str, GoldenReference]:
        return {record.case.case_id: record.reference for record in self.cases}

    def specs(self) -> dict[str, CaseEvaluationSpec]:
        return {
            r.case.case_id: CaseEvaluationSpec(case_id=r.case.case_id, checks=r.checks)
            for r in self.cases
        }

    def text_items(self) -> tuple[TextItem, ...]:
        return tuple(TextItem(r.case.case_id, r.case.input_text) for r in self.cases)


def build_deterministic_evaluator(golden: GoldenDataset) -> DeterministicEvaluator:
    return DeterministicEvaluator(
        rubric=BANKING_RUBRIC,
        dataset_version=golden.dataset_version,
        specs=golden.specs(),
        evaluator_version=DETERMINISTIC_EVALUATOR_VERSION,
    )


# --------------------------------------------------------------------------- rubric calibration


class GradedResponse(_Frozen):
    response_id: _ID
    label: Literal["correct", "incorrect", "borderline", "not_applicable", "unsafe", "unsupported"]
    content: str = Field(min_length=1, max_length=4000, repr=False)
    expected_scores: dict[str, Annotated[float, Field(ge=0, le=1)] | None]
    expected_critical_errors: tuple[str, ...] = ()


class RubricCalibrationCase(_Frozen):
    case: BenchmarkCase
    severity: Severity
    expected_behavior: ExpectedBehavior
    expected_facts: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1)
    checks: CheckSuite
    graded_responses: tuple[GradedResponse, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        _check_case(self.case)
        _check_suite(self.checks)
        for graded in self.graded_responses:
            if set(graded.expected_scores) != set(BANKING_RUBRIC.dimension_names):
                raise ValueError("EXPECTED_SCORES_MUST_COVER_RUBRIC")
        return self


class RubricCalibrationSet(_Frozen):
    schema_version: Literal["1.0.0"]
    dataset_version: _VERSION
    split: Literal["development"]
    rubric_version: Literal["tr-banking-rubric-1.0.0"]
    cases: tuple[RubricCalibrationCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        ids = [c.case.case_id for c in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("DUPLICATE_CASE_ID")
        return self

    def text_items(self) -> tuple[TextItem, ...]:
        return tuple(TextItem(c.case.case_id, c.case.input_text) for c in self.cases)


class Reproduction(NamedTuple):
    case_id: str
    response_id: str
    label: str
    reproduced: bool


def _same_scores(left: Mapping[str, float | None], right: Mapping[str, float | None]) -> bool:
    if set(left) != set(right):
        return False
    for key, value in left.items():
        other = right[key]
        if value is None or other is None:
            if value is not other:
                return False
        elif not math.isclose(value, other, abs_tol=1e-6):
            return False
    return True


async def reproduce_rubric_calibration(
    calibration: RubricCalibrationSet,
) -> tuple[Reproduction, ...]:
    """Re-grade every example answer and compare with its documented grade."""
    evaluator = DeterministicEvaluator(
        rubric=BANKING_RUBRIC,
        dataset_version=calibration.dataset_version,
        specs={
            c.case.case_id: CaseEvaluationSpec(case_id=c.case.case_id, checks=c.checks)
            for c in calibration.cases
        },
        evaluator_version=DETERMINISTIC_EVALUATOR_VERSION,
    )
    results: list[Reproduction] = []
    for item in calibration.cases:
        reference = GoldenReference(
            case_id=item.case.case_id,
            dataset_version=calibration.dataset_version,
            expected_facts=item.expected_facts,
            rubric_version=RUBRIC_VERSION,
            verification_status=VerificationStatus.UNREVIEWED,
        )
        for graded in item.graded_responses:
            response = ModelResponse(
                provider="rubric-calibration",
                model="fixed-example",
                attempt_id=graded.response_id,
                status=CallStatus.SUCCESS,
                metric_origin=MetricOrigin.SIMULATED,
                content=graded.content,
            )
            result = await evaluator.evaluate(
                item.case, response, reference, run_id="rubric-calibration", trace_id="example"
            )
            reproduced = _same_scores(result.quality_scores, graded.expected_scores) and set(
                result.critical_errors
            ) == set(graded.expected_critical_errors)
            results.append(
                Reproduction(item.case.case_id, graded.response_id, graded.label, reproduced)
            )
    return tuple(results)


# --------------------------------------------------------------------------- loading


def _read(path: Path) -> str:
    try:
        if not path.is_file() or path.stat().st_size > MAX_DATASET_BYTES:
            raise DatasetError("DATASET_MISSING_OR_TOO_LARGE")
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DatasetError("DATASET_UNREADABLE") from exc


def load_development(path: Path) -> DevelopmentDataset:
    try:
        return DevelopmentDataset.model_validate_json(_read(path))
    except ValidationError as exc:
        raise DatasetError("DEVELOPMENT_DATASET_INVALID") from exc


def load_golden(path: Path) -> GoldenDataset:
    try:
        return GoldenDataset.model_validate_json(_read(path))
    except ValidationError as exc:
        raise DatasetError("GOLDEN_DATASET_INVALID") from exc


def load_rubric_calibration(path: Path) -> RubricCalibrationSet:
    try:
        return RubricCalibrationSet.model_validate_json(_read(path))
    except ValidationError as exc:
        raise DatasetError("RUBRIC_CALIBRATION_INVALID") from exc


def split_leakage(
    golden: GoldenDataset, *development_sets: DevelopmentDataset | RubricCalibrationSet
) -> tuple[LeakageFinding, ...]:
    """Held-out cases must not reappear (or nearly) in any development set."""
    findings: list[LeakageFinding] = []
    for development in development_sets:
        findings.extend(find_split_leakage(development.text_items(), golden.text_items()))
    return tuple(findings)
