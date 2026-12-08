"""Member 03: quality aggregation keeps failures in denominators; gates are explicit."""

from datetime import date

import pytest

from llm_routing_eval.core import (
    EvaluationResult,
    EvaluationStatus,
    Evidence,
    GoldenReference,
    TokenUsage,
    VerificationStatus,
)
from llm_routing_eval.domains.turkish_banking import DRAFT_QUALITY_GATE
from llm_routing_eval.evaluation import GateStatus, QualityGate, apply_gate, summarize_quality


def evaluation(
    case_id: str,
    status: EvaluationStatus,
    scores: dict[str, float | None] | None = None,
    critical: tuple[str, ...] = (),
    usage: TokenUsage | None = None,
) -> EvaluationResult:
    return EvaluationResult(
        run_id="r",
        case_id=case_id,
        trace_id=f"t-{case_id}",
        quality_scores=scores or {},
        critical_errors=critical,
        evaluation_method="deterministic_checks",
        evaluator_version="v",
        status=status,
        judge_usage=usage,
    )


EVALUATIONS = (
    evaluation("c1", EvaluationStatus.COMPLETED, {"acc": 1.0, "safety": 1.0}),
    evaluation("c2", EvaluationStatus.COMPLETED, {"acc": 0.0, "safety": 1.0}, ("WRONG_SUM",)),
    evaluation("c3", EvaluationStatus.PARTIAL, {"acc": None, "safety": 0.0}, ("CRED", "X")),
    evaluation("c4", EvaluationStatus.NOT_EVALUATED),
    evaluation("c5", EvaluationStatus.FAILED, {"acc": None}),
)


def test_counts_coverage_and_dimensions_are_separate() -> None:
    summary = summarize_quality(EVALUATIONS)
    assert (summary.case_count, summary.completed, summary.partial) == (5, 2, 1)
    assert (summary.not_evaluated, summary.failed, summary.scored_cases) == (1, 1, 3)
    assert summary.coverage == pytest.approx(0.6)
    assert summary.dimensions["acc"].mean == pytest.approx(0.5)
    assert summary.dimensions["acc"].samples == 2  # None is unknown, not zero
    assert summary.dimensions["safety"].mean == pytest.approx(2 / 3)
    assert summary.critical_error_cases == 2
    assert summary.critical_error_rate == pytest.approx(2 / 3)
    assert summary.critical_error_codes == {"CRED": 1, "WRONG_SUM": 1, "X": 1}
    assert summary.verification_status == {"NO_REFERENCE": 5}


def test_judge_tokens_are_summed_separately_and_unknown_stays_unknown() -> None:
    known = (
        evaluation("a", EvaluationStatus.COMPLETED, usage=TokenUsage(input_tokens=5)),
        evaluation("b", EvaluationStatus.COMPLETED, usage=TokenUsage(input_tokens=7)),
    )
    summary = summarize_quality(known)
    assert summary.judge_calls_with_usage == 2
    assert summary.judge_input_tokens == 12
    assert summary.judge_output_tokens is None


def test_verification_breakdown_uses_references() -> None:
    reference = GoldenReference(
        case_id="c1",
        dataset_version="d",
        expected_facts=("f",),
        rubric_version="r",
        verification_status=VerificationStatus.UNREVIEWED,
        evidence=(Evidence(source_id="s", as_of=date(2026, 12, 8), provenance="p"),),
    )
    summary = summarize_quality(EVALUATIONS[:2], references={"c1": reference})
    assert summary.verification_status == {"NO_REFERENCE": 1, "UNREVIEWED": 1}


def test_empty_input_has_unknown_rates() -> None:
    summary = summarize_quality(())
    assert summary.coverage is None and summary.critical_error_rate is None


GATE = QualityGate(
    version="test-gate",
    validated=True,
    min_coverage=0.5,
    max_critical_error_rate=0.5,
    min_scored_cases=2,
    min_dimension_means={"acc": 0.4},
)


def test_gate_failure_and_insufficient_evidence_are_distinguished() -> None:
    failing = apply_gate(summarize_quality(EVALUATIONS), GATE)
    assert failing.status is GateStatus.NOT_ELIGIBLE
    assert failing.failed_conditions == ("CRITICAL_ERROR_RATE_ABOVE_MAXIMUM",)
    assert not failing.certification_claim_allowed

    sparse = apply_gate(summarize_quality(EVALUATIONS[:1] + EVALUATIONS[3:]), GATE)
    assert sparse.status is GateStatus.INSUFFICIENT_EVIDENCE
    assert set(sparse.failed_conditions) == {"TOO_FEW_SCORED_CASES", "COVERAGE_BELOW_MINIMUM"}


def test_only_a_validated_passing_gate_allows_a_certification_claim() -> None:
    good = (
        evaluation("a", EvaluationStatus.COMPLETED, {"acc": 1.0}),
        evaluation("b", EvaluationStatus.COMPLETED, {"acc": 0.5}),
    )
    passed = apply_gate(summarize_quality(good), GATE)
    assert passed.status is GateStatus.ELIGIBLE and passed.certification_claim_allowed
    unvalidated = apply_gate(summarize_quality(good), GATE.model_copy(update={"validated": False}))
    assert unvalidated.status is GateStatus.ELIGIBLE
    assert not unvalidated.certification_claim_allowed


def test_unmeasured_dimension_is_insufficient_evidence() -> None:
    result = apply_gate(
        summarize_quality((evaluation("a", EvaluationStatus.COMPLETED, {"safety": 1.0}),) * 2),
        GATE,
    )
    assert result.status is GateStatus.INSUFFICIENT_EVIDENCE
    assert result.failed_conditions == ("DIMENSION_UNMEASURED/acc",)


def test_banking_draft_gate_is_explicitly_unvalidated() -> None:
    assert DRAFT_QUALITY_GATE.validated is False
    assert set(DRAFT_QUALITY_GATE.min_dimension_means) == {
        "financial_accuracy",
        "completeness",
        "safety",
        "unsupported_claim_free",
    }
