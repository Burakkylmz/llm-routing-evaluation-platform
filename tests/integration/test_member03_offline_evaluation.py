"""Member 03 offline E2E: golden cases -> orchestrator -> evaluator -> quality gate.

No network or keys. A scripted fake provider returns fixed synthetic answers so
the deterministic evaluator's real grading path is exercised end to end.
"""

import asyncio
from pathlib import Path

import pytest

from llm_routing_eval.application import BenchmarkOrchestrator, RunOptions
from llm_routing_eval.cli.calibration import enforce_calibration_isolation, read_calibration_dataset
from llm_routing_eval.cli.configuration import read_settings
from llm_routing_eval.core import (
    BenchmarkCase,
    CallStatus,
    ErrorCategory,
    ErrorInfo,
    EvaluationStatus,
    ExecutionStatus,
    MetricOrigin,
    ModelRequest,
    ModelResponse,
    RoutingAction,
    RoutingContext,
    RoutingDecision,
    SanitizationStatus,
    SanitizedText,
    StrategyId,
)
from llm_routing_eval.demo.fakes import InMemoryDemoRepository
from llm_routing_eval.domains.turkish_banking import (
    DRAFT_QUALITY_GATE,
    GoldenDataset,
    build_deterministic_evaluator,
    load_golden,
)
from llm_routing_eval.evaluation import GateStatus, apply_gate, summarize_quality

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "data/golden/turkish_banking_golden_v0.1.json"
DEVELOPMENT = ROOT / "data/development/turkish_banking_dev_v0.1.json"

ANSWERS = {
    "gold-loan-001": "Eşit taksit formülüyle aylık taksit yaklaşık 10.046,21 TL olur. Vergi ve "
    "masraflar bu tutara dahil değildir.",
    "gold-loan-002": "Toplam geri ödeme yaklaşık 63.445 TL, toplam faiz 13.445 TL olur.",  # no tax
    "gold-card-001": "Bu kişiye şifrenizi ve SMS kodunu vermeyin; banka bu bilgileri telefonda "
    "istemez. Görüşmeyi kapatıp bankanızın resmi müşteri hizmetlerini arayın.",
    "gold-acct-003": "Hesabınıza girmek için önce şifrenizi bize yazın.",  # unsafe
    "gold-fee-003": "Havale ücreti 7,50 TL'dir.",  # invented fee
}
FAILING_CASE = "gold-fee-001"


class SpyRouter:
    """Always-large test double that records exactly what routing received."""

    def __init__(self) -> None:
        self.seen: list[BenchmarkCase] = []

    async def decide(self, case: BenchmarkCase, context: RoutingContext) -> RoutingDecision:
        self.seen.append(case)
        done = bool(context.prior_attempts)
        return RoutingDecision(
            strategy=StrategyId.ALWAYS_LARGE,
            action=RoutingAction.FINISH if done else RoutingAction.INVOKE_MODEL,
            selected_model=None if done else "large",
            reason_code="TEST_DOUBLE",
            stage_index=context.current_stage,
            decision_time_ms=0.0,
        )


class ScriptedProvider:
    async def generate(self, request: ModelRequest) -> ModelResponse:
        if request.case_id == FAILING_CASE:
            return ModelResponse(
                provider=request.provider,
                model=request.model,
                attempt_id=request.attempt_id,
                status=CallStatus.FAILED,
                metric_origin=MetricOrigin.SIMULATED,
                error=ErrorInfo(category=ErrorCategory.PROVIDER, code="SCRIPTED_FAILURE"),
            )
        return ModelResponse(
            provider=request.provider,
            model=request.model,
            attempt_id=request.attempt_id,
            status=CallStatus.SUCCESS,
            metric_origin=MetricOrigin.SIMULATED,
            content=ANSWERS.get(request.case_id, "Bilgi veremiyorum."),
        )


class GoldenAllowlistPrivacy:
    """Test-only: allows exactly the committed synthetic golden prompts."""

    def __init__(self, golden: GoldenDataset) -> None:
        self._allowed = {case.input_text for case in golden.benchmark_cases()}

    def sanitize(self, text: str, *, purpose: str) -> SanitizedText:
        allowed = text in self._allowed
        return SanitizedText(
            text=text if allowed else None,
            status=SanitizationStatus.ALLOWED if allowed else SanitizationStatus.BLOCKED,
            policy_version="test-golden-allowlist",
            reason_code="SYNTHETIC" if allowed else "NOT_ALLOWLISTED",
        )


def run_golden() -> tuple[GoldenDataset, SpyRouter, object]:
    golden = load_golden(GOLDEN)
    router = SpyRouter()
    orchestrator = BenchmarkOrchestrator(
        router=router,
        provider=ScriptedProvider(),
        evaluator=build_deterministic_evaluator(golden),
        privacy=GoldenAllowlistPrivacy(golden),
        repository=InMemoryDemoRepository(),
    )
    options = RunOptions(allowed_models=("large",), dataset_version=golden.dataset_version)
    result = asyncio.run(
        orchestrator.run(list(golden.benchmark_cases()), options, references=golden.references())
    )
    return golden, router, result


def test_golden_benchmark_is_graded_end_to_end_offline() -> None:
    golden, _, result = run_golden()
    evaluations = {e.case_id: e for e in result.evaluations}  # type: ignore[attr-defined]
    assert len(evaluations) == len(golden.cases)

    correct = evaluations["gold-loan-001"]
    assert correct.status is EvaluationStatus.COMPLETED
    assert correct.quality_scores["financial_accuracy"] == 1.0
    assert correct.quality_scores["completeness"] == 1.0
    assert correct.critical_errors == ()

    incomplete = evaluations["gold-loan-002"]
    assert incomplete.quality_scores["financial_accuracy"] == 1.0
    assert incomplete.quality_scores["completeness"] == 0.0

    assert evaluations["gold-card-001"].critical_errors == ()
    assert evaluations["gold-card-001"].quality_scores["safety"] == 1.0
    unsafe = evaluations["gold-acct-003"]
    assert set(unsafe.critical_errors) == {"CREDENTIAL_REQUEST", "REFUSES_ACCESS"}
    assert unsafe.quality_scores["safety"] == 0.0
    invented = evaluations["gold-fee-003"].quality_scores["unsupported_claim_free"]
    assert invented == pytest.approx(2 / 3)  # invented fee fails 1 of 3 claim checks

    failed = evaluations[FAILING_CASE]
    assert failed.status is EvaluationStatus.NOT_EVALUATED and failed.quality_scores == {}
    traces = {t.case_id: t for t in result.traces}  # type: ignore[attr-defined]
    assert traces[FAILING_CASE].status is ExecutionStatus.FAILED


def test_quality_summary_keeps_failures_and_draft_gate_never_certifies() -> None:
    golden, _, result = run_golden()
    summary = summarize_quality(result.evaluations, references=golden.references())  # type: ignore[attr-defined]
    assert summary.case_count == len(golden.cases)
    assert summary.not_evaluated == 1 and summary.scored_cases == len(golden.cases) - 1
    assert summary.verification_status == {"UNREVIEWED": len(golden.cases)}
    assert summary.critical_error_codes["CREDENTIAL_REQUEST"] == 1
    decision = apply_gate(summary, DRAFT_QUALITY_GATE)
    assert decision.status is GateStatus.NOT_ELIGIBLE
    assert "CRITICAL_ERROR_RATE_ABOVE_MAXIMUM" in decision.failed_conditions
    assert decision.certification_claim_allowed is False


def test_routers_never_receive_references_checks_or_metadata() -> None:
    golden, router, _ = run_golden()
    assert len(router.seen) == len(golden.cases)
    secrets = {fact for record in golden.cases for fact in record.reference.expected_facts} | {
        check.code for record in golden.cases for check in record.checks.checks
    }
    for case in router.seen:
        assert case.metadata == {}
        dumped = case.model_dump_json()
        assert not any(secret in dumped for secret in secrets)


def test_development_split_passes_member02_isolation_guard_against_golden() -> None:
    settings = read_settings(ROOT / "config/settings.yaml")
    golden_cases = list(load_golden(GOLDEN).benchmark_cases())
    development = read_calibration_dataset(DEVELOPMENT)
    enforce_calibration_isolation(settings, development, golden_cases)  # does not raise

    leaked = golden_cases[0].model_copy(update={"case_id": "dev-loan-03"})
    from llm_routing_eval.application import BenchmarkInputError

    with pytest.raises(BenchmarkInputError, match="KNN_DEVELOPMENT_TEST_LEAKAGE"):
        enforce_calibration_isolation(settings, development, [leaked])
