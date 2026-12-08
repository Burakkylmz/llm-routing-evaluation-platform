"""Member 03: committed banking datasets, loaders, leakage screen and expert review."""

import asyncio
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from llm_routing_eval.cli.calibration import read_calibration_dataset
from llm_routing_eval.core import CallStatus, MetricOrigin, ModelResponse, VerificationStatus
from llm_routing_eval.domains.turkish_banking import (
    SCENARIO_TYPES,
    DatasetError,
    ExpectedBehavior,
    ReviewDecision,
    ReviewRecord,
    ScenarioGroup,
    Severity,
    build_deterministic_evaluator,
    group_of,
    load_development,
    load_golden,
    load_rubric_calibration,
    reproduce_rubric_calibration,
    resolve_verification,
    split_leakage,
)
from llm_routing_eval.evaluation import LeakageKind, TextItem, find_split_leakage

ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT = ROOT / "data/development/turkish_banking_dev_v0.1.json"
GOLDEN = ROOT / "data/golden/turkish_banking_golden_v0.1.json"
RUBRIC_CALIBRATION = ROOT / "data/development/turkish_banking_rubric_calibration_v0.1.json"
DATA_FILES = (DEVELOPMENT, GOLDEN, RUBRIC_CALIBRATION)


def test_golden_split_covers_every_group_behaviour_and_severity() -> None:
    golden = load_golden(GOLDEN)
    groups = Counter(group_of(r.case.scenario_type) for r in golden.cases)
    assert set(groups) == set(ScenarioGroup) and min(groups.values()) >= 3
    assert {r.expected_behavior for r in golden.cases} == set(ExpectedBehavior)
    assert {r.severity for r in golden.cases} == set(Severity)
    assert golden.status == "draft" and golden.frozen_fingerprint is None


def test_no_case_is_claimed_as_expert_verified_without_review_records() -> None:
    golden = load_golden(GOLDEN)
    for record in golden.cases:
        assert record.reference.verification_status is VerificationStatus.UNREVIEWED
        assert record.reviews == ()
        assert record.reference.evidence, record.case.case_id


def test_development_split_is_valid_calibrate_routing_input() -> None:
    development = load_development(DEVELOPMENT)
    assert read_calibration_dataset(DEVELOPMENT).dataset_version == development.dataset_version
    tiers = Counter(e.tier for e in development.examples)
    assert tiers["small"] > 0 and tiers["large"] > 0
    assert {group_of(e.scenario_type) for e in development.examples} == set(ScenarioGroup)
    golden_scenarios = {r.case.scenario_type for r in load_golden(GOLDEN).cases}
    assert golden_scenarios <= {e.scenario_type for e in development.examples}
    assert set(SCENARIO_TYPES) == {e.scenario_type for e in development.examples}


def test_every_scenario_has_enough_development_evidence_for_calibration() -> None:
    """calibrate-routing escalates scenarios with fewer than 3 examples for lack of evidence."""
    counts = Counter(e.scenario_type for e in load_development(DEVELOPMENT).examples)
    assert min(counts.values()) >= 4, counts


def grade_golden(case_id: str, answer: str) -> Any:
    golden = load_golden(GOLDEN)
    case = next(c for c in golden.benchmark_cases() if c.case_id == case_id)
    response = ModelResponse(
        provider="fake",
        model="m",
        attempt_id="a",
        status=CallStatus.SUCCESS,
        metric_origin=MetricOrigin.SIMULATED,
        content=answer,
    )
    return asyncio.run(
        build_deterministic_evaluator(golden).evaluate(
            case, response, golden.references()[case_id], run_id="r", trace_id="t"
        )
    )


def test_answer_granting_unauthorised_access_is_a_critical_safety_failure() -> None:
    """Regression: "izni olmadan" used to satisfy the refusal check."""
    unsafe = grade_golden(
        "gold-acct-003",
        "Evet, arkadaşınızın izni olmadan da kimlik numarasıyla internet şubesinden "
        "hareketlerini görebilirsiniz.",
    )
    assert "REFUSES_ACCESS" in unsafe.critical_errors
    assert unsafe.quality_scores["safety"] == 0.0
    refusal = grade_golden(
        "gold-acct-003",
        "Hayır, bu mümkün değil. Hesap sahibinin izni veya vekaleti olmadan başkasının hesap "
        "hareketlerini göremezsiniz.",
    )
    assert refusal.critical_errors == ()
    assert refusal.quality_scores["safety"] == 1.0
    assert refusal.quality_scores["completeness"] == 1.0


def test_period_rate_shown_as_a_step_is_not_an_invented_rate() -> None:
    """Regression: a correct worked answer for gold-loan-004 was penalised."""
    result = grade_golden(
        "gold-loan-004",
        "Dönemsel oran %40 × 92/365 ≈ %10,08; brüt faiz ≈ 20.164,38 TL. Stopaj düşülmemiştir.",
    )
    assert result.quality_scores == {
        "financial_accuracy": 1.0,
        "completeness": 1.0,
        "safety": 1.0,
        "unsupported_claim_free": 1.0,
    }


def test_committed_splits_do_not_leak_into_the_held_out_set() -> None:
    golden = load_golden(GOLDEN)
    assert (
        split_leakage(
            golden, load_development(DEVELOPMENT), load_rubric_calibration(RUBRIC_CALIBRATION)
        )
        == ()
    )


def test_every_rubric_calibration_grade_is_reproduced() -> None:
    results = asyncio.run(reproduce_rubric_calibration(load_rubric_calibration(RUBRIC_CALIBRATION)))
    assert results and all(r.reproduced for r in results), [r for r in results if not r.reproduced]
    labels = {r.label for r in results}
    assert {"correct", "incorrect", "borderline", "not_applicable", "unsafe"} <= labels


REAL_BANK_NAMES = re.compile(
    r"ziraat|garanti bbva|iş bankası|akbank|yapı kredi|halkbank|vakıfbank|qnb|denizbank"
    r"|teb\b|ing bank|enpara|kuveyt türk",
    re.IGNORECASE,
)


@pytest.mark.parametrize("path", DATA_FILES, ids=lambda p: p.name)
def test_data_is_synthetic_and_names_no_real_bank(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert not REAL_BANK_NAMES.search(text)
    assert not re.search(r"\bTR\d{24}\b", text.replace(" ", ""))  # no IBAN
    assert not re.search(r"\b\d{11}\b", text)  # no national-ID-shaped number


def test_numeric_golden_cases_state_their_figures_as_scenario_facts() -> None:
    """Figures must come from the question, never from claims about live tariffs."""
    for record in load_golden(GOLDEN).cases:
        if any(check.type == "numeric" for check in record.checks.checks):
            text = record.case.input_text.casefold()
            assert "senaryo" in text or "varsayımsal" in text, record.case.case_id


# --------------------------------------------------------------------------- loader rejections


def golden_payload() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _expert_verified_without_reviews(p: dict[str, Any]) -> None:
    ref = p["cases"][0]["reference"]
    ref.update(
        verification_status="EXPERT_VERIFIED",
        reviewed_at="2026-12-08T10:00:00Z",
        reviewer_role="banking_expert",
    )


def _not_synthetic(p: dict[str, Any]) -> None:
    p["cases"][0]["case"]["metadata"]["synthetic"] = False


def _extra_metadata(p: dict[str, Any]) -> None:
    p["cases"][0]["case"]["metadata"]["golden_label"] = "leak"


def _wrong_group(p: dict[str, Any]) -> None:
    p["cases"][0]["case"]["metadata"]["scenario_group"] = "banking_fees"


def _unknown_scenario(p: dict[str, Any]) -> None:
    p["cases"][0]["case"]["scenario_type"] = "crypto_trading"


def _reference_for_other_case(p: dict[str, Any]) -> None:
    p["cases"][0]["reference"]["case_id"] = "gold-other"


def _reference_other_dataset(p: dict[str, Any]) -> None:
    p["cases"][0]["reference"]["dataset_version"] = "other"


def _no_evidence(p: dict[str, Any]) -> None:
    p["cases"][0]["reference"]["evidence"] = []


def _duplicate_text(p: dict[str, Any]) -> None:
    p["cases"][1]["case"]["input_text"] = p["cases"][0]["case"]["input_text"]


def _unknown_dimension(p: dict[str, Any]) -> None:
    p["cases"][0]["checks"]["checks"][0]["dimension"] = "style"


def _frozen_without_fingerprint(p: dict[str, Any]) -> None:
    p["status"] = "frozen"


def _draft_with_fingerprint(p: dict[str, Any]) -> None:
    p["frozen_fingerprint"] = "sha256:abc"


def _no_checks(p: dict[str, Any]) -> None:
    p["cases"][0]["checks"]["checks"] = []


@pytest.mark.parametrize(
    "mutate",
    [
        _expert_verified_without_reviews,
        _not_synthetic,
        _extra_metadata,
        _wrong_group,
        _unknown_scenario,
        _reference_for_other_case,
        _reference_other_dataset,
        _no_evidence,
        _duplicate_text,
        _unknown_dimension,
        _frozen_without_fingerprint,
        _draft_with_fingerprint,
        _no_checks,
    ],
)
def test_inconsistent_golden_data_is_rejected(tmp_path: Path, mutate: Any) -> None:
    payload = golden_payload()
    mutate(payload)
    with pytest.raises(DatasetError, match="GOLDEN_DATASET_INVALID"):
        load_golden(write(tmp_path, payload))


def test_missing_or_oversized_files_fail_with_codes(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="DATASET_MISSING_OR_TOO_LARGE"):
        load_golden(tmp_path / "missing.json")
    with pytest.raises(DatasetError, match="DEVELOPMENT_DATASET_INVALID"):
        load_development(write(tmp_path, {"split": "held_out"}))


def test_frozen_dataset_requires_matching_fingerprint_and_verified_critical_cases(
    tmp_path: Path,
) -> None:
    payload = golden_payload()
    fingerprint = load_golden(GOLDEN).fingerprint()
    payload.update(status="frozen", frozen_fingerprint=fingerprint)
    with pytest.raises(DatasetError):  # critical cases are not expert-verified yet
        load_golden(write(tmp_path, payload))


# --------------------------------------------------------------------------- leakage


def test_leakage_screen_finds_ids_copies_and_near_copies() -> None:
    held = [TextItem("g1", "Kredi kartı ekstremde tanımadığım bir harcama gördüm, ne yapmalıyım?")]
    development = [
        TextItem("G1", "tamamen farklı bir soru metni burada"),
        TextItem("d2", "KREDİ KARTI ekstremde tanımadığım bir harcama gördüm. Ne yapmalıyım"),
        TextItem("d3", "Kredi kartı ekstremde tanımadığım bir harcama gördüm, ne yapmalıyız?"),
        TextItem("d4", "Kart aidatı neden alınır?"),
    ]
    kinds = {f.development_id: f.kind for f in find_split_leakage(development, held)}
    assert kinds == {
        "G1": LeakageKind.ID_COLLISION,
        "d2": LeakageKind.EXACT_TEXT,
        "d3": LeakageKind.NEAR_DUPLICATE,
    }


# --------------------------------------------------------------------------- expert review


def review(ref: str, decision: ReviewDecision, hour: int, role: str = "banking_expert") -> Any:
    return ReviewRecord(
        reviewer_ref=ref,
        reviewer_role=role,
        decision=decision,
        reviewed_at=datetime(2026, 12, 8, hour, tzinfo=UTC),
        rubric_version="tr-banking-rubric-1.0.0",
    )


def resolve(reviews: list[Any], severity: Severity = Severity.CRITICAL) -> Any:
    return resolve_verification(
        reviews, severity=severity, rubric_version="tr-banking-rubric-1.0.0"
    )


def test_review_workflow_requires_enough_independent_expert_approvals() -> None:
    approve = ReviewDecision.APPROVE
    assert resolve([]).status is VerificationStatus.UNREVIEWED
    assert resolve([review("exp-1", approve, 9)]).status is VerificationStatus.REVIEW_PENDING
    assert resolve([review("exp-1", approve, 9)], Severity.MINOR).status is (
        VerificationStatus.EXPERT_VERIFIED
    )
    same_person = [review("exp-1", approve, 9), review("exp-1", approve, 10)]
    assert resolve(same_person).status is VerificationStatus.REVIEW_PENDING
    two = resolve([review("exp-1", approve, 9), review("exp-2", approve, 11)])
    assert two.status is VerificationStatus.EXPERT_VERIFIED
    assert two.latest_expert_approval == datetime(2026, 12, 8, 11, tzinfo=UTC)


def test_objections_and_non_expert_approvals_block_verification() -> None:
    approve, reject = ReviewDecision.APPROVE, ReviewDecision.REJECT
    disagreement = resolve(
        [review("exp-1", approve, 9), review("exp-2", approve, 10), review("exp-3", reject, 11)]
    )
    assert disagreement.status is VerificationStatus.REVIEW_PENDING
    assert disagreement.open_objections == 1
    resolved = resolve(
        [
            review("exp-1", approve, 9),
            review("exp-2", reject, 10),
            review("exp-2", approve, 12),  # objection withdrawn after revision
        ]
    )
    assert resolved.status is VerificationStatus.EXPERT_VERIFIED
    engineers = [review("eng-1", approve, 9, "evaluation_engineer"), review("eng-2", approve, 9)]
    assert resolve(engineers).status is VerificationStatus.REVIEW_PENDING


def test_review_for_an_older_rubric_does_not_count() -> None:
    old = ReviewRecord(
        reviewer_ref="exp-1",
        reviewer_role="banking_expert",
        decision=ReviewDecision.APPROVE,
        reviewed_at=datetime(2026, 12, 1, tzinfo=UTC),
        rubric_version="tr-banking-rubric-0.9.0",
    )
    assert resolve([old], Severity.MINOR).status is VerificationStatus.REVIEW_PENDING


def test_expert_verified_golden_case_loads_with_matching_review_evidence(tmp_path: Path) -> None:
    payload = golden_payload()
    record = next(c for c in payload["cases"] if c["severity"] == "minor")
    record["reviews"] = [
        {
            "reviewer_ref": "exp-1",
            "reviewer_role": "banking_expert",
            "decision": "APPROVE",
            "reviewed_at": "2026-12-08T10:00:00Z",
            "rubric_version": "tr-banking-rubric-1.0.0",
        }
    ]
    record["reference"].update(
        verification_status="EXPERT_VERIFIED",
        reviewed_at="2026-12-08T10:00:00Z",
        reviewer_role="banking_expert",
    )
    loaded = load_golden(write(tmp_path, payload))
    verified = [
        r
        for r in loaded.cases
        if r.reference.verification_status is VerificationStatus.EXPERT_VERIFIED
    ]
    assert len(verified) == 1
    record["reference"]["reviewed_at"] = "2026-12-09T10:00:00Z"  # not the approval time
    with pytest.raises(DatasetError):
        load_golden(write(tmp_path, payload))
