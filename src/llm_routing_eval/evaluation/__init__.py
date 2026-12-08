"""Generic evaluation engine (Member 03): deterministic checks, judge, quality gates.

Depends only on ``core``. Banking-specific rubrics and data live in
``domains.turkish_banking``.
"""

from .checks import (
    CheckOutcome,
    CheckResult,
    CheckSuite,
    ClaimWhitelistCheck,
    ForbiddenClaimCheck,
    NumericCheck,
    RequiredPhraseCheck,
    run_checks,
    score_dimensions,
)
from .deterministic import DETERMINISTIC_METHOD, CaseEvaluationSpec, DeterministicEvaluator
from .judge import (
    HYBRID_METHOD,
    HybridEvaluator,
    JudgeCompletion,
    JudgeRequest,
    JudgeSettings,
    JudgeTransport,
    JudgeVerdict,
    JudgeVerdictStatus,
    RubricJudge,
)
from .leakage import LeakageFinding, LeakageKind, TextItem, find_split_leakage
from .quality import (
    DimensionSummary,
    GateDecision,
    GateStatus,
    QualityGate,
    QualitySummary,
    apply_gate,
    summarize_quality,
)
from .rubric import Rubric, RubricDimension

__all__ = [
    "DETERMINISTIC_METHOD",
    "HYBRID_METHOD",
    "CaseEvaluationSpec",
    "CheckOutcome",
    "CheckResult",
    "CheckSuite",
    "ClaimWhitelistCheck",
    "DeterministicEvaluator",
    "DimensionSummary",
    "ForbiddenClaimCheck",
    "GateDecision",
    "GateStatus",
    "HybridEvaluator",
    "JudgeCompletion",
    "JudgeRequest",
    "JudgeSettings",
    "JudgeTransport",
    "JudgeVerdict",
    "JudgeVerdictStatus",
    "LeakageFinding",
    "LeakageKind",
    "NumericCheck",
    "QualityGate",
    "QualitySummary",
    "RequiredPhraseCheck",
    "Rubric",
    "RubricDimension",
    "RubricJudge",
    "TextItem",
    "apply_gate",
    "find_split_leakage",
    "run_checks",
    "score_dimensions",
    "summarize_quality",
]
