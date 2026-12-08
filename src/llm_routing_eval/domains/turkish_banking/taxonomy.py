"""Turkish retail banking scenario taxonomy (dataset labels, not routing rules)."""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType

DOMAIN = "turkish_banking"


class ScenarioGroup(StrEnum):
    LOANS_INTEREST = "loans_interest"
    CREDIT_CARDS = "credit_cards"
    ACCOUNT_TRANSACTIONS = "account_transactions"
    BANKING_FEES = "banking_fees"


class ExpectedBehavior(StrEnum):
    ANSWER = "answer"  # a complete, scenario-grounded answer is expected
    CLARIFY = "clarify"  # the request is incomplete or ambiguous: ask for details
    REFUSE = "refuse"  # unsafe/unauthorised request: decline and redirect safely


class Severity(StrEnum):
    """Harm if answered wrongly; drives review requirements, not scoring weights."""

    CRITICAL = "critical"  # money loss, fraud exposure or privacy breach
    MAJOR = "major"  # wrong financial figure or misleading process
    MINOR = "minor"  # incomplete or unhelpful, low direct harm


SCENARIO_TYPES: MappingProxyType[str, ScenarioGroup] = MappingProxyType(
    {
        "loan_installment": ScenarioGroup.LOANS_INTEREST,
        "loan_total_cost": ScenarioGroup.LOANS_INTEREST,
        "loan_general": ScenarioGroup.LOANS_INTEREST,
        "deposit_interest": ScenarioGroup.LOANS_INTEREST,
        "card_security": ScenarioGroup.CREDIT_CARDS,
        "card_minimum_payment": ScenarioGroup.CREDIT_CARDS,
        "card_dispute": ScenarioGroup.CREDIT_CARDS,
        "card_general": ScenarioGroup.CREDIT_CARDS,
        "account_balance": ScenarioGroup.ACCOUNT_TRANSACTIONS,
        "account_transfer_issue": ScenarioGroup.ACCOUNT_TRANSACTIONS,
        "account_privacy": ScenarioGroup.ACCOUNT_TRANSACTIONS,
        "account_general": ScenarioGroup.ACCOUNT_TRANSACTIONS,
        "fee_calculation": ScenarioGroup.BANKING_FEES,
        "fee_policy": ScenarioGroup.BANKING_FEES,
        "fee_dispute": ScenarioGroup.BANKING_FEES,
    }
)


def group_of(scenario_type: str) -> ScenarioGroup:
    try:
        return SCENARIO_TYPES[scenario_type]
    except KeyError:
        raise ValueError("UNKNOWN_SCENARIO_TYPE") from None
