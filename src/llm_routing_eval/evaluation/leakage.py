"""Cross-split leakage detection between development and held-out data (EV-01).

Detects identifier collisions, normalized exact copies and near duplicates
(token Jaccard or character similarity). It is a conservative screen, not a
proof that no semantic paraphrase exists; reviewers still own that judgement.
Findings carry identifiers only, never text.
"""

from __future__ import annotations

from collections.abc import Sequence
from difflib import SequenceMatcher
from enum import StrEnum
from typing import NamedTuple

from .text import turkish_casefold, word_tokens

NEAR_DUPLICATE_JACCARD = 0.8
NEAR_DUPLICATE_RATIO = 0.9
_MIN_TOKENS = 4
_MIN_CHARS = 24


class LeakageKind(StrEnum):
    ID_COLLISION = "ID_COLLISION"
    EXACT_TEXT = "EXACT_TEXT"
    NEAR_DUPLICATE = "NEAR_DUPLICATE"


class LeakageFinding(NamedTuple):
    development_id: str
    held_out_id: str
    kind: LeakageKind


class TextItem(NamedTuple):
    item_id: str
    text: str


def _canonical_id(value: str) -> str:
    return " ".join(turkish_casefold(value).split())


def _is_near_duplicate(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    if min(len(left), len(right)) < _MIN_TOKENS:
        return False
    left_set, right_set = set(left), set(right)
    jaccard = len(left_set & right_set) / len(left_set | right_set)
    if jaccard >= NEAR_DUPLICATE_JACCARD:
        return True
    a, b = " ".join(left), " ".join(right)
    if min(len(a), len(b)) < _MIN_CHARS:
        return False
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    return matcher.quick_ratio() >= NEAR_DUPLICATE_RATIO and matcher.ratio() >= NEAR_DUPLICATE_RATIO


def find_split_leakage(
    development: Sequence[TextItem], held_out: Sequence[TextItem]
) -> tuple[LeakageFinding, ...]:
    """Every (development, held-out) pair that is the same item or too similar."""
    findings: list[LeakageFinding] = []
    held = [(item, _canonical_id(item.item_id), word_tokens(item.text)) for item in held_out]
    for dev in development:
        dev_id = _canonical_id(dev.item_id)
        dev_tokens = word_tokens(dev.text)
        for item, held_id, held_tokens in held:
            if dev_id == held_id:
                kind = LeakageKind.ID_COLLISION
            elif dev_tokens == held_tokens:
                kind = LeakageKind.EXACT_TEXT
            elif _is_near_duplicate(dev_tokens, held_tokens):
                kind = LeakageKind.NEAR_DUPLICATE
            else:
                continue
            findings.append(LeakageFinding(dev.item_id, item.item_id, kind))
    return tuple(findings)
