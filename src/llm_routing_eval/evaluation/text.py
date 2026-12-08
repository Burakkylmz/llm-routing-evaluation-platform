"""Deterministic Turkish-aware text normalization and number extraction.

Pure functions only: no I/O, no network, no domain knowledge. Used by the
deterministic checks and by split-leakage detection.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

MAX_EVALUATED_CHARS = 20_000

# A number token starts and ends with a digit and may contain "." or "," groups.
_NUMBER_TOKEN = r"\d(?:[\d.,]*\d)?"
_NUMBER_PATTERN = re.compile(rf"(?<![\w.,]){_NUMBER_TOKEN}")
_PERCENT_PATTERN = re.compile(
    rf"%\s*(?P<a>{_NUMBER_TOKEN})|(?<![\w.,])(?P<b>{_NUMBER_TOKEN})\s*%"
    rf"|yüzde\s+(?P<c>{_NUMBER_TOKEN})"
)
# "44 TL" or "₺44". A leading "TL" is not accepted: in "44 TL 8 işlem" the 8 is no amount.
_CURRENCY_PATTERN = re.compile(
    rf"(?<![\w.,])(?P<a>{_NUMBER_TOKEN})\s*(?:tl|try|₺)(?![^\W\d_])|₺\s*(?P<b>{_NUMBER_TOKEN})"
)
_THOUSANDS_DOT = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_THOUSANDS_COMMA = re.compile(r"^\d{1,3}(?:,\d{3})+$")


def turkish_casefold(value: str) -> str:
    """Unicode-normalize and casefold with Turkish dotted/dotless I rules."""
    normalized = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", value))
    folded = normalized.replace("I", "ı").replace("İ", "i").casefold()
    return unicodedata.normalize("NFKC", folded.replace("i̇", "i"))


def normalize_text(value: str) -> str:
    """Casefold, keep letters/digits/%/₺/.,: and collapse whitespace."""
    folded = turkish_casefold(value[:MAX_EVALUATED_CHARS])
    kept = "".join(c if (c.isalnum() or c in "%₺.,") else " " for c in folded)
    return " ".join(kept.split())


def word_tokens(value: str) -> tuple[str, ...]:
    """Alphanumeric word tokens of the normalized text (punctuation dropped)."""
    folded = turkish_casefold(value[:MAX_EVALUATED_CHARS])
    return tuple("".join(c if c.isalnum() else " " for c in folded).split())


def contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word phrase containment on normalized text.

    A phrase matches at word boundaries but may be followed by Turkish
    suffixes (``itiraz`` matches ``itirazınızı``), because Turkish is
    agglutinative. Prefix matching is intentional and documented.
    """
    haystack = " " + " ".join(word_tokens(text)) + " "
    needle = " ".join(word_tokens(phrase))
    if not needle:
        return False
    return (" " + needle) in haystack


def _interpretations(token: str) -> frozenset[Decimal]:
    """All plausible decimal values of a token written in TR or EN notation."""
    candidates: set[str] = set()
    has_dot, has_comma = "." in token, "," in token
    if has_dot and has_comma:
        if token.rfind(",") > token.rfind("."):
            candidates.add(token.replace(".", "").replace(",", "."))  # 1.234,56
        else:
            candidates.add(token.replace(",", ""))  # 1,234.56
    elif has_comma:
        if _THOUSANDS_COMMA.fullmatch(token):
            candidates.add(token.replace(",", ""))  # 1,234 (EN thousands)
        if token.count(",") == 1:
            candidates.add(token.replace(",", "."))  # 3,5 (TR decimal)
    elif has_dot:
        if _THOUSANDS_DOT.fullmatch(token):
            candidates.add(token.replace(".", ""))  # 1.234 (TR thousands)
        if token.count(".") == 1:
            candidates.add(token)  # 3.5 (EN decimal)
    else:
        candidates.add(token)
    values: set[Decimal] = set()
    for candidate in candidates:
        try:
            values.add(Decimal(candidate))
        except InvalidOperation:
            continue
    return frozenset(values)


def extract_numbers(text: str) -> tuple[frozenset[Decimal], ...]:
    """Each numeric token as the set of its plausible values (TR and EN notation)."""
    bounded = text[:MAX_EVALUATED_CHARS]
    found = (_interpretations(m.group(0)) for m in _NUMBER_PATTERN.finditer(bounded))
    return tuple(values for values in found if values)


def extract_percentages(text: str) -> tuple[frozenset[Decimal], ...]:
    """Values written as ``%3``, ``3,5 %`` or ``yüzde 3,5``."""
    folded = turkish_casefold(text[:MAX_EVALUATED_CHARS])
    result: list[frozenset[Decimal]] = []
    for match in _PERCENT_PATTERN.finditer(folded):
        token = match.group("a") or match.group("b") or match.group("c")
        if token and (values := _interpretations(token)):
            result.append(values)
    return tuple(result)


def extract_currency_amounts(text: str) -> tuple[frozenset[Decimal], ...]:
    """Values adjacent to ``TL``, ``TRY`` or ``₺``."""
    folded = turkish_casefold(text[:MAX_EVALUATED_CHARS])
    result: list[frozenset[Decimal]] = []
    for match in _CURRENCY_PATTERN.finditer(folded):
        token = match.group("a") or match.group("b")
        if token and (values := _interpretations(token)):
            result.append(values)
    return tuple(result)


def within_tolerance(
    value: Decimal, expected: Decimal, *, absolute: Decimal, relative: Decimal
) -> bool:
    """Inclusive tolerance: |value - expected| <= max(absolute, relative * |expected|)."""
    allowed = max(absolute, relative * abs(expected))
    return abs(value - expected) <= allowed
