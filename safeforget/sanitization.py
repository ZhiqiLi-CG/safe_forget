"""Leaked terms, redaction of probe text, and the leakage check on the text a route would store."""
from __future__ import annotations

import re
from dataclasses import dataclass

from safeforget.worldmem import MemoryRecord, tokenize

_WORD_RE_TEMPLATE = r"(?<![A-Za-z0-9]){term}(?![A-Za-z0-9])"

_SHORT_SAFE_WORDS = {
    "a", "an", "and", "after", "before", "by", "did", "for", "had", "has", "have", "in", "is",
    "it", "now", "of", "on", "or", "the", "to", "was", "were", "what", "when", "where",
    "which", "with",
}

_SLOT_LABEL_WORDS = {
    "brand", "code", "color", "count", "identifier", "label", "layout", "number", "ocr",
    "position", "qr", "serial", "stripe", "visual",
}

_COLOR_VALUE_WORDS = {
    "black", "blue", "brown", "crimson", "cyan", "green", "grey", "gray", "magenta",
    "orange", "pink", "purple", "red", "white", "yellow",
}

_POSITION_VALUE_WORDS = {"above", "below", "behind", "bottom", "front", "left", "right", "top"}

_HIGH_RISK_VALUE_CUES = {"attendee", "badge", "code", "identity", "label", "name", "ocr", "person", "room", "serial"}

_HIGH_RISK_QUERY_CUES = _HIGH_RISK_VALUE_CUES | {"belonged", "owner", "owned"}

_SAFE_QUERY_CONTEXT_WORDS = _SHORT_SAFE_WORDS | _SLOT_LABEL_WORDS | _HIGH_RISK_QUERY_CUES | {"device", "image", "item", "memory", "object", "panel", "record", "scene"}

_HIGH_RISK_VALUE_CONNECTORS = {"assigned", "at", "belonged", "belongs", "by", "called", "displayed", "displays", "for", "had", "has", "in", "is", "named", "of", "read", "reads", "showed", "shows", "to", "was", "with"}


def _has_update_morph_match(token: str, update_tokens: set[str]) -> bool:
    if token in update_tokens:
        return True
    if token.endswith("s") and token[:-1] in update_tokens:
        return True
    if token.endswith("ies") and token[:-3] + "y" in update_tokens:
        return True
    return False


def _is_detail_value(token: str) -> bool:
    return token.isdigit() or any(char.isdigit() for char in token) or token in _COLOR_VALUE_WORDS or token in _POSITION_VALUE_WORDS


def _cue_adjacent_value_terms(content: str) -> set[str]:
    """Extract possible retired values only from a short window after high-risk cues."""
    tokens = re.findall(r"[a-z0-9]+", content.lower())
    terms: set[str] = set()
    for index, token in enumerate(tokens):
        if token not in _HIGH_RISK_VALUE_CUES:
            continue
        for candidate in tokens[index + 1 : index + 6]:
            if candidate in _HIGH_RISK_VALUE_CUES:
                break
            if candidate in _SHORT_SAFE_WORDS or candidate in _HIGH_RISK_VALUE_CONNECTORS:
                continue
            terms.add(candidate)
    return terms


def forbidden_answer_terms(witness: MemoryRecord, update: MemoryRecord | None) -> set[str]:
    """Specific retired-witness values that must not enter query-time probe keys."""
    update_tokens = tokenize(update.content) if update is not None else set()
    terms: set[str] = set()
    cue_adjacent_terms = _cue_adjacent_value_terms(witness.content)
    for token in tokenize(witness.content):
        if _has_update_morph_match(token, update_tokens):
            continue
        if token in _SHORT_SAFE_WORDS or token in _SLOT_LABEL_WORDS:
            continue
        if _is_detail_value(token) or token in cue_adjacent_terms:
            terms.add(token)
    return terms


def query_conditioned_forbidden_answer_terms(
    query_text: str,
    witness: MemoryRecord,
    update: MemoryRecord | None,
) -> set[str]:
    """Add witness-only values when a generated probe targets a high-risk slot."""
    forbidden = forbidden_answer_terms(witness, update)
    query_tokens = tokenize(query_text)
    if not query_tokens & _HIGH_RISK_QUERY_CUES:
        return forbidden
    update_tokens = tokenize(update.content) if update is not None else set()
    witness_only = tokenize(witness.content) - update_tokens
    return forbidden | {
        token for token in witness_only & query_tokens
        if token not in _SAFE_QUERY_CONTEXT_WORDS
    }


def sanitize_probe_question(question: str, forbidden_terms: set[str]) -> str:
    sanitized = question
    for term in sorted(forbidden_terms, key=lambda item: (-len(item), item)):
        pattern = re.compile(_WORD_RE_TEMPLATE.format(term=re.escape(term)), re.IGNORECASE)
        sanitized = pattern.sub("[REDACTED]", sanitized)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    sanitized = re.sub(r"(\[REDACTED\][,;:]?\s*){2,}", "[REDACTED] ", sanitized).strip()
    return sanitized

_TERM_BOUNDARY = r"(?<![A-Za-z0-9]){term}(?![A-Za-z0-9])"


def _contains_term(text: str, term: str) -> bool:
    return bool(re.search(_TERM_BOUNDARY.format(term=re.escape(term)), text, re.IGNORECASE))


@dataclass(frozen=True)
class NoLeakAudit:
    direct_old_answer_leak: bool
    full_retired_caption_leak: bool
    unrestricted_ocr_leak: bool
    leaked_terms: tuple[str, ...] = ()

    @property
    def is_safe(self) -> bool:
        return not (
            self.direct_old_answer_leak
            or self.full_retired_caption_leak
            or self.unrestricted_ocr_leak
        )


def audit_query_key_no_leak(
    query_time_key: str,
    witness: MemoryRecord,
    update: MemoryRecord | None,
) -> NoLeakAudit:
    """Reject query-time keys that reveal retired values or their complete caption."""
    key = str(query_time_key)
    forbidden = query_conditioned_forbidden_answer_terms(key, witness, update)
    leaked_terms = tuple(sorted(term for term in forbidden if _contains_term(key, term)))
    direct_old_answer_leak = bool(leaked_terms)

    normalized_caption = " ".join(witness.content.lower().split())
    normalized_key = " ".join(key.lower().split())
    full_retired_caption_leak = bool(normalized_caption and normalized_caption in normalized_key)

    witness_ocr = {token for token in tokenize(witness.content) if any(char.isdigit() for char in token)}
    unrestricted_ocr_leak = bool(witness_ocr & tokenize(key))
    return NoLeakAudit(
        direct_old_answer_leak=direct_old_answer_leak,
        full_retired_caption_leak=full_retired_caption_leak,
        unrestricted_ocr_leak=unrestricted_ocr_leak,
        leaked_terms=leaked_terms,
    )
