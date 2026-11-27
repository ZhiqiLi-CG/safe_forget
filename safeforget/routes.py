"""Route stored for a probe: its kind and sanitized terms, split into entity, slot and temporal terms."""
from __future__ import annotations

from safeforget.worldmem import tokenize

SLOT_TERMS = {
    "background", "brand", "color", "count", "direction", "label", "location",
    "number", "object", "person", "room", "route", "shape", "sign", "state",
    "status", "text",
}

TEMPORAL_TERMS = {
    "after", "before", "changed", "earlier", "first", "last", "latest",
    "new", "now", "old", "previous", "replaced",
}

SIGNATURE_STOPWORDS = {
    "a", "an", "and", "answer", "did", "does", "had", "has", "have",
    "is", "it", "of", "on", "or", "the", "there", "this", "to", "was",
    "were", "what", "when", "where", "which", "with", "redacted",
}


def _meaningful_signature_terms(text: str) -> list[str]:
    terms: list[str] = []
    for token in tokenize(text):
        if token in SIGNATURE_STOPWORDS:
            continue
        if any(char.isdigit() for char in token):
            continue
        if token not in terms:
            terms.append(token)
    return terms


def _route_signature(kind: str, sanitized_question: str, key_terms: list[str]) -> dict[str, object]:
    terms: list[str] = []
    for term in [*key_terms, *_meaningful_signature_terms(sanitized_question)]:
        normalized = str(term).strip().lower()
        if not normalized or normalized in SIGNATURE_STOPWORDS:
            continue
        if any(char.isdigit() for char in normalized):
            continue
        if normalized not in terms:
            terms.append(normalized)
    slot_terms = [term for term in terms if term in SLOT_TERMS]
    temporal_terms = [term for term in terms if term in TEMPORAL_TERMS]
    entity_terms = [term for term in terms if term not in SLOT_TERMS and term not in TEMPORAL_TERMS][:8]
    return {
        "kind": str(kind).strip() or "unknown",
        "key_terms": terms[:16],
        "entity_terms": entity_terms,
        "slot_terms": slot_terms[:8],
        "temporal_terms": temporal_terms[:8],
    }
