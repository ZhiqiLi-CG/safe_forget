"""Probe generation output: parsing, sanitization, the quality gate, and the stored probe record."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from safeforget.routes import _route_signature
from safeforget.sanitization import (
    NoLeakAudit,
    _contains_term,
    audit_query_key_no_leak,
    query_conditioned_forbidden_answer_terms,
    sanitize_probe_question,
)
from safeforget.worldmem import MemoryRecord


def _extract_json_text(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text.strip()


def parse_probe_generation(text: str) -> list[dict[str, Any]]:
    payload = json.loads(_extract_json_text(text))
    if isinstance(payload, dict):
        payload = payload.get("probes", [])
    if not isinstance(payload, list):
        raise ValueError("probe generation must decode to a list or {'probes': list}")

    probes: list[dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        key_terms = item.get("key_terms", [])
        if not isinstance(key_terms, list):
            key_terms = []
        probes.append(
            {
                "kind": str(item.get("kind", "unknown")).strip() or "unknown",
                "question": question,
                "key_terms": [str(term).strip() for term in key_terms if str(term).strip()],
                "probe_id": str(item.get("probe_id", f"probe_{index:03d}")),
            }
        )
    return probes


@dataclass(frozen=True)
class ProbeQuality:
    is_valid: bool
    invalid_reasons: tuple[str, ...]
    no_leak_audit: NoLeakAudit


def probe_quality_from_record(
    record: dict[str, Any],
    witness: MemoryRecord,
    update: MemoryRecord | None,
) -> ProbeQuality:
    """Validate probe usability before a probe can participate in certification."""
    reasons: list[str] = []
    query_time_key = str(record.get("query_time_key", "")).strip()
    if not query_time_key:
        reasons.append("missing_query_time_key")
    if not str(record.get("sanitized_question", "")).strip():
        reasons.append("missing_sanitized_question")
    kind = str(record.get("kind", "")).strip()
    if not kind or kind == "unknown":
        reasons.append("invalid_probe_kind")
    audit = audit_query_key_no_leak(query_time_key, witness, update)
    if not audit.is_safe:
        reasons.append("query_time_key_leak")
    return ProbeQuality(not reasons, tuple(reasons), audit)


def _sanitize_key_terms(key_terms: list[str], forbidden_terms: set[str]) -> list[str]:
    cleaned: list[str] = []
    forbidden_lower = {term.lower() for term in forbidden_terms}
    for term in key_terms:
        normalized = str(term).strip()
        if not normalized:
            continue
        if normalized.lower() in forbidden_lower:
            continue
        sanitized = sanitize_probe_question(normalized, forbidden_terms)
        if "[REDACTED]" in sanitized or not sanitized:
            continue
        if sanitized not in cleaned:
            cleaned.append(sanitized)
    return cleaned


def prepare_probe_records(
    sample_id: str,
    checkpoint_id: str,
    update: MemoryRecord,
    witness: MemoryRecord,
    raw_generation: str,
) -> list[dict[str, Any]]:
    raw_probes = parse_probe_generation(raw_generation)
    records: list[dict[str, Any]] = []
    for index, probe in enumerate(raw_probes):
        raw_question = str(probe["question"])
        raw_key_terms = [str(term) for term in probe.get("key_terms", [])]
        kind = str(probe.get("kind", "unknown")) or "unknown"
        forbidden = query_conditioned_forbidden_answer_terms(
            " ".join([kind, raw_question, *raw_key_terms]), witness, update
        )
        forbidden_hits = sorted(
            term for term in forbidden
            if _contains_term(raw_question, term) or any(_contains_term(key, term) for key in raw_key_terms)
        )
        sanitized_question = sanitize_probe_question(raw_question, forbidden)
        key_terms = _sanitize_key_terms(raw_key_terms, forbidden)
        query_time_key = " ".join(part for part in [kind, sanitized_question, " ".join(key_terms)] if part).strip()
        record = {
                "sample_id": sample_id,
                "checkpoint_id": checkpoint_id,
                "update_memory_id": update.memory_id,
                "witness_memory_id": witness.memory_id,
                "probe_id": f"{update.memory_id}:{witness.memory_id}:{index:03d}",
                "kind": kind,
                "sanitized_question": sanitized_question,
                "query_time_key": query_time_key,
                "key_terms": key_terms,
                "route_signature": _route_signature(kind, sanitized_question, key_terms),
                "forbidden_terms_removed": forbidden_hits,
                "raw_question_sha1": hashlib.sha1(raw_question.encode("utf-8")).hexdigest(),
                "status": "PENDING",
            }
        quality = probe_quality_from_record(record, witness, update)
        record["no_leak_audit"] = {
            **asdict(quality.no_leak_audit),
            "is_safe": quality.no_leak_audit.is_safe,
        }
        record["probe_quality"] = asdict(quality)
        records.append(record)
    return records
