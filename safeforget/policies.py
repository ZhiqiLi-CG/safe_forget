"""Retention policies and matched-budget controls: which witnesses each policy makes available."""
from __future__ import annotations

import hashlib
import math
from typing import Any

from safeforget.retrieval import STOPWORDS
from safeforget.worldmem import MemoryRecord, QuestionRecord, WorldMemSample, build_state_index, tokenize

HARD_UPDATE_TYPES = {"VU", "DU", "MC", "TTL", "CMR"}

DETAIL_TOKENS = {
    "above", "below", "behind", "black", "blue", "bottom", "brown",
    "code", "color", "count", "crimson", "cyan", "dark", "front",
    "green", "grey", "gray", "id", "label", "left", "logo",
    "number", "orange", "pink", "purple", "qr", "red", "right",
    "serial", "stripe", "top", "white", "yellow",
}


def _meaningful_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOPWORDS}


def _active_plus_witnesses(index, selected_witness_ids: set[str]):
    active = index.candidates("FR", "state_table_no_test")
    active_ids = {memory.memory_id for memory in active}
    candidate_ids = active_ids | selected_witness_ids
    return [memory for memory in index.memories if memory.memory_id in candidate_ids]


def _is_detail_token(token: str) -> bool:
    return token.isdigit() or token in DETAIL_TOKENS


def _certificate_loss_score(witness, update) -> float:
    witness_tokens = _meaningful_tokens(witness.content)
    update_tokens = _meaningful_tokens(update.content) if update else set()
    if not witness_tokens:
        return 0.0
    lost_tokens = witness_tokens - update_tokens
    shared_tokens = witness_tokens & update_tokens
    detail_loss = sum(1 for token in lost_tokens if _is_detail_token(token))
    lost_ratio = len(lost_tokens) / max(1, len(witness_tokens))
    return len(lost_tokens) + (2.0 * detail_loss) + (0.25 * len(shared_tokens)) + lost_ratio

EXECUTABLE_GATE_POLICIES = (
    "state_table_no_test",
    "executable_safe_forget",
    "exec_probe_key_trigger",
    "exec_typed_route_trigger",
    "executable_fail_only",
    "fail_only_topup_recent",
    "fail_only_topup_static_loss",
    "same_count_recent",
    "same_count_static_loss",
    "same_count_transition_summary",
    "same_count_transition_verifier",
    "probe_key_trigger",
    "probe_key_same_count",
    "all_certified_witnesses",
)

VALUE_SCORE_BUDGET_MULTIPLIERS = (
    ("value_score_budget_080", 0.8),
    ("same_count_value_score", 1.0),
    ("value_score_budget_120", 1.2),
)

VALUE_SCORE_BUDGET_MULTIPLIER_BY_POLICY = dict(VALUE_SCORE_BUDGET_MULTIPLIERS)


def _scaled_matched_budget(matched: int, multiplier: float) -> int:
    if matched <= 0:
        return 0
    if multiplier < 1.0:
        return max(1, math.floor(matched * multiplier))
    if multiplier > 1.0:
        return max(1, math.ceil(matched * multiplier))
    return matched


def _certified_witness_ids(cert_index: dict[str, dict[str, dict[str, Any]]], sample_id: str) -> set[str]:
    return set(cert_index.get(sample_id, {}))


def _preserved_witness_ids(cert_index: dict[str, dict[str, dict[str, Any]]], sample_id: str, fail_only: bool = False) -> set[str]:
    field = "preserve_fail_only" if fail_only else "preserve_fail_uncert"
    return {wid for wid, row in cert_index.get(sample_id, {}).items() if bool(row.get(field))}


def _witness_candidates(index) -> list[tuple[str, MemoryRecord | None, MemoryRecord]]:
    by_id = {memory.memory_id: memory for memory in index.memories}
    rows: list[tuple[str, MemoryRecord | None, MemoryRecord]] = []
    for update_id, witness_ids in index.witness_by_update.items():
        update = by_id.get(update_id)
        for witness_id in witness_ids:
            witness = by_id.get(witness_id)
            if witness is not None:
                rows.append((update.timestamp if update else "", update, witness))
    return rows


def _matched_budget(cert_index: dict[str, dict[str, dict[str, Any]]], sample_id: str) -> int:
    return len(_preserved_witness_ids(cert_index, sample_id))


def _eligible_witness_rows(sample: WorldMemSample, cert_index: dict[str, dict[str, dict[str, Any]]]):
    eligible = _certified_witness_ids(cert_index, sample.sample_id)
    if not eligible:
        return []
    index = build_state_index(sample)
    rows = []
    for timestamp, update, witness in _witness_candidates(index):
        if witness.memory_id in eligible:
            rows.append((timestamp, update, witness))
    return rows


def _top_recent(sample: WorldMemSample, eligible: set[str], limit: int) -> set[str]:
    if limit <= 0:
        return set()
    index = build_state_index(sample)
    scored = [(timestamp, witness.memory_id) for timestamp, _update, witness in _witness_candidates(index) if witness.memory_id in eligible]
    scored.sort(reverse=True)
    return {witness_id for _timestamp, witness_id in scored[:limit]}


def _top_static_loss(sample: WorldMemSample, eligible: set[str], limit: int) -> set[str]:
    if limit <= 0:
        return set()
    index = build_state_index(sample)
    scored = []
    for timestamp, update, witness in _witness_candidates(index):
        if witness.memory_id in eligible:
            scored.append((_certificate_loss_score(witness, update), timestamp, witness.memory_id))
    scored.sort(reverse=True)
    return {witness_id for _score, _timestamp, witness_id in scored[:limit]}


def _top_value_score(
    sample: WorldMemSample,
    eligible: set[str],
    limit: int,
    value_scores: dict[tuple[str, str], float] | None,
) -> set[str]:
    if limit <= 0 or not value_scores:
        return set()
    index = build_state_index(sample)
    scored = []
    for timestamp, _update, witness in _witness_candidates(index):
        if witness.memory_id not in eligible:
            continue
        score = float(value_scores.get((sample.sample_id, witness.memory_id), 0.0))
        scored.append((score, timestamp, witness.memory_id))
    scored.sort(reverse=True)
    return {witness_id for _score, _timestamp, witness_id in scored[:limit]}


def _top_transition_verifier(
    sample: WorldMemSample,
    question: QuestionRecord,
    eligible: set[str],
    limit: int,
) -> set[str]:
    """Select certified witnesses whose update transition best matches the question."""

    if limit <= 0:
        return set()
    query_tokens = _meaningful_tokens(question.question)
    scored = []
    for timestamp, update, witness in _witness_candidates(build_state_index(sample)):
        if witness.memory_id not in eligible:
            continue
        witness_tokens = _meaningful_tokens(witness.content)
        update_tokens = _meaningful_tokens(update.content) if update else set()
        transition_tokens = witness_tokens | update_tokens
        changed_or_retired_tokens = witness_tokens ^ update_tokens
        score = len(query_tokens & transition_tokens) + len(query_tokens & changed_or_retired_tokens)
        scored.append((score, timestamp, witness.memory_id))
    scored.sort(reverse=True)
    return {witness_id for _score, _timestamp, witness_id in scored[:limit]}


def _top_random(sample_id: str, eligible: set[str], limit: int, random_seed: int) -> set[str]:
    if limit <= 0:
        return set()
    scored = []
    for witness_id in eligible:
        digest = hashlib.sha1(f"{random_seed}|{sample_id}|{witness_id}".encode("utf-8")).hexdigest()
        scored.append((digest, witness_id))
    scored.sort()
    return {witness_id for _digest, witness_id in scored[:limit]}


def _probe_key_score(question: QuestionRecord, cert_row: dict[str, Any]) -> float:
    query_tokens = _meaningful_tokens(question.question)
    if not query_tokens:
        return 0.0
    key_tokens: set[str] = set()
    for key in cert_row.get("query_time_keys", []):
        key_tokens.update(_meaningful_tokens(str(key)))
    if not key_tokens:
        return 0.0
    overlap = len(query_tokens & key_tokens)
    return overlap / max(1, len(query_tokens))


def _probe_key_trigger(
    sample_id: str,
    question: QuestionRecord,
    cert_index: dict[str, dict[str, dict[str, Any]]],
    limit: int | None = None,
    allowed_witness_ids: set[str] | None = None,
) -> set[str]:
    scored = []
    for witness_id, cert_row in cert_index.get(sample_id, {}).items():
        if allowed_witness_ids is not None and witness_id not in allowed_witness_ids:
            continue
        score = _probe_key_score(question, cert_row)
        if score <= 0:
            continue
        scored.append((score, witness_id))
    scored.sort(reverse=True)
    capped = scored if limit is None else scored[:limit]
    return {witness_id for _score, witness_id in capped}


def _signature_terms(signature: dict[str, Any]) -> set[str]:
    terms: set[str] = set()
    for field in ("key_terms", "entity_terms", "slot_terms", "temporal_terms"):
        value = signature.get(field, [])
        if isinstance(value, list):
            terms.update(str(term).lower() for term in value if str(term).strip())
    kind = str(signature.get("kind", "")).strip().lower()
    if kind:
        terms.update(_meaningful_tokens(kind.replace("_", " ")))
    return {term for term in terms if not any(char.isdigit() for char in term)}


def _typed_route_score(question: QuestionRecord, cert_row: dict[str, Any]) -> float:
    query_tokens = _meaningful_tokens(question.question)
    if not query_tokens:
        return 0.0
    best = 0.0
    for signature in cert_row.get("route_signatures", []):
        if not isinstance(signature, dict):
            continue
        entity = {str(term).lower() for term in signature.get("entity_terms", [])}
        slot = {str(term).lower() for term in signature.get("slot_terms", [])}
        temporal = {str(term).lower() for term in signature.get("temporal_terms", [])}
        key_terms = {str(term).lower() for term in signature.get("key_terms", [])}
        score = (
            2.0 * len(query_tokens & entity)
            + 2.0 * len(query_tokens & slot)
            + 1.0 * len(query_tokens & temporal)
            + 0.5 * len(query_tokens & key_terms)
        ) / max(1.0, float(len(query_tokens)))
        best = max(best, score)
    return best


def _typed_route_trigger(
    sample_id: str,
    question: QuestionRecord,
    cert_index: dict[str, dict[str, dict[str, Any]]],
    limit: int | None = None,
    allowed_witness_ids: set[str] | None = None,
) -> set[str]:
    scored = []
    for witness_id, cert_row in cert_index.get(sample_id, {}).items():
        if allowed_witness_ids is not None and witness_id not in allowed_witness_ids:
            continue
        score = _typed_route_score(question, cert_row)
        if score <= 0:
            continue
        scored.append((score, witness_id))
    scored.sort(reverse=True)
    capped = scored if limit is None else scored[:limit]
    return {witness_id for _score, witness_id in capped}


def _top_transition_summary(
    sample: WorldMemSample,
    question: QuestionRecord,
    cert_index: dict[str, dict[str, dict[str, Any]]],
    eligible: set[str],
    limit: int,
) -> set[str]:
    if limit <= 0:
        return set()
    query_tokens = _meaningful_tokens(question.question)
    if not query_tokens:
        return set()
    index = build_state_index(sample)
    scored = []
    for timestamp, update, witness in _witness_candidates(index):
        if witness.memory_id not in eligible:
            continue
        cert_row = cert_index.get(sample.sample_id, {}).get(witness.memory_id, {})
        summary_terms: set[str] = set()
        if update is not None:
            summary_terms.update(_meaningful_tokens(update.content))
        for key in cert_row.get("query_time_keys", []):
            summary_terms.update(_meaningful_tokens(str(key)))
        for signature in cert_row.get("route_signatures", []):
            if isinstance(signature, dict):
                summary_terms.update(_signature_terms(signature))
        summary_terms = {term for term in summary_terms if not any(char.isdigit() for char in term)}
        overlap = len(query_tokens & summary_terms)
        if overlap <= 0:
            continue
        score = overlap / max(1.0, float(len(query_tokens)))
        scored.append((score, timestamp, witness.memory_id))
    scored.sort(reverse=True)
    return {witness_id for _score, _timestamp, witness_id in scored[:limit]}


def _topup_fail_only(
    sample: WorldMemSample,
    cert_index: dict[str, dict[str, dict[str, Any]]],
    policy: str,
    random_seed: int = 20260730,
) -> set[str]:
    sample_id = sample.sample_id
    eligible = _certified_witness_ids(cert_index, sample_id)
    fail_only = _preserved_witness_ids(cert_index, sample_id, fail_only=True)
    target_budget = _matched_budget(cert_index, sample_id)
    needed = max(0, target_budget - len(fail_only))
    if needed <= 0:
        return set(fail_only)
    pool = eligible - fail_only
    if policy == "fail_only_topup_recent":
        supplement = _top_recent(sample, pool, needed)
    elif policy == "fail_only_topup_static_loss":
        supplement = _top_static_loss(sample, pool, needed)
    elif policy.startswith("fail_only_topup_random_seed"):
        seed = int(policy.removeprefix("fail_only_topup_random_seed"))
        supplement = _top_random(sample_id, pool, needed, seed)
    else:
        raise ValueError(f"unknown fail-only top-up policy: {policy}")
    return set(fail_only) | set(supplement)


def selected_witness_ids(
    policy: str,
    sample: WorldMemSample,
    question: QuestionRecord,
    cert_index: dict[str, dict[str, dict[str, Any]]],
    witness_budget: int = 0,
    random_seed: int = 20260730,
    value_scores: dict[tuple[str, str], float] | None = None,
) -> set[str]:
    """Return retired witnesses activated by a certificate-aware policy.

    ``witness_budget`` is retained for CLI symmetry; matched policies use the number
    of FAIL/UNCERTIFIED witnesses in the same sample as their budget.
    """

    if question.question_type not in HARD_UPDATE_TYPES:
        return set()
    sample_id = sample.sample_id
    eligible = _certified_witness_ids(cert_index, sample_id)
    matched = _matched_budget(cert_index, sample_id)
    if policy == "state_table_no_test":
        return set()
    if policy == "executable_safe_forget":
        return _preserved_witness_ids(cert_index, sample_id)
    if policy == "exec_probe_key_trigger":
        preserved = _preserved_witness_ids(cert_index, sample_id)
        limit = witness_budget if witness_budget > 0 else None
        return _probe_key_trigger(sample_id, question, cert_index, limit=limit, allowed_witness_ids=preserved)
    if policy == "exec_typed_route_trigger":
        preserved = _preserved_witness_ids(cert_index, sample_id)
        limit = witness_budget if witness_budget > 0 else None
        return _typed_route_trigger(sample_id, question, cert_index, limit=limit, allowed_witness_ids=preserved)
    if policy == "executable_fail_only":
        return _preserved_witness_ids(cert_index, sample_id, fail_only=True)
    if policy in {"fail_only_topup_recent", "fail_only_topup_static_loss"} or policy.startswith("fail_only_topup_random_seed"):
        return _topup_fail_only(sample, cert_index, policy, random_seed)
    if policy == "all_certified_witnesses":
        return eligible
    if policy == "same_count_recent":
        return _top_recent(sample, eligible, matched)
    if policy == "same_count_static_loss":
        return _top_static_loss(sample, eligible, matched)
    if policy in VALUE_SCORE_BUDGET_MULTIPLIER_BY_POLICY:
        multiplier = VALUE_SCORE_BUDGET_MULTIPLIER_BY_POLICY[policy]
        return _top_value_score(sample, eligible, _scaled_matched_budget(matched, multiplier), value_scores)
    if policy == "same_count_transition_summary":
        return _top_transition_summary(sample, question, cert_index, eligible, matched)
    if policy == "same_count_transition_verifier":
        return _top_transition_verifier(sample, question, eligible, matched)
    if policy == "probe_key_trigger":
        limit = witness_budget if witness_budget > 0 else None
        return _probe_key_trigger(sample_id, question, cert_index, limit=limit)
    if policy == "probe_key_same_count":
        return _probe_key_trigger(sample_id, question, cert_index, limit=matched)
    if policy.startswith("same_count_random_seed"):
        seed = int(policy.removeprefix("same_count_random_seed"))
        return _top_random(sample_id, eligible, matched, seed)
    raise ValueError(f"unknown policy: {policy}")
