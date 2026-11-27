"""Retrieval evaluation of the retention policies on WorldMemArena questions."""
from __future__ import annotations

import math
from collections import Counter
from statistics import mean
from typing import Any, Iterable

from safeforget.policies import (
    EXECUTABLE_GATE_POLICIES,
    HARD_UPDATE_TYPES,
    VALUE_SCORE_BUDGET_MULTIPLIERS,
    _active_plus_witnesses,
    _certified_witness_ids,
    _preserved_witness_ids,
    _probe_key_trigger,
    _scaled_matched_budget,
    _top_random,
    _top_recent,
    _top_static_loss,
    _top_transition_summary,
    _top_transition_verifier,
    _top_value_score,
    _topup_fail_only,
    _typed_route_trigger,
)
from safeforget.retrieval import STOPWORDS, evidence_metrics
from safeforget.worldmem import MemoryRecord, QuestionRecord, WorldMemSample, build_state_index, tokenize

EVAL_SPLITS = (
    "all",
    "hard_update",
    "certified_sample_hard_update",
    "impacted_hard_update",
    "other",
)


def _rank_term_counts(text: str) -> Counter[str]:
    return Counter(token for token in tokenize(text) if token not in STOPWORDS)


def _timestamp_key(value: str) -> str:
    return value or ""


def _rank_with_cached_terms(
    q_terms: Counter[str],
    candidates: list[MemoryRecord],
    memory_terms: dict[str, Counter[str]],
    k: int,
) -> list[str]:
    q_set = set(q_terms)
    scored: list[tuple[float, str, str]] = []
    for memory in candidates:
        m_terms = memory_terms[memory.memory_id]
        if not m_terms:
            overlap_score = 0.0
        else:
            overlap = sum(min(q_terms[token], m_terms[token]) for token in q_set & set(m_terms))
            overlap_score = overlap / math.sqrt(max(1, sum(m_terms.values())))
        scored.append((overlap_score, _timestamp_key(memory.timestamp), memory.memory_id))
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [memory_id for _score, _timestamp, memory_id in scored[:k]]


def _aggregate(rows: list[dict[str, float]], candidate_counts: list[int], witness_counts: list[int]) -> dict[str, float]:
    if not rows:
        return {
            "n": 0.0,
            "hit_at_k": 0.0,
            "recall_at_k": 0.0,
            "precision_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "avg_candidates": 0.0,
            "avg_witnesses": 0.0,
        }
    keys = ("hit_at_k", "recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")
    return {
        "n": float(len(rows)),
        **{key: mean(row[key] for row in rows) for key in keys},
        "avg_candidates": mean(candidate_counts),
        "avg_witnesses": mean(witness_counts),
    }


def _question_splits(sample: WorldMemSample, question: QuestionRecord, cert_index: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    if question.question_type not in HARD_UPDATE_TYPES:
        return ["all", "other"]
    splits = ["all", "hard_update"]
    eligible = _certified_witness_ids(cert_index, sample.sample_id)
    if eligible:
        splits.append("certified_sample_hard_update")
    if set(question.evidence_memory_ids) & eligible:
        splits.append("impacted_hard_update")
    return splits


def _candidate_memories(index, selected_witnesses: set[str]):
    if not selected_witnesses:
        return index.candidates("FR", "state_table_no_test")
    return _active_plus_witnesses(index, selected_witnesses)


def evaluate_worldmem_executable_gate(
    samples: list[WorldMemSample],
    cert_index: dict[str, dict[str, dict[str, Any]]],
    k: int = 5,
    random_seeds: Iterable[int] = (20260730,),
    probe_key_budget: int = 0,
    value_scores: dict[tuple[str, str], float] | None = None,
) -> dict[str, Any]:
    random_policies = tuple(f"same_count_random_seed{seed}" for seed in random_seeds)
    fail_topup_random_policies = tuple(f"fail_only_topup_random_seed{seed}" for seed in random_seeds)
    value_score_policies = tuple(policy for policy, _multiplier in VALUE_SCORE_BUDGET_MULTIPLIERS) if value_scores else ()
    policies = (*EXECUTABLE_GATE_POLICIES, *value_score_policies, *random_policies, *fail_topup_random_policies)
    rows = {policy: {split: [] for split in EVAL_SPLITS} for policy in policies}
    candidate_counts = {policy: {split: [] for split in EVAL_SPLITS} for policy in policies}
    witness_counts = {policy: {split: [] for split in EVAL_SPLITS} for policy in policies}
    traces: list[dict[str, Any]] = []

    for sample in samples:
        index = build_state_index(sample)
        active = index.candidates("FR", "state_table_no_test")
        active_ids = {memory.memory_id for memory in active}
        memory_terms = {memory.memory_id: _rank_term_counts(memory.content) for memory in index.memories}
        eligible = _certified_witness_ids(cert_index, sample.sample_id)
        preserved = _preserved_witness_ids(cert_index, sample.sample_id)
        matched = len(preserved)
        fixed_selections: dict[str, set[str]] = {
            "state_table_no_test": set(),
            "executable_safe_forget": preserved,
            "exec_probe_key_trigger": set(),
            "exec_typed_route_trigger": set(),
            "executable_fail_only": _preserved_witness_ids(cert_index, sample.sample_id, fail_only=True),
            "fail_only_topup_recent": _topup_fail_only(sample, cert_index, "fail_only_topup_recent"),
            "fail_only_topup_static_loss": _topup_fail_only(sample, cert_index, "fail_only_topup_static_loss"),
            "same_count_recent": _top_recent(sample, eligible, matched),
            "same_count_static_loss": _top_static_loss(sample, eligible, matched),
            "same_count_transition_summary": set(),
            "same_count_transition_verifier": set(),
            "all_certified_witnesses": eligible,
        }
        if value_scores:
            for policy, multiplier in VALUE_SCORE_BUDGET_MULTIPLIERS:
                fixed_selections[policy] = _top_value_score(sample, eligible, _scaled_matched_budget(matched, multiplier), value_scores)
        for seed in random_seeds:
            fixed_selections[f"same_count_random_seed{seed}"] = _top_random(sample.sample_id, eligible, matched, seed)
            fixed_selections[f"fail_only_topup_random_seed{seed}"] = _topup_fail_only(sample, cert_index, f"fail_only_topup_random_seed{seed}")

        candidate_cache: dict[frozenset[str], list[MemoryRecord]] = {}

        def candidates_for(selected: set[str]) -> list[MemoryRecord]:
            key = frozenset(selected)
            if key not in candidate_cache:
                candidate_cache[key] = _candidate_memories(index, selected)
            return candidate_cache[key]

        for question in sample.questions:
            split_names = _question_splits(sample, question, cert_index)
            gold_ids = list(question.evidence_memory_ids)
            is_hard_update = question.question_type in HARD_UPDATE_TYPES
            q_terms = _rank_term_counts(question.question)
            for policy in policies:
                if not is_hard_update:
                    selected = set()
                elif policy == "exec_probe_key_trigger":
                    limit = probe_key_budget if probe_key_budget > 0 else None
                    selected = _probe_key_trigger(sample.sample_id, question, cert_index, limit=limit, allowed_witness_ids=preserved)
                elif policy == "exec_typed_route_trigger":
                    limit = probe_key_budget if probe_key_budget > 0 else None
                    selected = _typed_route_trigger(sample.sample_id, question, cert_index, limit=limit, allowed_witness_ids=preserved)
                elif policy == "probe_key_trigger":
                    limit = probe_key_budget if probe_key_budget > 0 else None
                    selected = _probe_key_trigger(sample.sample_id, question, cert_index, limit=limit)
                elif policy == "probe_key_same_count":
                    selected = _probe_key_trigger(sample.sample_id, question, cert_index, limit=matched)
                elif policy == "same_count_transition_summary":
                    selected = _top_transition_summary(sample, question, cert_index, eligible, matched)
                elif policy == "same_count_transition_verifier":
                    selected = _top_transition_verifier(sample, question, eligible, matched)
                else:
                    selected = fixed_selections[policy]
                candidates = candidates_for(selected)
                candidate_ids = {memory.memory_id for memory in candidates}
                predicted = _rank_with_cached_terms(q_terms, candidates, memory_terms, k=k)
                metrics = evidence_metrics(predicted, gold_ids, k=k)
                witness_count = len(candidate_ids - active_ids)
                for split in split_names:
                    rows[policy][split].append(metrics)
                    candidate_counts[policy][split].append(len(candidates))
                    witness_counts[policy][split].append(witness_count)
                traces.append(
                    {
                        "sample_id": sample.sample_id,
                        "source_path": sample.source_path,
                        "domain": sample.domain,
                        "family": sample.family,
                        "dataset": sample.dataset,
                        "checkpoint_id": question.checkpoint_id,
                        "question_type": question.question_type,
                        "splits": split_names,
                        "policy": policy,
                        "question": question.question,
                        "gold_memory_ids": gold_ids,
                        "predicted_memory_ids": predicted,
                        "metrics": metrics,
                        "candidate_count": len(candidates),
                        "active_witness_count": witness_count,
                        "selected_witness_ids": sorted(selected),
                        "eligible_certificate_witness_count": len(eligible),
                        "preserved_certificate_witness_count": len(preserved),
                    }
                )

    split_metrics = {
        policy: {
            split: _aggregate(rows[policy][split], candidate_counts[policy][split], witness_counts[policy][split])
            for split in EVAL_SPLITS
        }
        for policy in policies
    }
    return {
        "policies": list(policies),
        "split_metrics": split_metrics,
        "traces": traces,
        "coverage": certificate_coverage(samples, cert_index),
    }


def certificate_coverage(samples: list[WorldMemSample], cert_index: dict[str, dict[str, dict[str, Any]]]) -> dict[str, float]:
    sample_ids = {sample.sample_id for sample in samples}
    certified_sample_ids = sample_ids & set(cert_index)
    eligible_witnesses = sum(len(witnesses) for sample_id, witnesses in cert_index.items() if sample_id in sample_ids)
    preserved_witnesses = sum(
        1
        for sample_id, witnesses in cert_index.items()
        if sample_id in sample_ids
        for row in witnesses.values()
        if row.get("preserve_fail_uncert")
    )
    hard_questions = 0
    impacted_hard_questions = 0
    certified_sample_hard_questions = 0
    for sample in samples:
        eligible = _certified_witness_ids(cert_index, sample.sample_id)
        for question in sample.questions:
            if question.question_type not in HARD_UPDATE_TYPES:
                continue
            hard_questions += 1
            if eligible:
                certified_sample_hard_questions += 1
            if set(question.evidence_memory_ids) & eligible:
                impacted_hard_questions += 1
    return {
        "num_samples": float(len(samples)),
        "num_certified_samples": float(len(certified_sample_ids)),
        "num_certified_witnesses": float(eligible_witnesses),
        "num_preserved_witnesses": float(preserved_witnesses),
        "preserved_witness_rate": preserved_witnesses / max(1, eligible_witnesses),
        "num_hard_update_questions": float(hard_questions),
        "num_certified_sample_hard_update_questions": float(certified_sample_hard_questions),
        "num_impacted_hard_update_questions": float(impacted_hard_questions),
        "impacted_hard_update_question_rate": impacted_hard_questions / max(1, hard_questions),
    }
