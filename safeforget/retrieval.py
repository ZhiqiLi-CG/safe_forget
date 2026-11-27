"""Shared lexical retriever and evidence metrics."""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from safeforget.worldmem import MemoryRecord, tokenize

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by",
    "for", "from", "has", "have", "how", "in", "is", "it", "of",
    "on", "or", "the", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "with", "now",
}


def _term_counts(text: str) -> Counter[str]:
    return Counter(t for t in tokenize(text) if t not in STOPWORDS)


def _timestamp_key(value: str) -> str:
    return value or ""


def rank_memories(question: str, candidates: Iterable[MemoryRecord], k: int = 5) -> list[str]:
    q_terms = _term_counts(question)
    q_set = set(q_terms)
    scored: list[tuple[float, str, str]] = []
    for memory in candidates:
        m_terms = _term_counts(memory.content)
        if not m_terms:
            overlap_score = 0.0
        else:
            overlap = sum(min(q_terms[t], m_terms[t]) for t in q_set & set(m_terms))
            overlap_score = overlap / math.sqrt(max(1, sum(m_terms.values())))
        scored.append((overlap_score, _timestamp_key(memory.timestamp), memory.memory_id))
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [memory_id for _, _, memory_id in scored[:k]]


def evidence_metrics(predicted_ids: list[str], gold_ids: list[str], k: int = 5) -> dict[str, float]:
    gold = list(dict.fromkeys(gold_ids))
    if not gold:
        return {"hit_at_k": 0.0, "recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    prefix = predicted_ids[:k]
    prefix_set = set(prefix)
    gold_set = set(gold)
    hits = len(prefix_set & gold_set)
    reciprocal = 0.0
    dcg = 0.0
    seen_gold: set[str] = set()
    for rank, memory_id in enumerate(prefix, start=1):
        if memory_id not in gold_set or memory_id in seen_gold:
            continue
        seen_gold.add(memory_id)
        if reciprocal == 0.0:
            reciprocal = 1.0 / rank
        dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return {
        "hit_at_k": 1.0 if hits else 0.0,
        "recall_at_k": hits / len(gold_set),
        "precision_at_k": hits / max(1, min(k, len(prefix))),
        "mrr": reciprocal,
        "ndcg_at_k": dcg / idcg if idcg else 0.0,
    }
