"""Selection of samples and of update-witness pairs for a certificate run."""
from __future__ import annotations

from typing import Any


def select_evenly_spaced(items: list[Any], limit: int) -> list[Any]:
    if limit < 0 or limit >= len(items):
        return list(items)
    if limit == 0 or not items:
        return []
    if limit == 1:
        return [items[0]]
    last = len(items) - 1
    indexes = [round(i * last / (limit - 1)) for i in range(limit)]
    return [items[index] for index in indexes]


def select_grouped_by_sample(items: list[Any], sample_limit: int, pairs_per_sample: int) -> list[Any]:
    """Select multiple evenly spaced pairs inside evenly spread samples.

    The first tuple field must be ``sample_id``. Several pairs per sample keep
    the matched-budget controls distinguishable from the certificate policies.
    """

    if sample_limit <= 0 or pairs_per_sample <= 0 or not items:
        return []
    groups: dict[str, list[Any]] = {}
    for item in items:
        sample_id = str(item[0])
        groups.setdefault(sample_id, []).append(item)
    eligible_groups = [group for group in groups.values() if group]
    selected_groups = select_evenly_spaced(eligible_groups, sample_limit)
    selected: list[Any] = []
    for group in selected_groups:
        selected.extend(select_evenly_spaced(group, pairs_per_sample))
    return selected


def dedupe_update_witness_pairs(items: list[Any]) -> list[Any]:
    """Drop duplicate ``(sample_id, update_memory_id, witness_memory_id)`` tuples in order."""

    seen: set[tuple[str, str, str]] = set()
    deduped: list[Any] = []
    for item in items:
        sample_id = str(item[0])
        update_id = str(item[2].memory_id)
        witness_id = str(item[3].memory_id)
        key = (sample_id, update_id, witness_id)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped
