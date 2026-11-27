"""Dual execution of a probe and the per-witness certificate index built from the executed rows."""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from safeforget.verifier import classify_dual_execution


def execute_probe_record(
    record: dict[str, Any],
    compressed_answer: str,
    witness_answer: str,
) -> dict[str, Any]:
    executed = dict(record)
    executed["compressed_answer"] = compressed_answer
    executed["witness_answer"] = witness_answer
    executed["status"] = classify_dual_execution(compressed_answer, witness_answer)
    return executed


def _is_route_safe_query_key(row: dict[str, Any]) -> bool:
    """Return whether a generated query key is allowed to route future queries."""

    quality = row.get("probe_quality")
    audit = row.get("no_leak_audit")
    return (
        isinstance(quality, dict)
        and quality.get("is_valid") is True
        and isinstance(audit, dict)
        and audit.get("is_safe") is True
    )


def build_certificate_index(
    rows: Iterable[dict[str, Any]],
    preserve_statuses: Iterable[str] = ("FAIL", "UNCERTIFIED"),
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate executable probe rows by sample and retired witness.

    A witness is preservable if any generated probe for that witness has a status in
    ``preserve_statuses``. PASS-only witnesses are considered safely forgotten.
    Query-time trigger keys are retained only when their probe metadata explicitly
    passes both probe-quality and no-leak checks.
    """

    preserve = {status.upper() for status in preserve_statuses}
    by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id", ""))
        witness_id = str(row.get("witness_memory_id", ""))
        if not sample_id or not witness_id:
            continue
        sample_entry = by_sample.setdefault(sample_id, {})
        witness_entry = sample_entry.setdefault(
            witness_id,
            {
                "sample_id": sample_id,
                "witness_memory_id": witness_id,
                "update_memory_id": str(row.get("update_memory_id", "")),
                "probe_ids": [],
                "query_time_keys": [],
                "route_signatures": [],
                "unsafe_query_time_key_count": 0,
                "status_counts": {},
                "preserve_fail_uncert": False,
                "preserve_fail_only": False,
            },
        )
        status = str(row.get("status", "PENDING")).upper()
        counts = Counter(witness_entry["status_counts"])
        counts[status] += 1
        witness_entry["status_counts"] = dict(counts)
        witness_entry["preserve_fail_uncert"] = witness_entry["preserve_fail_uncert"] or status in preserve
        witness_entry["preserve_fail_only"] = witness_entry["preserve_fail_only"] or status == "FAIL"
        probe_id = str(row.get("probe_id", ""))
        if probe_id:
            witness_entry["probe_ids"].append(probe_id)
        key = str(row.get("query_time_key", "")).strip()
        if key:
            if _is_route_safe_query_key(row):
                witness_entry["query_time_keys"].append(key)
                signature = row.get("route_signature")
                if isinstance(signature, dict):
                    safe_signature = dict(signature)
                    safe_signature["status"] = status
                    witness_entry["route_signatures"].append(safe_signature)
            else:
                witness_entry["unsafe_query_time_key_count"] += 1
    return by_sample
