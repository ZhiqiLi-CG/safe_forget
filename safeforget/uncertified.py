"""Reason of an UNCERTIFIED probe row."""
from __future__ import annotations

import re
from typing import Any

_ABSTAIN_RE = re.compile(
    r"\b(unknown|not enough information|insufficient information|cannot determine|can't determine|cannot answer|not provided|not specified|no information)\b",
    re.IGNORECASE,
)


def _is_abstention(value: object) -> bool:
    text = str(value or "").strip()
    return not text or bool(_ABSTAIN_RE.search(text))


def classify_uncertified_reason(row: dict[str, Any]) -> str:
    """Map an UNCERTIFIED trace row to its reason."""
    if str(row.get("status", "")).upper() != "UNCERTIFIED":
        return ""
    failure_stage = str(row.get("failure_stage") or "")
    probe_quality = row.get("probe_quality") or {}
    invalid_reasons = set(probe_quality.get("invalid_reasons") or []) if isinstance(probe_quality, dict) else set()
    if failure_stage == "probe_validation" or "query_time_key_leak" in invalid_reasons:
        return "unsafe_key"
    if failure_stage == "zero_valid_probes":
        return "malformed_or_no_valid_probe"
    if "error" in failure_stage:
        return "execution_error"
    if _is_abstention(row.get("witness_answer")):
        return "unanswerable_witness"
    if _is_abstention(row.get("compressed_answer")):
        return "compressed_abstention_other"
    return "other_valid_uncertified"
