"""Deterministic verifier: the status of a probe from its two branch answers."""
from __future__ import annotations

import re
from typing import Literal

from safeforget.sanitization import _SHORT_SAFE_WORDS
from safeforget.worldmem import tokenize


CertificateStatus = Literal["PASS", "FAIL", "UNCERTIFIED"]

_ABSTAIN_RE = re.compile(
    r"\b(unknown|not enough information|insufficient information|cannot determine|can't determine|cannot answer|not provided|not specified|no information)\b",
    re.IGNORECASE,
)


def _answer_tokens(answer: str) -> set[str]:
    return {token for token in tokenize(answer) if token not in _SHORT_SAFE_WORDS}


def _is_abstention(answer: str) -> bool:
    return bool(_ABSTAIN_RE.search(answer)) or not _answer_tokens(answer)


def classify_dual_execution(compressed_answer: str, witness_answer: str) -> CertificateStatus:
    witness_abstains = _is_abstention(witness_answer)
    compressed_abstains = _is_abstention(compressed_answer)
    if witness_abstains:
        return "UNCERTIFIED"
    if compressed_abstains:
        return "FAIL"

    compressed_tokens = _answer_tokens(compressed_answer)
    witness_tokens = _answer_tokens(witness_answer)
    if not witness_tokens:
        return "UNCERTIFIED"
    overlap = len(compressed_tokens & witness_tokens) / max(1, len(compressed_tokens | witness_tokens))
    return "PASS" if overlap >= 0.8 else "FAIL"
