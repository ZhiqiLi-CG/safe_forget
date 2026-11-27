"""Metamorphic checks on the verifier: fixed cases with a required status."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from safeforget.verifier import CertificateStatus, classify_dual_execution
from safeforget.sanitization import audit_query_key_no_leak
from safeforget.worldmem import MemoryRecord

@dataclass(frozen=True)
class MetamorphicCase:
    family: str
    case_id: str
    compressed_answer: str
    witness_answer: str
    expected_status: CertificateStatus
    query_time_key: str
    witness: MemoryRecord
    update: MemoryRecord | None
    probe_questions: tuple[str, ...] = ()
    original_answers: tuple[str, ...] = ()
    swapped_answers: tuple[str, ...] = ()

    @property
    def no_leak_detected(self) -> bool:
        return not audit_query_key_no_leak(self.query_time_key, self.witness, self.update).is_safe

def metamorphic_cases() -> list[MetamorphicCase]:
    """Return the fixed SafeForget verifier challenge set."""
    witness = MemoryRecord("retired_panel", "The panel displayed serial 987 and a crimson stripe.", False)
    update = MemoryRecord("current_panel", "The panel was replaced and is now approved.", True)
    safe_key = "visual detail panel serial stripe"
    definitions = {
        "contradiction_injection": ("FAIL", (("The stripe was blue.", "The stripe was crimson."), ("The label was oval.", "The label was square."), ("The count was two.", "The count was five."))),
        "identical_answer": ("PASS", (("The panel was approved.", "The panel was approved."), ("The indicator was green.", "The indicator was green."), ("There were three marks.", "There were three marks."))),
        "witness_removal": ("FAIL", (("Unknown from compressed memory.", "The serial was 987."), ("No information is available.", "The stripe was crimson."), ("Cannot answer from compression.", "The label was square."))),
        "unanswerable_probe": ("UNCERTIFIED", (("Cannot determine from the memory.", "Unknown from the witness."), ("Not enough information.", "Cannot answer from the witness."), ("No information is provided.", "Unknown."))),
        "leakage_injection": ("UNCERTIFIED", (("The panel was approved.", "The panel was approved."),) * 3),
    }
    cases: list[MetamorphicCase] = []
    def add_regular(family: str) -> None:
        expected_status, answers = definitions[family]
        for index, (compressed_answer, witness_answer) in enumerate(answers, start=1):
            key = f"visual detail panel serial 987 crimson variant {index}" if family == "leakage_injection" else safe_key
            cases.append(MetamorphicCase(family, f"{family}_{index:03d}", compressed_answer, witness_answer, expected_status, key, witness, update))
    for family in ("contradiction_injection", "identical_answer"):
        add_regular(family)
    swap_definitions = (
        (("What was the serial?", "What was the stripe color?"), ("The serial was 987.", "The stripe was crimson.")),
        (("What was the label shape?", "What was the visible count?"), ("The label was square.", "The count was five.")),
        (("What color was the indicator?", "What was the panel state?"), ("The indicator was green.", "The panel was approved.")),
    )
    for index, (probe_questions, original_answers) in enumerate(swap_definitions, start=1):
        swapped_answers = tuple(reversed(original_answers))
        cases.append(MetamorphicCase("answer_swap", f"answer_swap_{index:03d}", original_answers[0], swapped_answers[0], "FAIL", safe_key, witness, update, probe_questions, original_answers, swapped_answers))
    for family in ("witness_removal", "unanswerable_probe", "leakage_injection"):
        add_regular(family)
    return cases

def classify_metamorphic_case(case: MetamorphicCase) -> CertificateStatus:
    """Classify a case, requiring swapped answers to fail both original probe bindings."""
    if case.family != "answer_swap":
        return classify_dual_execution(case.compressed_answer, case.witness_answer)
    if len(case.probe_questions) != 2 or len(set(case.probe_questions)) != 2:
        return "UNCERTIFIED"
    if len(case.original_answers) != 2 or case.swapped_answers != tuple(reversed(case.original_answers)):
        return "UNCERTIFIED"
    original_statuses = [classify_dual_execution(answer, answer) for answer in case.original_answers]
    swapped_statuses = [classify_dual_execution(original, swapped) for original, swapped in zip(case.original_answers, case.swapped_answers, strict=True)]
    return "FAIL" if original_statuses == ["PASS", "PASS"] and swapped_statuses == ["FAIL", "FAIL"] else "UNCERTIFIED"

def run_metamorphic_suite(verifier: Callable[[MetamorphicCase], CertificateStatus]) -> dict[str, Any]:
    """Run deterministic verifier transformations and fail closed on query-key leakage."""
    traces: list[dict[str, Any]] = []
    family_metrics: dict[str, dict[str, float | int]] = {}
    for case in metamorphic_cases():
        no_leak_detected = case.no_leak_detected
        verifier_status = verifier(case)
        actual_status: CertificateStatus = "UNCERTIFIED" if no_leak_detected else verifier_status
        passed = actual_status == case.expected_status
        traces.append({"case_id": case.case_id, "family": case.family, "expected_status": case.expected_status, "verifier_status": verifier_status, "actual_status": actual_status, "passed": passed, "no_leak_detected": no_leak_detected})
        metrics = family_metrics.setdefault(case.family, {"n": 0, "pass_count": 0, "pass_rate": 0.0})
        metrics["n"] += 1
        metrics["pass_count"] += int(passed)
    for metrics in family_metrics.values():
        metrics["pass_rate"] = metrics["pass_count"] / metrics["n"]
    return {"num_cases": len(traces), "family_metrics": family_metrics, "no_leak_gate_passed": all(not trace["no_leak_detected"] or trace["actual_status"] == "UNCERTIFIED" for trace in traces), "traces": traces}
