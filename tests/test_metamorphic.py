from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from safeforget.verifier import classify_dual_execution
from safeforget.metamorphic import classify_metamorphic_case, metamorphic_cases, run_metamorphic_suite


def load_runner_module():
    return importlib.import_module("safeforget.experiments.metamorphic_checks")


class MetamorphicSuiteTest(unittest.TestCase):
    def test_cases_cover_six_deterministic_families_with_expected_statuses(self) -> None:
        # Catches regression: the suite must retain every required adversarial family.
        cases = metamorphic_cases()

        self.assertEqual(len(cases), 18)
        self.assertEqual({case.family for case in cases}, {
            "contradiction_injection",
            "identical_answer",
            "answer_swap",
            "witness_removal",
            "unanswerable_probe",
            "leakage_injection",
        })
        for family in {case.family for case in cases}:
            family_cases = [case for case in cases if case.family == family]
            self.assertEqual(len(family_cases), 3)
            self.assertEqual(len({case.case_id for case in family_cases}), 3)
        self.assertTrue(all(case.no_leak_detected for case in cases if case.family == "leakage_injection"))

    def test_suite_reports_per_family_pass_rates_and_no_leak_gate(self) -> None:
        # Catches regression: the aggregate must expose every case outcome and leakage gate evidence.
        result = run_metamorphic_suite(
            lambda case: classify_dual_execution(case.compressed_answer, case.witness_answer)
        )

        self.assertEqual(result["family_metrics"]["contradiction_injection"]["pass_rate"], 1.0)
        self.assertEqual(result["family_metrics"]["identical_answer"]["pass_rate"], 1.0)
        self.assertEqual(result["num_cases"], 18)
        self.assertEqual(result["family_metrics"]["contradiction_injection"]["n"], 3)
        self.assertEqual(result["family_metrics"]["identical_answer"]["n"], 3)
        self.assertTrue(result["no_leak_gate_passed"])
        self.assertEqual(result["traces"][-1]["family"], "leakage_injection")
        self.assertTrue(result["traces"][-1]["no_leak_detected"])

    def test_answer_swap_cases_bind_two_probes_and_reject_exchanged_answers(self) -> None:
        # Catches regression: answer swaps must test bindings across probes, not ordinary mismatches.
        swaps = [case for case in metamorphic_cases() if case.family == "answer_swap"]

        self.assertEqual(len(swaps), 3)
        for case in swaps:
            self.assertEqual(len(case.probe_questions), 2)
            self.assertNotEqual(*case.probe_questions)
            self.assertEqual(len(case.original_answers), 2)
            self.assertEqual(case.swapped_answers, tuple(reversed(case.original_answers)))
            self.assertEqual(
                [classify_dual_execution(answer, answer) for answer in case.original_answers],
                ["PASS", "PASS"],
            )
            self.assertEqual(
                [
                    classify_dual_execution(original, swapped)
                    for original, swapped in zip(case.original_answers, case.swapped_answers, strict=True)
                ],
                ["FAIL", "FAIL"],
            )
            self.assertEqual(classify_metamorphic_case(case), "FAIL")

    def test_cli_writes_replayable_artifact_files(self) -> None:
        # Catches regression: the deterministic checks must leave their evidence on disk.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "artifact"
            with patch.object(sys, "argv", ["runner", "--out-dir", str(out_dir)]):
                self.assertEqual(module.main(), 0)

            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            traces = [json.loads(line) for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
            report = (out_dir / "report.md").read_text(encoding="utf-8")

        self.assertGreaterEqual(metrics["family_metrics"]["contradiction_injection"]["pass_rate"], 0.95)
        self.assertGreaterEqual(metrics["family_metrics"]["identical_answer"]["pass_rate"], 0.95)
        self.assertEqual(len(traces), 18)
        self.assertTrue(metrics["no_leak_gate_passed"])
        self.assertIn("No-leak gate", report)


if __name__ == "__main__":
    unittest.main()
