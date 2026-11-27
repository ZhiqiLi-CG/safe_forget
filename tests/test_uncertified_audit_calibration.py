from __future__ import annotations

import importlib
import unittest


def load_module():
    return importlib.import_module("safeforget.experiments.uncertified_audit_calibration")


class GPTAuditCalibrationTest(unittest.TestCase):
    def test_build_synthetic_cases_balances_known_labels_and_subjudgments(self) -> None:
        module = load_module()

        cases = module.build_synthetic_cases(repeats=2)

        self.assertEqual(12, len(cases))
        labels = [case["row"]["gold_retention_label"] for case in cases]
        self.assertEqual(4, labels.count("SEMANTIC_RISK"))
        self.assertEqual(8, labels.count("PROBE_OR_CONTEXT_BAD"))
        self.assertTrue(any(case["row"]["gold_probe_valid"] is False for case in cases))
        self.assertTrue(any(case["row"]["gold_witness_supported"] is False for case in cases))
        self.assertTrue(any(case["row"]["gold_compressed_gap"] is False for case in cases))
        self.assertGreaterEqual(len({case["row"]["kind"] for case in cases}), 6)

    def test_default_synthetic_cases_are_large_enough_for_calibration_claim(self) -> None:
        module = load_module()

        cases = module.build_synthetic_cases()

        self.assertGreaterEqual(len(cases), 50)
        labels = [case["row"]["gold_retention_label"] for case in cases]
        self.assertGreaterEqual(labels.count("SEMANTIC_RISK"), 15)
        self.assertGreaterEqual(labels.count("PROBE_OR_CONTEXT_BAD"), 30)

    def test_decision_from_response_preserves_gold_fields_for_family_summary(self) -> None:
        module = load_module()
        case = module.build_synthetic_cases(repeats=1)[0]

        decision = module._decision_from_response(
            case,
            "gpt-test",
            "strict",
            {"content": '{"probe_quality":"VALID","witness_grounding":"SUPPORTED","compressed_gap":"GAP","retention_label":"SEMANTIC_RISK","rationale":"witness contains the omitted color"}', "usage": {}},
        )

        self.assertEqual("SEMANTIC_RISK", decision["gold_retention_label"])
        self.assertTrue(decision["gold_probe_valid"])
        self.assertEqual("SEMANTIC_RISK", decision["retention_label"])
        self.assertIn("synthetic_semantic_risk", decision["row_id"])


if __name__ == "__main__":
    unittest.main()
