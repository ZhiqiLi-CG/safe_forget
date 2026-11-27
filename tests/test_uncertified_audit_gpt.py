from __future__ import annotations

import importlib
import unittest


def load_module():
    return importlib.import_module("safeforget.experiments.uncertified_audit_gpt")


def decision(row_id: str, model: str, variant: str, label: str, probe: str = "VALID", witness: str = "SUPPORTED", gap: str = "GAP") -> dict[str, str]:
    return {
        "row_id": row_id,
        "model": model,
        "prompt_variant": variant,
        "retention_label": label,
        "probe_quality": probe,
        "witness_grounding": witness,
        "compressed_gap": gap,
    }


class GPTFamilyAuditTest(unittest.TestCase):
    def test_structured_semantic_requires_grounded_subquestions(self) -> None:
        module = load_module()
        good = decision("r1", "gpt-4o", "strict", "SEMANTIC_RISK")
        bad_probe = decision("r2", "gpt-4o", "strict", "SEMANTIC_RISK", probe="BAD")
        no_gap = decision("r3", "gpt-4o", "strict", "SEMANTIC_RISK", gap="NO_GAP")

        self.assertEqual(module.structured_decision_label(good), "SEMANTIC_RISK")
        self.assertEqual(module.structured_decision_label(bad_probe), "PROBE_OR_CONTEXT_BAD")
        self.assertEqual(module.structured_decision_label(no_gap), "PROBE_OR_CONTEXT_BAD")

    def test_cross_model_high_confidence_requires_same_model_majorities(self) -> None:
        module = load_module()
        rows = []
        for model in ("gpt-4o", "gpt-5"):
            rows.extend([
                decision("semantic", model, "strict", "SEMANTIC_RISK"),
                decision("semantic", model, "skeptical", "SEMANTIC_RISK", gap="AMBIGUOUS"),
                decision("semantic", model, "grounding_first", "PROBE_OR_CONTEXT_BAD", witness="UNSUPPORTED"),
                decision("protocol", model, "strict", "PROTOCOL_BOUNDARY", probe="BAD", witness="AMBIGUOUS", gap="AMBIGUOUS"),
                decision("protocol", model, "skeptical", "PROTOCOL_BOUNDARY", probe="BAD", witness="AMBIGUOUS", gap="AMBIGUOUS"),
            ])
        rows.extend([
            decision("disagree", "gpt-4o", "strict", "SEMANTIC_RISK"),
            decision("disagree", "gpt-4o", "skeptical", "SEMANTIC_RISK"),
            decision("disagree", "gpt-5", "strict", "PROBE_OR_CONTEXT_BAD", witness="UNSUPPORTED"),
            decision("disagree", "gpt-5", "skeptical", "PROBE_OR_CONTEXT_BAD", witness="UNSUPPORTED"),
        ])

        summary = module.summarize_gpt_family(rows, required_models=["gpt-4o", "gpt-5"])

        self.assertEqual(summary["label_counts"]["SEMANTIC_RISK"], 1)
        self.assertEqual(summary["label_counts"]["PROTOCOL_BOUNDARY"], 1)
        self.assertEqual(summary["label_counts"]["UNRESOLVED"], 1)
        self.assertEqual(summary["high_confidence_semantic_rows"], 1)
        self.assertEqual(summary["labels_by_row"]["semantic"], "SEMANTIC_RISK")
        self.assertEqual(summary["labels_by_row"]["disagree"], "UNRESOLVED")

    def test_reports_subjudgment_kappa_and_calibration_accuracy(self) -> None:
        module = load_module()
        rows = [
            decision("semantic", "gpt-4o", "strict", "SEMANTIC_RISK", probe="VALID", witness="SUPPORTED", gap="GAP") | {"gold_retention_label": "SEMANTIC_RISK", "gold_probe_valid": True, "gold_witness_supported": True, "gold_compressed_gap": True},
            decision("semantic", "gpt-5", "strict", "SEMANTIC_RISK", probe="VALID", witness="SUPPORTED", gap="GAP") | {"gold_retention_label": "SEMANTIC_RISK", "gold_probe_valid": True, "gold_witness_supported": True, "gold_compressed_gap": True},
            decision("bad", "gpt-4o", "strict", "PROBE_OR_CONTEXT_BAD", probe="BAD", witness="UNSUPPORTED", gap="NO_GAP") | {"gold_retention_label": "PROBE_OR_CONTEXT_BAD", "gold_probe_valid": False, "gold_witness_supported": False, "gold_compressed_gap": False},
            decision("bad", "gpt-5", "strict", "PROBE_OR_CONTEXT_BAD", probe="AMBIGUOUS", witness="UNSUPPORTED", gap="NO_GAP") | {"gold_retention_label": "PROBE_OR_CONTEXT_BAD", "gold_probe_valid": False, "gold_witness_supported": False, "gold_compressed_gap": False},
        ]

        summary = module.summarize_gpt_family(rows, required_models=["gpt-4o", "gpt-5"])

        self.assertIn("probe_valid", summary["subjudgment_pairwise_binary_cohen_kappa"])
        self.assertAlmostEqual(1.0, summary["subjudgment_mean_binary_cohen_kappa"])
        calibration = summary["synthetic_calibration"]
        self.assertEqual(2, calibration["num_gold_rows"])
        self.assertAlmostEqual(1.0, calibration["cross_model_label_accuracy"])
        self.assertAlmostEqual(1.0, calibration["subjudgment_accuracy"]["witness_supported"])

    def test_can_attach_synthetic_calibration_without_mixing_real_policy_rows(self) -> None:
        module = load_module()
        summary = module.summarize_gpt_family([
            decision("real", "gpt-4o", "strict", "SEMANTIC_RISK"),
            decision("real", "gpt-5", "strict", "SEMANTIC_RISK"),
        ], required_models=["gpt-4o", "gpt-5"])
        calibration_payload = {
            "summary": {
                "synthetic_calibration": {"num_gold_rows": 12, "cross_model_label_accuracy": 1.0},
                "subjudgment_mean_binary_cohen_kappa": 0.67,
            }
        }

        merged = module.attach_synthetic_calibration(summary, calibration_payload)

        self.assertEqual(1, merged["num_rows"])
        self.assertEqual(12, merged["synthetic_calibration"]["num_gold_rows"])
        self.assertAlmostEqual(0.67, merged["synthetic_calibration_subjudgment_kappa"])

    def test_synthetic_calibration_reports_cross_model_confusion_matrix(self) -> None:
        module = load_module()
        rows = [
            decision("semantic_missed", "gpt-4o", "strict", "SEMANTIC_RISK", probe="VALID", witness="SUPPORTED", gap="GAP") | {"gold_retention_label": "SEMANTIC_RISK", "gold_probe_valid": True, "gold_witness_supported": True, "gold_compressed_gap": True},
            decision("semantic_missed", "gpt-5", "strict", "PROBE_OR_CONTEXT_BAD", probe="VALID", witness="UNSUPPORTED", gap="GAP") | {"gold_retention_label": "SEMANTIC_RISK", "gold_probe_valid": True, "gold_witness_supported": True, "gold_compressed_gap": True},
            decision("bad_ok", "gpt-4o", "strict", "PROBE_OR_CONTEXT_BAD", probe="BAD", witness="UNSUPPORTED", gap="NO_GAP") | {"gold_retention_label": "PROBE_OR_CONTEXT_BAD", "gold_probe_valid": False, "gold_witness_supported": False, "gold_compressed_gap": False},
            decision("bad_ok", "gpt-5", "strict", "PROBE_OR_CONTEXT_BAD", probe="BAD", witness="UNSUPPORTED", gap="NO_GAP") | {"gold_retention_label": "PROBE_OR_CONTEXT_BAD", "gold_probe_valid": False, "gold_witness_supported": False, "gold_compressed_gap": False},
        ]

        summary = module.summarize_gpt_family(rows, required_models=["gpt-4o", "gpt-5"])
        confusion = summary["synthetic_calibration"]["cross_model_label_confusion"]

        self.assertEqual(1, confusion["SEMANTIC_RISK"]["UNRESOLVED"])
        self.assertEqual(1, confusion["PROBE_OR_CONTEXT_BAD"]["PROBE_OR_CONTEXT_BAD"])

    def test_perturb_semantic_labels_demotes_only_high_confidence_semantic_rows(self) -> None:
        module = load_module()
        labels = {f"s{i}": "SEMANTIC_RISK" for i in range(10)} | {"bad": "PROBE_OR_CONTEXT_BAD", "unresolved": "UNRESOLVED"}

        perturbed = module.perturb_semantic_labels(labels, flip_rate=0.3, seed=11)
        repeated = module.perturb_semantic_labels(labels, flip_rate=0.3, seed=11)

        self.assertEqual(repeated, perturbed)
        demoted = [rid for rid in labels if labels[rid] == "SEMANTIC_RISK" and perturbed[rid] == "PROBE_OR_CONTEXT_BAD"]
        self.assertEqual(3, len(demoted))
        self.assertEqual("PROBE_OR_CONTEXT_BAD", perturbed["bad"])
        self.assertEqual("UNRESOLVED", perturbed["unresolved"])


if __name__ == "__main__":
    unittest.main()
