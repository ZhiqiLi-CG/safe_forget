from __future__ import annotations

import importlib
import unittest


def load_runner_module():
    return importlib.import_module("safeforget.experiments.uncertified_reason_ablation")


class WorldMemUncertifiedReasonAblationTest(unittest.TestCase):
    def test_rewrite_keeps_failures_and_only_selected_uncertified_reason(self) -> None:
        # Catches regression: reason ablations must keep the same candidate universe while disabling non-selected UNCERTIFIED retention.
        module = load_runner_module()
        rows = [
            {"status": "FAIL", "sample_id": "s", "witness_memory_id": "w_fail"},
            {"status": "UNCERTIFIED", "sample_id": "s", "witness_memory_id": "w_unsafe", "failure_stage": "probe_validation", "probe_quality": {"invalid_reasons": ["query_time_key_leak"]}},
            {"status": "UNCERTIFIED", "sample_id": "s", "witness_memory_id": "w_unknown", "compressed_answer": "UNKNOWN", "witness_answer": "UNKNOWN", "probe_quality": {"invalid_reasons": []}},
        ]

        rewritten = module.rewrite_uncertified_rows_for_reason(rows, "unsafe_key")

        self.assertEqual([row["status"] for row in rewritten], ["FAIL", "UNCERTIFIED", "PASS"])
        self.assertEqual(rewritten[2]["ablation_original_status"], "UNCERTIFIED")
        self.assertEqual(rewritten[2]["ablation_removed_reason"], "unanswerable_witness")
        self.assertNotIn("ablation_removed_reason", rewritten[1])

    def test_reason_inventory_counts_rows_and_uncertified_only_witnesses(self) -> None:
        module = load_runner_module()
        rows = [
            {"status": "UNCERTIFIED", "sample_id": "s", "witness_memory_id": "w_unsafe", "failure_stage": "probe_validation", "probe_quality": {"invalid_reasons": ["query_time_key_leak"]}},
            {"status": "UNCERTIFIED", "sample_id": "s", "witness_memory_id": "w_unknown", "compressed_answer": "UNKNOWN", "witness_answer": "UNKNOWN", "probe_quality": {"invalid_reasons": []}},
            {"status": "FAIL", "sample_id": "s", "witness_memory_id": "w_mixed"},
            {"status": "UNCERTIFIED", "sample_id": "s", "witness_memory_id": "w_mixed", "failure_stage": "zero_valid_probes"},
        ]

        inventory = module.reason_inventory(rows)

        self.assertEqual(inventory["rows"], {
            "malformed_or_no_valid_probe": 1,
            "unanswerable_witness": 1,
            "unsafe_key": 1,
        })
        self.assertEqual(inventory["uncertified_only_witnesses"], {
            "unanswerable_witness": 1,
            "unsafe_key": 1,
        })

    def test_render_tex_exports_sorted_positive_reason_rows(self) -> None:
        module = load_runner_module()
        payload = {
            "reason_inventory": {"rows": {"unsafe_key": 2, "unanswerable_witness": 5}},
            "ablations": {
                "unsafe_key": {
                    "impacted_hard_update": {"recall_at_k": 0.25, "avg_witnesses": 1.2},
                    "safe_vs_fail_only_impacted_delta": {"delta": 0.03, "ci_low": 0.01, "ci_high": 0.05, "n": 10},
                },
                "unanswerable_witness": {
                    "impacted_hard_update": {"recall_at_k": 0.32, "avg_witnesses": 1.8},
                    "safe_vs_fail_only_impacted_delta": {"delta": 0.08, "ci_low": 0.04, "ci_high": 0.12, "n": 10},
                },
            },
        }

        tex = module.render_tex(payload)

        self.assertIn("\\resizebox{\\columnwidth}{!}{%", tex)
        self.assertIn("unanswerable witness & 5 & 0.3200 & 1.80 & +0.0800", tex)
        self.assertIn("unsafe route metadata & 2 & 0.2500 & 1.20 & +0.0300", tex)
        self.assertLess(tex.index("unanswerable witness"), tex.index("unsafe route metadata"))


if __name__ == "__main__":
    unittest.main()
