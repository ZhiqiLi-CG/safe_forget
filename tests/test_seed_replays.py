from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.seed_replays")


class WorldMemSeedRobustnessTest(unittest.TestCase):
    def test_group_rows_by_seed_uses_generation_seed(self) -> None:
        module = load_runner_module()

        grouped = module.group_rows_by_seed([
            {"generation_seed": 2, "status": "PASS"},
            {"generation_seed": "1", "status": "FAIL"},
            {"generation_seed": 2, "status": "UNCERTIFIED"},
        ])

        self.assertEqual([1, 2], sorted(grouped))
        self.assertEqual(["FAIL"], [row["status"] for row in grouped[1]])
        self.assertEqual(2, len(grouped[2]))

    def test_mean_std_uses_sample_standard_deviation(self) -> None:
        module = load_runner_module()

        row = module.mean_std([1.0, 2.0, 3.0])

        self.assertEqual(2.0, row["mean"])
        self.assertEqual(1.0, row["std"])
        self.assertEqual(1.0, row["min"])
        self.assertEqual(3.0, row["max"])

    def test_summarize_seed_metrics_exports_delta_statistics(self) -> None:
        module = load_runner_module()
        per_seed = {
            11: {
                "split_metrics": {
                    "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.30, "avg_witnesses": 2.0}},
                    "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.10, "avg_witnesses": 0.0}},
                },
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 10, "delta": 0.20, "ci_low": 0.10, "ci_high": 0.30},
                    }
                },
            },
            12: {
                "split_metrics": {
                    "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.34, "avg_witnesses": 3.0}},
                    "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.10, "avg_witnesses": 0.0}},
                },
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 10, "delta": 0.24, "ci_low": 0.12, "ci_high": 0.34},
                    }
                },
            },
        }

        summary = module.summarize_seed_metrics(per_seed)

        self.assertEqual([11, 12], summary["seeds"])
        self.assertEqual(2, summary["num_seeds"])
        self.assertAlmostEqual(0.22, summary["deltas"]["executable_safe_forget - state_table_no_test"]["delta"]["mean"])
        self.assertEqual(2, summary["deltas"]["executable_safe_forget - state_table_no_test"]["positive_ci_low_count"])
        self.assertAlmostEqual(0.32, summary["policies"]["executable_safe_forget"]["recall_at_k"]["mean"])

    def test_write_outputs_creates_metrics_and_report(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            payload = {"summary": {"num_seeds": 1, "seeds": [7], "deltas": {}, "policies": {}}, "per_seed": {}}

            module.write_outputs(payload, out_dir)

            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertIn("Seed Robustness", (out_dir / "report.md").read_text(encoding="utf-8"))
            self.assertEqual(payload, json.loads((out_dir / "metrics.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
