from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.probe_budget")


class WorldMemProbeBudgetCurveTest(unittest.TestCase):
    def test_limits_probe_rows_per_witness_with_stable_order(self) -> None:
        # Catches regression: the probe-budget curve must spend K probes per
        # candidate witness, not K rows globally or K rows per generation seed.
        module = load_runner_module()
        rows = [
            {"sample_id": "s1", "witness_memory_id": "w1", "probe_id": "u:w1:002:seed:2", "generation_seed": 2},
            {"sample_id": "s1", "witness_memory_id": "w1", "probe_id": "u:w1:000:seed:1", "generation_seed": 1},
            {"sample_id": "s1", "witness_memory_id": "w1", "probe_id": "u:w1:001:seed:1", "generation_seed": 1},
            {"sample_id": "s1", "witness_memory_id": "w2", "probe_id": "u:w2:001:seed:1", "generation_seed": 1},
            {"sample_id": "s1", "witness_memory_id": "w2", "probe_id": "u:w2:000:seed:1", "generation_seed": 1},
            {"sample_id": "s2", "witness_memory_id": "w1", "probe_id": "u:w1:000:seed:1", "generation_seed": 1},
        ]

        limited = module.limit_probe_rows_per_witness(rows, 2)

        self.assertEqual(
            [
                ("s1", "w1", "u:w1:000:seed:1"),
                ("s1", "w1", "u:w1:001:seed:1"),
                ("s1", "w2", "u:w2:000:seed:1"),
                ("s1", "w2", "u:w2:001:seed:1"),
                ("s2", "w1", "u:w1:000:seed:1"),
            ],
            [(row["sample_id"], row["witness_memory_id"], row["probe_id"]) for row in limited],
        )

    def test_summarizes_curve_rows_from_cached_gate_metrics(self) -> None:
        # Catches regression: probe-budget numbers must be generated
        # from metrics.json files, not typed directly into LaTeX.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = root / "kall" / "metrics.json"
            full.parent.mkdir(parents=True)
            full.write_text(json.dumps({
                "config": {"probe_limit": 0, "input_probe_rows": 9, "used_probe_rows": 9},
                "coverage": {"num_preserved_witnesses": 3, "num_certified_witnesses": 4},
                "future_needed_witnesses": {"executable_safe_forget": {"unsafe_deletion_rate": 0.10, "future_needed_retention_rate": 0.90}},
                "split_metrics": {
                    "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.1, "avg_witnesses": 0.0}},
                    "executable_fail_only": {"impacted_hard_update": {"recall_at_k": 0.2, "avg_witnesses": 1.0}},
                    "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.4, "avg_witnesses": 3.0}},
                    "exec_typed_route_trigger": {"impacted_hard_update": {"recall_at_k": 0.35, "avg_witnesses": 2.0}},
                },
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 5, "delta": 0.3, "ci_low": 0.1, "ci_high": 0.5},
                        "executable_safe_forget - executable_fail_only": {"n": 5, "delta": 0.2, "ci_low": 0.05, "ci_high": 0.4},
                    }
                },
            }), encoding="utf-8")
            small = root / "k1" / "metrics.json"
            small.parent.mkdir()
            small.write_text(json.dumps({
                "config": {"probe_limit": 1, "input_probe_rows": 9, "used_probe_rows": 4},
                "coverage": {"num_preserved_witnesses": 2, "num_certified_witnesses": 4},
                "future_needed_witnesses": {"executable_safe_forget": {"unsafe_deletion_rate": 0.25, "future_needed_retention_rate": 0.75}},
                "split_metrics": {
                    "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.1, "avg_witnesses": 0.0}},
                    "executable_fail_only": {"impacted_hard_update": {"recall_at_k": 0.2, "avg_witnesses": 1.0}},
                    "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.3, "avg_witnesses": 2.0}},
                    "exec_typed_route_trigger": {"impacted_hard_update": {"recall_at_k": 0.25, "avg_witnesses": 1.2}},
                },
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 5, "delta": 0.2, "ci_low": 0.02, "ci_high": 0.4},
                        "executable_safe_forget - executable_fail_only": {"n": 5, "delta": 0.1, "ci_low": 0.01, "ci_high": 0.2},
                    }
                },
            }), encoding="utf-8")

            summary = module.summarize_probe_budget_curve([small, full], split="impacted_hard_update")

        self.assertEqual([1, 0], [row["probe_limit"] for row in summary["curve"]])
        self.assertAlmostEqual(4.0 / 9.0, summary["curve"][0]["used_probe_fraction"])
        self.assertAlmostEqual(0.3, summary["curve"][0]["safe_forget_recall"])
        self.assertAlmostEqual(0.1, summary["curve"][0]["safe_forget_vs_fail_only_delta"])
        self.assertAlmostEqual(0.25, summary["curve"][0]["safe_forget_unsafe_deletion_rate"])
        self.assertAlmostEqual(0.75, summary["curve"][0]["safe_forget_future_needed_retention_rate"])
        self.assertAlmostEqual(0.75, summary["curve"][0]["recall_fraction_of_full"])
        report = module.render_report(summary)
        self.assertIn("Probe limit", report)
        self.assertIn("0.750", report)


    def test_future_needed_deletion_counts_unique_witnesses_per_sample(self) -> None:
        # Catches regression: false deletion must count each future-needed witness
        # once per sample, not once per downstream question.
        module = load_runner_module()
        traces = []
        for question, gold in [("q1", ["w1"]), ("q2", ["w1", "w2"]), ("q3", [])]:
            for policy, selected in [
                ("all_certified_witnesses", ["w1", "w2", "w3"]),
                ("executable_safe_forget", ["w1", "w3"]),
                ("executable_fail_only", ["w3"]),
                ("state_table_no_test", []),
            ]:
                traces.append({
                    "sample_id": "s1",
                    "checkpoint_id": f"c-{question}",
                    "question": question,
                    "policy": policy,
                    "splits": ["impacted_hard_update"],
                    "gold_memory_ids": gold,
                    "selected_witness_ids": selected,
                    "metrics": {"recall_at_k": 0.0},
                })

        summary = module.future_needed_deletion_by_policy(traces, split="impacted_hard_update")

        safe = summary["executable_safe_forget"]
        self.assertEqual(2.0, safe["future_needed_witnesses"])
        self.assertEqual(1.0, safe["unsafe_deleted_future_needed_witnesses"])
        self.assertAlmostEqual(0.5, safe["unsafe_deletion_rate"])
        self.assertAlmostEqual(0.5, safe["future_needed_retention_rate"])
        state = summary["state_table_no_test"]
        self.assertAlmostEqual(1.0, state["unsafe_deletion_rate"])
