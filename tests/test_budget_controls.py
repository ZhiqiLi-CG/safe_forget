from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.budget_controls")


class WorldMemBudgetControlsTest(unittest.TestCase):
    def test_summarizes_random_mean_and_cluster_bootstrap_by_sample(self) -> None:
        # Catches regression: the random baseline must be averaged per question and
        # the sensitivity interval must resample sample clusters, not individual rows.
        module = load_runner_module()
        traces = [
            {
                "sample_id": "s1",
                "checkpoint_id": "c1",
                "question": "q1",
                "policy": "executable_safe_forget",
                "splits": ["impacted_hard_update"],
                "metrics": {"recall_at_k": 1.0},
                "active_witness_count": 2,
            },
            {
                "sample_id": "s1",
                "checkpoint_id": "c1",
                "question": "q1",
                "policy": "same_count_random_seed1",
                "splits": ["impacted_hard_update"],
                "metrics": {"recall_at_k": 0.0},
                "active_witness_count": 2,
            },
            {
                "sample_id": "s1",
                "checkpoint_id": "c1",
                "question": "q1",
                "policy": "same_count_random_seed2",
                "splits": ["impacted_hard_update"],
                "metrics": {"recall_at_k": 0.5},
                "active_witness_count": 2,
            },
            {
                "sample_id": "s2",
                "checkpoint_id": "c2",
                "question": "q2",
                "policy": "executable_safe_forget",
                "splits": ["impacted_hard_update"],
                "metrics": {"recall_at_k": 0.5},
                "active_witness_count": 3,
            },
            {
                "sample_id": "s2",
                "checkpoint_id": "c2",
                "question": "q2",
                "policy": "same_count_random_seed1",
                "splits": ["impacted_hard_update"],
                "metrics": {"recall_at_k": 0.5},
                "active_witness_count": 3,
            },
            {
                "sample_id": "s2",
                "checkpoint_id": "c2",
                "question": "q2",
                "policy": "same_count_random_seed2",
                "splits": ["impacted_hard_update"],
                "metrics": {"recall_at_k": 0.0},
                "active_witness_count": 3,
            },
        ]

        summary = module.analyze_budget_controls(traces, split="impacted_hard_update", n_resamples=50)

        random_mean = summary["budget_controls"]["same_count_random_mean"]
        self.assertEqual(2, random_mean["num_seeds"])
        self.assertAlmostEqual(0.25, random_mean["recall_at_k"])
        self.assertAlmostEqual(2.5, random_mean["avg_witnesses"])

        delta = summary["comparisons"]["executable_safe_forget - same_count_random_mean"]
        self.assertEqual(2.0, delta["question_bootstrap"]["n"])
        self.assertEqual(2.0, delta["cluster_bootstrap"]["n_clusters"])
        self.assertAlmostEqual(0.5, delta["question_bootstrap"]["delta"])
        self.assertAlmostEqual(0.5, delta["cluster_bootstrap"]["delta"])


    def test_summarizes_fail_only_topup_random_mean_and_comparison(self) -> None:
        # Catches regression: top-up controls must be averaged separately from same-count random controls.
        module = load_runner_module()
        traces = []
        for policy, recall, witnesses in [
            ("state_table_no_test", 0.1, 0),
            ("executable_safe_forget", 0.8, 3),
            ("exec_typed_route_trigger", 0.6, 2),
            ("executable_fail_only", 0.4, 1),
            ("fail_only_topup_random_seed1", 0.6, 3),
            ("fail_only_topup_random_seed2", 0.2, 3),
            ("fail_only_topup_recent", 0.5, 3),
            ("fail_only_topup_static_loss", 0.7, 3),
        ]:
            traces.append({
                "sample_id": "s1",
                "checkpoint_id": "c1",
                "question": "q1",
                "policy": policy,
                "splits": ["impacted_hard_update"],
                "metrics": {"recall_at_k": recall},
                "active_witness_count": witnesses,
            })

        summary = module.analyze_budget_controls(traces, split="impacted_hard_update", n_resamples=20)

        topup = summary["budget_controls"]["fail_only_topup_random_mean"]
        self.assertEqual(2, topup["num_seeds"])
        self.assertAlmostEqual(0.4, topup["recall_at_k"])
        self.assertAlmostEqual(3.0, topup["avg_witnesses"])
        self.assertIn("executable_safe_forget - fail_only_topup_random_mean", summary["comparisons"])
        self.assertAlmostEqual(0.4, summary["comparisons"]["executable_safe_forget - fail_only_topup_random_mean"]["question_bootstrap"]["delta"])
        self.assertIn("executable_safe_forget - state_table_no_test", summary["comparisons"])
        self.assertAlmostEqual(0.7, summary["comparisons"]["executable_safe_forget - state_table_no_test"]["cluster_bootstrap"]["delta"])
        self.assertIn("exec_typed_route_trigger - state_table_no_test", summary["comparisons"])
        self.assertAlmostEqual(0.5, summary["comparisons"]["exec_typed_route_trigger - state_table_no_test"]["question_bootstrap"]["delta"])

    def test_summarizes_future_needed_witness_deletion_by_sample(self) -> None:
        # Catches regression: unsafe deletion must be counted over unique future-needed
        # witnesses per sample, not duplicated once per impacted question.
        module = load_runner_module()
        traces = []
        for question, gold in [("q1", ["w1", "outside"]), ("q2", ["w2"])]:
            for policy, selected in [
                ("all_certified_witnesses", ["w1", "w2", "w3"]),
                ("state_table_no_test", []),
                ("executable_fail_only", ["w3"]),
                ("executable_safe_forget", ["w1", "w3"]),
                ("same_count_random_seed1", ["w2"]),
                ("same_count_random_seed2", ["w1"]),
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
                    "active_witness_count": len(selected),
                })

        summary = module.analyze_budget_controls(traces, split="impacted_hard_update", n_resamples=20)

        safe = summary["future_needed_witnesses"]["executable_safe_forget"]
        self.assertEqual(1.0, safe["n_samples"])
        self.assertEqual(3.0, safe["candidate_witnesses"])
        self.assertEqual(2.0, safe["future_needed_witnesses"])
        self.assertEqual(1.0, safe["unsafe_deleted_future_needed_witnesses"])
        self.assertAlmostEqual(0.5, safe["unsafe_deletion_rate"])
        self.assertAlmostEqual(0.5, safe["future_needed_retention_rate"])
        self.assertEqual(1.0, safe["deleted_candidate_witnesses"])
        self.assertAlmostEqual(1.0 / 3.0, safe["candidate_deletion_rate"])

        state = summary["future_needed_witnesses"]["state_table_no_test"]
        self.assertEqual(2.0, state["unsafe_deleted_future_needed_witnesses"])
        self.assertAlmostEqual(1.0, state["unsafe_deletion_rate"])

        random_mean = summary["future_needed_witnesses"]["same_count_random_mean"]
        self.assertEqual(2.0, random_mean["num_seeds"])
        self.assertAlmostEqual(0.5, random_mean["future_needed_retention_rate"])


    def test_reports_witness_selection_precision_and_same_budget_random_band(self) -> None:
        # Catches regression: the witness-level analysis must show
        # whether SafeForget keeps future-needed witnesses more selectively than a
        # same-budget random policy, independently of question-level Recall@5.
        module = load_runner_module()
        traces = []
        for question, gold in [("q1", ["w1"]), ("q2", ["w2"]), ("q3", [])]:
            for policy, selected in [
                ("all_certified_witnesses", ["w1", "w2", "w3", "w4"]),
                ("executable_safe_forget", ["w1", "w2"]),
                ("executable_fail_only", ["w3"]),
                ("same_count_random_seed1", ["w1", "w4"]),
                ("same_count_random_seed2", ["w3", "w4"]),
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
                    "active_witness_count": len(selected),
                })

        summary = module.analyze_budget_controls(traces, split="impacted_hard_update", n_resamples=20, random_draws=25)

        safe = summary["witness_selection"]["executable_safe_forget"]
        self.assertEqual(4.0, safe["candidate_witnesses"])
        self.assertEqual(2.0, safe["retained_candidate_witnesses"])
        self.assertEqual(2.0, safe["retained_future_needed_witnesses"])
        self.assertAlmostEqual(1.0, safe["future_needed_precision"])
        self.assertAlmostEqual(1.0, safe["future_needed_recall"])
        self.assertAlmostEqual(1.0, safe["jaccard_with_safe"])

        random_mean = summary["witness_selection"]["same_count_random_mean"]
        self.assertEqual(2.0, random_mean["num_seeds"])
        self.assertAlmostEqual(0.25, random_mean["future_needed_precision"])
        self.assertGreater(random_mean["jaccard_std_across_seeds"], 0.0)

        simulation = summary["witness_selection"]["safe_budget_random_simulation"]
        self.assertEqual(25.0, simulation["num_draws"])
        self.assertIn("future_needed_precision_p05", simulation)
        self.assertIn("jaccard_with_safe_p95", simulation)

    def test_includes_value_score_baseline_in_budget_and_selection_tables(self) -> None:
        module = load_runner_module()
        traces = []
        for question, gold in [("q1", ["w1"]), ("q2", ["w2"])]:
            for policy, selected, recall in [
                ("all_certified_witnesses", ["w1", "w2", "w3"], 1.0),
                ("executable_safe_forget", ["w1", "w2"], 1.0),
                ("value_score_budget_080", ["w2"], 0.5),
                ("same_count_value_score", ["w2", "w3"], 0.5),
                ("value_score_budget_120", ["w1", "w2", "w3"], 1.0),
            ]:
                traces.append({
                    "sample_id": "s1",
                    "checkpoint_id": f"c-{question}",
                    "question": question,
                    "policy": policy,
                    "splits": ["impacted_hard_update"],
                    "gold_memory_ids": gold,
                    "selected_witness_ids": selected,
                    "metrics": {"recall_at_k": recall},
                    "active_witness_count": len(selected),
                })

        summary = module.analyze_budget_controls(traces, split="impacted_hard_update", n_resamples=20)

        self.assertIn("value_score_budget_080", summary["budget_controls"])
        self.assertIn("same_count_value_score", summary["budget_controls"])
        self.assertIn("value_score_budget_120", summary["budget_controls"])
        self.assertIn("same_count_value_score", summary["future_needed_witnesses"])
        self.assertIn("same_count_value_score", summary["witness_selection"])
        self.assertIn("executable_safe_forget - value_score_budget_080", summary["comparisons"])
        self.assertIn("executable_safe_forget - same_count_value_score", summary["comparisons"])
        self.assertIn("executable_safe_forget - value_score_budget_120", summary["comparisons"])
        self.assertAlmostEqual(0.5, summary["comparisons"]["executable_safe_forget - same_count_value_score"]["question_bootstrap"]["delta"])

        diff = summary["selection_differences"]["executable_safe_forget vs same_count_value_score"]
        self.assertEqual(1.0, diff["first_only_witnesses"])
        self.assertEqual(1.0, diff["first_only_future_needed_precision"])
        self.assertEqual(1.0, diff["second_only_witnesses"])
        self.assertEqual(0.0, diff["second_only_future_needed_precision"])
        self.assertAlmostEqual(1.0 / 3.0, diff["jaccard"])

    def test_main_writes_metrics_and_report(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traces_path = root / "traces.jsonl"
            traces_path.write_text(
                "\n".join([
                    json.dumps({
                        "sample_id": "s1",
                        "checkpoint_id": "c1",
                        "question": "q1",
                        "policy": "executable_safe_forget",
                        "splits": ["impacted_hard_update"],
                        "metrics": {"recall_at_k": 1.0},
                        "active_witness_count": 1,
                    }),
                    json.dumps({
                        "sample_id": "s1",
                        "checkpoint_id": "c1",
                        "question": "q1",
                        "policy": "same_count_random_seed7",
                        "splits": ["impacted_hard_update"],
                        "metrics": {"recall_at_k": 0.0},
                        "active_witness_count": 1,
                    }),
                ])
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "out"

            rc = module.main(["--traces", str(traces_path), "--out-dir", str(out_dir), "--resamples", "20"])

            self.assertEqual(0, rc)
            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            report = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("same_count_random_mean", metrics["budget_controls"])
            self.assertIn("SafeForget Budget-Matched Controls", report)


if __name__ == "__main__":
    unittest.main()
