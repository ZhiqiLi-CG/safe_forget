from __future__ import annotations

import importlib
import unittest


def load_runner_module():
    return importlib.import_module("safeforget.experiments.uncertified_audit_committee")


class WorldMemUncertifiedCommitteeTest(unittest.TestCase):
    def test_committee_majority_uses_one_vote_per_model(self) -> None:
        # Catches regression: cross-family audit must not count multiple prompt variants from one model as independent models.
        module = load_runner_module()
        decisions = [
            {"row_id": "r1", "model": "qwen", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r1", "model": "qwen", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r1", "model": "gemma", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r1", "model": "deepseek", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r2", "model": "qwen", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r2", "model": "gemma", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r2", "model": "deepseek", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r3", "model": "qwen", "retention_label": "PROTOCOL_BOUNDARY", "model_called": False},
            {"row_id": "r3", "model": "gemma", "retention_label": "PROTOCOL_BOUNDARY", "model_called": False},
        ]

        summary = module.summarize_committee(decisions)

        self.assertEqual(summary["num_model_judged_rows"], 2)
        self.assertEqual(summary["semantic_risk_rows"], 1)
        self.assertEqual(summary["probe_or_context_bad_rows"], 1)
        self.assertAlmostEqual(summary["semantic_risk_rate"], 0.5)
        self.assertEqual(summary["num_protocol_boundary_rows"], 1)
        self.assertTrue({"qwen", "gemma"} <= set("__".join(summary["pairwise_cohen_kappa"].keys()).split("__")))

    def test_policy_rewrite_keeps_failures_and_committee_semantic_uncertified_only(self) -> None:
        # Catches regression: committee-confirmed policy must demote unsupported UNCERTIFIED rows while preserving FAIL rows.
        module = load_runner_module()
        rows = [
            {"status": "FAIL", "sample_id": "s", "witness_memory_id": "w_fail"},
            {"status": "UNCERTIFIED", "sample_id": "s", "witness_memory_id": "w_sem", "sanitized_question": "Where was the cup?"},
            {"status": "UNCERTIFIED", "sample_id": "s", "witness_memory_id": "w_bad", "sanitized_question": "Where was the plate?"},
        ]
        labels = {
            module.row_id(rows[1]): "SEMANTIC_RISK",
            module.row_id(rows[2]): "PROBE_OR_CONTEXT_BAD",
        }

        rewritten = module.rewrite_uncertified_rows_by_committee(rows, labels)

        self.assertEqual([row["status"] for row in rewritten], ["FAIL", "UNCERTIFIED", "PASS"])
        self.assertEqual(rewritten[2]["committee_removed_label"], "PROBE_OR_CONTEXT_BAD")


if __name__ == "__main__":
    unittest.main()
