from __future__ import annotations

import importlib
import unittest

from safeforget.worldmem import MemoryRecord, QuestionRecord, WorldMemSample


def load_runner_module():
    return importlib.import_module("safeforget.experiments.answer_accuracy")


class WorldMemAnswerE2ETest(unittest.TestCase):
    def sample(self) -> WorldMemSample:
        return WorldMemSample(
            sample_id="s1",
            memories=(
                MemoryRecord("m1", "The sink was closed.", False),
                MemoryRecord("m2", "The faucet was turned on.", True, original_memories=("The faucet was off.",)),
            ),
            questions=(
                QuestionRecord(
                    question="What was the sink status?",
                    answer="The sink was closed.",
                    question_type="FR",
                    evidence_memory_ids=("m1",),
                    sample_id="s1",
                    checkpoint_id="c1",
                ),
            ),
        )

    def test_retrieved_context_uses_predicted_order_and_memory_content(self) -> None:
        # Catches regression: answer prompts must use the retrieval trace, not gold evidence ids or arbitrary sample order.
        module = load_runner_module()
        trace = {"sample_id": "s1", "predicted_memory_ids": ["m2", "missing", "m1"]}

        context = module.retrieved_context(trace, {"s1": self.sample()})

        self.assertIn("[1] m2: The faucet was turned on.", context)
        self.assertIn("[2] m1: The sink was closed.", context)
        self.assertNotIn("missing", context)
        self.assertLess(context.index("m2"), context.index("m1"))

    def test_parse_judge_json_accepts_fenced_json_and_rejects_invalid(self) -> None:
        module = load_runner_module()

        self.assertEqual(module.parse_judge_json("```json\n{\"correct\": true, \"reason\": \"entailed\"}\n```"), {"correct": True, "reason": "entailed"})
        self.assertEqual(module.parse_judge_json("no json here"), {"correct": False, "reason": "parse_error"})

    def test_retrieval_answer_slices_separate_hit_and_miss(self) -> None:
        module = load_runner_module()
        rows = [
            {"sample_id": "s1", "checkpoint_id": "c1", "question": "q1", "policy": "executable_safe_forget", "is_correct": True, "retrieval_recall_at_k": 1.0},
            {"sample_id": "s1", "checkpoint_id": "c2", "question": "q2", "policy": "executable_safe_forget", "is_correct": False, "retrieval_recall_at_k": 0.0},
            {"sample_id": "s1", "checkpoint_id": "c3", "question": "q3", "policy": "state_table_no_test", "is_correct": False, "retrieval_recall_at_k": 0.0},
        ]

        slices = module.aggregate_retrieval_answer_slices(rows)

        self.assertEqual(slices["executable_safe_forget"]["evidence_hit"]["n"], 1.0)
        self.assertEqual(slices["executable_safe_forget"]["evidence_hit"]["accuracy"], 1.0)
        self.assertEqual(slices["executable_safe_forget"]["evidence_miss"]["accuracy"], 0.0)
        self.assertEqual(slices["state_table_no_test"]["evidence_miss"]["n"], 1.0)


    def test_question_record_lookup_falls_back_to_sample_and_question(self) -> None:
        # Catches regression: diagnostic policies such as keep-all can carry a
        # certificate checkpoint id that differs from the benchmark question
        # checkpoint, but the answer audit still needs the gold answer.
        module = load_runner_module()
        lookup = module._question_lookup([self.sample()])
        trace = {
            "sample_id": "s1",
            "checkpoint_id": "certificate-checkpoint",
            "question": "What was the sink status?",
        }

        record = module.question_record_for_gate_row(lookup, trace)

        self.assertIsNotNone(record)
        self.assertEqual(record.answer, "The sink was closed.")


    def test_policy_metrics_and_paired_delta_are_question_level(self) -> None:
        module = load_runner_module()
        rows = [
            {"sample_id": "s1", "checkpoint_id": "c1", "question": "q1", "policy": "state_table_no_test", "is_correct": False, "judge_parse_ok": True, "retrieval_recall_at_k": 0.0, "active_witness_count": 0},
            {"sample_id": "s1", "checkpoint_id": "c1", "question": "q1", "policy": "executable_safe_forget", "is_correct": True, "judge_parse_ok": True, "retrieval_recall_at_k": 1.0, "active_witness_count": 2},
            {"sample_id": "s1", "checkpoint_id": "c2", "question": "q2", "policy": "state_table_no_test", "is_correct": True, "judge_parse_ok": True, "retrieval_recall_at_k": 1.0, "active_witness_count": 0},
            {"sample_id": "s1", "checkpoint_id": "c2", "question": "q2", "policy": "executable_safe_forget", "is_correct": True, "judge_parse_ok": True, "retrieval_recall_at_k": 1.0, "active_witness_count": 1},
        ]

        metrics = module.aggregate_policy_rows(rows)
        delta = module.paired_accuracy_delta(rows, "executable_safe_forget", "state_table_no_test", n_resamples=50)

        self.assertEqual(metrics["executable_safe_forget"]["n"], 2.0)
        self.assertEqual(metrics["executable_safe_forget"]["accuracy"], 1.0)
        self.assertEqual(metrics["state_table_no_test"]["accuracy"], 0.5)
        self.assertEqual(delta["n"], 2.0)
        self.assertAlmostEqual(delta["delta"], 0.5)


if __name__ == "__main__":
    unittest.main()
