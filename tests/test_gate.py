from __future__ import annotations

import unittest

from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.policies import selected_witness_ids
from safeforget.worldmem import MemoryRecord, QuestionRecord, WorldMemSample


SAFE_PROBE_METADATA = {
    "probe_quality": {"is_valid": True, "invalid_reasons": []},
    "no_leak_audit": {"is_safe": True, "leaked_terms": []},
}


class GateTest(unittest.TestCase):
    def test_build_certificate_index_preserves_any_failed_or_uncertified_witness(self) -> None:
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "status": "PASS",
                "query_time_key": "visual_detail mug color",
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "status": "UNCERTIFIED",
                "query_time_key": "stale_trap mug earlier color",
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u2",
                "witness_memory_id": "w2",
                "status": "PASS",
                "query_time_key": "visual_detail poster",
                **SAFE_PROBE_METADATA,
            },
        ]

        index = build_certificate_index(rows)

        self.assertEqual({"w1", "w2"}, set(index["s1"]))
        self.assertTrue(index["s1"]["w1"]["preserve_fail_uncert"])
        self.assertFalse(index["s1"]["w2"]["preserve_fail_uncert"])
        self.assertEqual({"PASS": 1, "UNCERTIFIED": 1}, index["s1"]["w1"]["status_counts"])

    def test_probe_validation_failures_preserve_witness_but_drop_unsafe_trigger_keys(self) -> None:
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "status": "UNCERTIFIED",
                "failure_stage": "probe_validation",
                "query_time_key": "stale mug crimson retired answer",
                "probe_quality": {"is_valid": False, "invalid_reasons": ["query_time_key_leak"]},
                "no_leak_audit": {"is_safe": False, "leaked_terms": ["crimson"]},
            }
        ]
        cert_index = build_certificate_index(rows)
        memories = [
            MemoryRecord("w1", "The mug was crimson.", False, timestamp="001"),
            MemoryRecord("u1", "The mug is blue.", True, original_memories=("The mug was crimson.",), timestamp="002"),
        ]
        sample = WorldMemSample("s1", tuple(memories), ())
        question = QuestionRecord("What color was the mug before the update?", "crimson", "VU", ("w1",), "s1", "c1")

        self.assertTrue(cert_index["s1"]["w1"]["preserve_fail_uncert"])
        self.assertEqual([], cert_index["s1"]["w1"]["query_time_keys"])
        self.assertEqual(1, cert_index["s1"]["w1"]["unsafe_query_time_key_count"])
        self.assertEqual({"w1"}, selected_witness_ids("executable_safe_forget", sample, question, cert_index, 5, 0))
        self.assertEqual(set(), selected_witness_ids("exec_probe_key_trigger", sample, question, cert_index, 5, 0))
        self.assertEqual(set(), selected_witness_ids("probe_key_trigger", sample, question, cert_index, 5, 0))

    def test_selected_witness_ids_include_executable_and_matched_baselines(self) -> None:
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "status": "FAIL",
                "query_time_key": "visual_detail mug color",
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u2",
                "witness_memory_id": "w2",
                "status": "PASS",
                "query_time_key": "visual_detail poster",
                **SAFE_PROBE_METADATA,
            },
        ]
        cert_index = build_certificate_index(rows)
        memories = [
            MemoryRecord("w1", "The mug was red.", False, timestamp="001"),
            MemoryRecord("u1", "The mug is blue.", True, original_memories=("The mug was red.",), timestamp="002"),
            MemoryRecord("w2", "The poster had a triangle.", False, timestamp="003"),
            MemoryRecord("u2", "The poster has a square.", True, original_memories=("The poster had a triangle.",), timestamp="004"),
        ]
        sample = WorldMemSample("s1", tuple(memories), ())
        question = QuestionRecord("What color is the mug?", "red", "VU", ("w1",), "s1", "c1")

        self.assertEqual({"w1"}, selected_witness_ids("executable_safe_forget", sample, question, cert_index, 5, 0))
        self.assertEqual({"w1"}, selected_witness_ids("exec_probe_key_trigger", sample, question, cert_index, 5, 0))
        self.assertEqual({"w2"}, selected_witness_ids("same_count_recent", sample, question, cert_index, 5, 0))
        self.assertEqual({"w1"}, selected_witness_ids("same_count_transition_verifier", sample, question, cert_index, 5, 0))
        self.assertEqual({"w1"}, selected_witness_ids("probe_key_trigger", sample, question, cert_index, 5, 0))

        pass_only_question = QuestionRecord("What shape is on the poster?", "square", "VU", ("w2",), "s1", "c2")
        self.assertEqual(set(), selected_witness_ids("exec_probe_key_trigger", sample, pass_only_question, cert_index, 5, 0))
        self.assertEqual({"w2"}, selected_witness_ids("probe_key_trigger", sample, pass_only_question, cert_index, 5, 0))

    def test_typed_route_uses_signature_and_preserved_witnesses_only(self) -> None:
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "status": "FAIL",
                "query_time_key": "stale_trap mug color",
                "route_signature": {
                    "kind": "stale_trap",
                    "entity_terms": ["mug"],
                    "slot_terms": ["color"],
                    "temporal_terms": ["before"],
                    "key_terms": ["mug", "color", "before"],
                },
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u2",
                "witness_memory_id": "w2",
                "status": "PASS",
                "query_time_key": "stale_trap poster shape",
                "route_signature": {
                    "kind": "stale_trap",
                    "entity_terms": ["poster"],
                    "slot_terms": ["shape"],
                    "temporal_terms": ["before"],
                    "key_terms": ["poster", "shape", "before"],
                },
                **SAFE_PROBE_METADATA,
            },
        ]
        cert_index = build_certificate_index(rows)
        memories = [
            MemoryRecord("w1", "The mug was red.", False, timestamp="001"),
            MemoryRecord("u1", "The mug is blue.", True, original_memories=("The mug was red.",), timestamp="002"),
            MemoryRecord("w2", "The poster had a triangle.", False, timestamp="003"),
            MemoryRecord("u2", "The poster has a square.", True, original_memories=("The poster had a triangle.",), timestamp="004"),
        ]
        sample = WorldMemSample("s1", tuple(memories), ())
        question = QuestionRecord("What color was the mug before the update?", "red", "VU", ("w1",), "s1", "c1")

        self.assertEqual({"w1"}, selected_witness_ids("exec_typed_route_trigger", sample, question, cert_index, 5, 0))

    def test_transition_summary_uses_safe_keys_not_retired_witness_text(self) -> None:
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "status": "FAIL",
                "query_time_key": "stale_trap mug color before",
                "route_signature": {
                    "kind": "stale_trap",
                    "entity_terms": ["mug"],
                    "slot_terms": ["color"],
                    "temporal_terms": ["before"],
                    "key_terms": ["mug", "color", "before"],
                },
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u2",
                "witness_memory_id": "w2",
                "status": "FAIL",
                "query_time_key": "visual_detail poster shape",
                "route_signature": {
                    "kind": "visual_detail",
                    "entity_terms": ["poster"],
                    "slot_terms": ["shape"],
                    "temporal_terms": [],
                    "key_terms": ["poster", "shape"],
                },
                **SAFE_PROBE_METADATA,
            },
        ]
        cert_index = build_certificate_index(rows)
        memories = [
            MemoryRecord("w1", "The retired-only secret token zzzold appeared on the mug.", False, timestamp="001"),
            MemoryRecord("u1", "The mug is blue after replacement.", True, original_memories=("The retired-only secret token zzzold appeared on the mug.",), timestamp="002"),
            MemoryRecord("w2", "The poster had a triangle.", False, timestamp="003"),
            MemoryRecord("u2", "The poster has a square.", True, original_memories=("The poster had a triangle.",), timestamp="004"),
        ]
        sample = WorldMemSample("s1", tuple(memories), ())
        leak_question = QuestionRecord("Which memory has zzzold?", "zzzold", "VU", ("w1",), "s1", "c1")
        safe_question = QuestionRecord("What color was the mug before?", "red", "VU", ("w1",), "s1", "c2")

        self.assertEqual(set(), selected_witness_ids("same_count_transition_summary", sample, leak_question, cert_index, 5, 0))
        self.assertEqual({"w1"}, selected_witness_ids("same_count_transition_summary", sample, safe_question, cert_index, 5, 0))


    def test_fail_only_topup_controls_keep_failures_then_match_safe_budget(self) -> None:
        # Catches regression: budget controls must top up fail-only, not replace it.
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w_fail",
                "status": "FAIL",
                "query_time_key": "visual_detail mug color",
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u2",
                "witness_memory_id": "w_uncert_recent",
                "status": "UNCERTIFIED",
                "query_time_key": "visual_detail poster shape",
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u3",
                "witness_memory_id": "w_pass_recent",
                "status": "PASS",
                "query_time_key": "visual_detail plant pot",
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u4",
                "witness_memory_id": "w_pass_old",
                "status": "PASS",
                "query_time_key": "visual_detail lamp shade",
                **SAFE_PROBE_METADATA,
            },
        ]
        cert_index = build_certificate_index(rows)
        memories = [
            MemoryRecord("w_fail", "The mug was red.", False, timestamp="001"),
            MemoryRecord("u1", "The mug is blue.", True, original_memories=("The mug was red.",), timestamp="002"),
            MemoryRecord("w_uncert_recent", "The poster had a triangle.", False, timestamp="003"),
            MemoryRecord("u2", "The poster has a square.", True, original_memories=("The poster had a triangle.",), timestamp="004"),
            MemoryRecord("w_pass_old", "The lamp shade was linen.", False, timestamp="005"),
            MemoryRecord("u4", "The lamp shade is metal.", True, original_memories=("The lamp shade was linen.",), timestamp="006"),
            MemoryRecord("w_pass_recent", "The plant pot was clay.", False, timestamp="007"),
            MemoryRecord("u3", "The plant pot is glass.", True, original_memories=("The plant pot was clay.",), timestamp="008"),
        ]
        sample = WorldMemSample("s1", tuple(memories), ())
        question = QuestionRecord("What color was the mug before?", "red", "VU", ("w_fail",), "s1", "c1")

        self.assertEqual({"w_fail", "w_uncert_recent"}, selected_witness_ids("executable_safe_forget", sample, question, cert_index, 5, 0))
        self.assertEqual({"w_fail", "w_pass_recent"}, selected_witness_ids("fail_only_topup_recent", sample, question, cert_index, 5, 0))
        self.assertEqual({"w_fail", "w_uncert_recent"}, selected_witness_ids("fail_only_topup_static_loss", sample, question, cert_index, 5, 0))
        self.assertIn("w_fail", selected_witness_ids("fail_only_topup_random_seed11", sample, question, cert_index, 5, 0))
        self.assertEqual(2, len(selected_witness_ids("fail_only_topup_random_seed11", sample, question, cert_index, 5, 0)))

    def test_same_count_value_score_uses_write_time_scores(self) -> None:
        # Catches regression: value-score baseline must spend the same per-sample budget without seeing future questions.
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w_low",
                "status": "FAIL",
                "query_time_key": "visual_detail mug color",
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u2",
                "witness_memory_id": "w_high",
                "status": "PASS",
                "query_time_key": "visual_detail poster shape",
                **SAFE_PROBE_METADATA,
            },
            {
                "sample_id": "s1",
                "update_memory_id": "u3",
                "witness_memory_id": "w_mid",
                "status": "PASS",
                "query_time_key": "visual_detail plant pot",
                **SAFE_PROBE_METADATA,
            },
        ]
        cert_index = build_certificate_index(rows)
        memories = [
            MemoryRecord("w_low", "The mug was red.", False, timestamp="001"),
            MemoryRecord("u1", "The mug is blue.", True, original_memories=("The mug was red.",), timestamp="002"),
            MemoryRecord("w_high", "The poster had a triangle.", False, timestamp="003"),
            MemoryRecord("u2", "The poster has a square.", True, original_memories=("The poster had a triangle.",), timestamp="004"),
            MemoryRecord("w_mid", "The plant pot was clay.", False, timestamp="005"),
            MemoryRecord("u3", "The plant pot is glass.", True, original_memories=("The plant pot was clay.",), timestamp="006"),
        ]
        questions = [QuestionRecord("What color was the mug before?", "red", "VU", ("w_low",), "s1", "c1")]
        sample = WorldMemSample("s1", tuple(memories), tuple(questions))
        scores = {("s1", "w_low"): 0.1, ("s1", "w_high"): 0.9, ("s1", "w_mid"): 0.4}

        self.assertEqual({"w_high"}, selected_witness_ids("value_score_budget_080", sample, questions[0], cert_index, value_scores=scores))
        self.assertEqual({"w_high"}, selected_witness_ids("same_count_value_score", sample, questions[0], cert_index, value_scores=scores))
        self.assertEqual({"w_high", "w_mid"}, selected_witness_ids("value_score_budget_120", sample, questions[0], cert_index, value_scores=scores))
        result = evaluate_worldmem_executable_gate([sample], cert_index, k=5, value_scores=scores)

        self.assertIn("value_score_budget_080", result["policies"])
        self.assertIn("same_count_value_score", result["policies"])
        self.assertIn("value_score_budget_120", result["policies"])
        trace = next(row for row in result["traces"] if row["policy"] == "same_count_value_score")
        self.assertEqual(["w_high"], trace["selected_witness_ids"])
        expanded = next(row for row in result["traces"] if row["policy"] == "value_score_budget_120")
        self.assertEqual(["w_high", "w_mid"], expanded["selected_witness_ids"])


    def test_evaluate_gate_reports_impacted_split_gain(self) -> None:
        memories = [
            MemoryRecord("w1", "The mug was red.", False, timestamp="001"),
            MemoryRecord("u1", "The mug is blue.", True, original_memories=("The mug was red.",), timestamp="002"),
            MemoryRecord("m2", "The shelf is wooden.", False, timestamp="003"),
        ]
        questions = [
            QuestionRecord("What color was the mug before the update?", "red", "VU", ("w1",), "s1", "c1"),
        ]
        sample = WorldMemSample("s1", tuple(memories), tuple(questions))
        cert_index = build_certificate_index(
            [
                {
                    "sample_id": "s1",
                    "update_memory_id": "u1",
                    "witness_memory_id": "w1",
                    "status": "FAIL",
                    "query_time_key": "visual_detail mug color",
                    **SAFE_PROBE_METADATA,
                }
            ]
        )

        result = evaluate_worldmem_executable_gate([sample], cert_index, k=5)

        state_recall = result["split_metrics"]["state_table_no_test"]["impacted_hard_update"]["recall_at_k"]
        exec_recall = result["split_metrics"]["executable_safe_forget"]["impacted_hard_update"]["recall_at_k"]
        self.assertEqual(0.0, state_recall)
        self.assertEqual(1.0, exec_recall)


if __name__ == "__main__":
    unittest.main()
