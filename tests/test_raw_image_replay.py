from __future__ import annotations

import importlib
import unittest


def load_runner_module():
    return importlib.import_module("safeforget.experiments.raw_image_replay")


class WorldMemRawImageDownstreamReplayTest(unittest.TestCase):
    def test_certificate_rows_from_raw_image_status_do_not_copy_witness_text(self) -> None:
        module = load_runner_module()
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "probe_id": "p1",
                "text_status": "PASS",
                "image_status": "FAIL",
                "witness_content": "retired secret answer",
                "query_time_key": "mug color before",
                "route_signature": {"entity_terms": ["mug"], "slot_terms": ["color"]},
                "probe_quality": {"is_valid": True},
                "no_leak_audit": {"is_safe": True},
            }
        ]

        converted = module.certificate_rows_from_raw_image_rows(rows, "image_status")

        self.assertEqual("FAIL", converted[0]["status"])
        self.assertEqual("p1:image_status", converted[0]["probe_id"])
        self.assertNotIn("witness_content", converted[0])
        self.assertNotIn("retired secret", str(converted[0]).lower())

    def test_image_status_replay_recovers_witness_deleted_by_text_pass(self) -> None:
        module = load_runner_module()
        from safeforget.worldmem import MemoryRecord, QuestionRecord, WorldMemSample

        sample = WorldMemSample(
            "s1",
            (
                MemoryRecord("w1", "The mug was red before the update.", False, timestamp="001"),
                MemoryRecord("u1", "The mug is blue after the update.", True, original_memories=("The mug was red before the update.",), timestamp="002"),
            ),
            (QuestionRecord("What color was the mug before the update?", "red", "VU", ("w1",), "s1", "c1"),),
            dataset="toy",
            family="toy/family",
        )
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "probe_id": "p1",
                "text_status": "PASS",
                "image_status": "FAIL",
            }
        ]

        payload = module.evaluate_raw_image_downstream_replay([sample], rows, random_seeds=(7,), resamples=30)

        text_recall = payload["text"]["split_metrics"]["executable_safe_forget"]["impacted_hard_update"]["recall_at_k"]
        image_recall = payload["image"]["split_metrics"]["executable_safe_forget"]["impacted_hard_update"]["recall_at_k"]
        self.assertEqual(0.0, text_recall)
        self.assertEqual(1.0, image_recall)
        self.assertEqual(1, payload["shared_split_counts"]["impacted_hard_update"] )
        self.assertEqual(1.0, payload["image_vs_text"]["executable_safe_forget"]["impacted_hard_update"]["delta"])


if __name__ == "__main__":
    unittest.main()
