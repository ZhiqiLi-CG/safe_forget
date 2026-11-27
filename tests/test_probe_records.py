from __future__ import annotations

import json
import unittest

from safeforget.certificate import execute_probe_record
from safeforget.probes import prepare_probe_records
from safeforget.selection import dedupe_update_witness_pairs, select_evenly_spaced, select_grouped_by_sample
from safeforget.worldmem import MemoryRecord


class ProbeRecordTest(unittest.TestCase):
    def test_prepare_probe_records_removes_old_answer_values_from_query_key(self) -> None:
        # Catches regression: generated probes containing old values must not enter query-time keys.
        witness = MemoryRecord("old", "The panel had serial 987 with a crimson left-side stripe.", False)
        update = MemoryRecord("new", "The panel is now approved after replacement.", True)
        raw_generation = """[
          {"kind": "visual_detail", "question": "What serial 987 and crimson left stripe did the panel show before replacement?", "key_terms": ["panel", "987", "crimson", "left", "stripe"]}
        ]"""

        records = prepare_probe_records(
            sample_id="sample",
            checkpoint_id="write_s01",
            update=update,
            witness=witness,
            raw_generation=raw_generation,
        )

        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertNotIn("raw_question", record)
        self.assertNotIn("987", record["query_time_key"])
        self.assertNotIn("crimson", record["query_time_key"].lower())
        self.assertNotIn("left", record["query_time_key"].lower())
        self.assertEqual(record["forbidden_terms_removed"], ["987", "crimson", "left"])
        self.assertEqual(record["key_terms"], ["panel", "stripe"])

    def test_prepare_probe_records_emits_typed_route_signature_without_old_values(self) -> None:
        witness = MemoryRecord("old", "The kitchen mug was crimson and serial 987 before replacement.", False)
        update = MemoryRecord("new", "The kitchen mug is now blue after replacement.", True)
        raw_generation = """[
          {"kind": "stale_trap", "question": "What color was the kitchen mug before replacement?", "key_terms": ["kitchen", "mug", "color", "crimson", "987", "before"]}
        ]"""

        record = prepare_probe_records("sample", "write:new", update, witness, raw_generation)[0]

        signature = record["route_signature"]
        self.assertEqual(signature["kind"], "stale_trap")
        self.assertIn("mug", signature["entity_terms"])
        self.assertIn("color", signature["slot_terms"])
        self.assertIn("before", signature["temporal_terms"])
        self.assertNotIn("crimson", json.dumps(signature).lower())
        self.assertNotIn("987", json.dumps(signature))

    def test_select_evenly_spaced_avoids_head_only_slice(self) -> None:
        # Catches regression: calibration runs must cover the dataset instead of only early files.
        selected = select_evenly_spaced(list(range(10)), limit=4)

        self.assertEqual(selected, [0, 3, 6, 9])

    def test_select_grouped_by_sample_keeps_multiple_pairs_per_selected_sample(self) -> None:
        # Catches regression: downstream matched baselines need more than one candidate witness per sample.
        items = [(sample, pair) for sample in ("s1", "s2", "s3") for pair in range(5)]

        selected = select_grouped_by_sample(items, sample_limit=2, pairs_per_sample=3)

        self.assertEqual(selected, [("s1", 0), ("s1", 2), ("s1", 4), ("s3", 0), ("s3", 2), ("s3", 4)])

    def test_dedupe_update_witness_pairs_removes_duplicate_sample_update_witness_keys(self) -> None:
        # Catches regression: selected calibration counts must match unique executable certificate targets.
        update = MemoryRecord("u1", "updated", True)
        witness = MemoryRecord("w1", "old", False)
        other_witness = MemoryRecord("w2", "older", False)
        items = [("s1", "write:u1", update, witness), ("s1", "write:u1", update, witness), ("s1", "write:u1", update, other_witness)]

        deduped = dedupe_update_witness_pairs(items)

        self.assertEqual(deduped, [items[0], items[2]])

    def test_execute_probe_record_marks_fail_and_keeps_query_key_sanitized(self) -> None:
        # Catches regression: execution status must not rewrite the sanitized query-time key with raw answers.
        record = {
            "query_time_key": "visual_detail panel [REDACTED] stripe",
            "sanitized_question": "What visual identifier did the panel show?",
        }

        executed = execute_probe_record(
            record,
            compressed_answer="The compressed state does not contain enough information.",
            witness_answer="The visual identifier was serial 987.",
        )

        self.assertEqual(executed["status"], "FAIL")
        self.assertEqual(executed["query_time_key"], "visual_detail panel [REDACTED] stripe")
        self.assertEqual(executed["compressed_answer"], "The compressed state does not contain enough information.")
        self.assertEqual(executed["witness_answer"], "The visual identifier was serial 987.")


if __name__ == "__main__":
    unittest.main()
