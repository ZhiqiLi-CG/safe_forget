from __future__ import annotations

import unittest

from safeforget.worldmem import build_state_index_from_records


class WorldMemStateTest(unittest.TestCase):
    def test_state_index_links_update_to_prior_memory(self) -> None:
        records = [
            {
                "memory_id": "m1",
                "memory_content": "The blue mug is on the desk beside the laptop.",
                "is_update": "False",
                "original_memories": [],
                "timestamp": "2026-01-01 10:00:00",
            },
            {
                "memory_id": "m2",
                "memory_content": "The blue mug is now on the kitchen shelf.",
                "is_update": "True",
                "original_memories": ["The blue mug is on the desk beside the laptop."],
                "timestamp": "2026-01-01 11:00:00",
            },
        ]

        index = build_state_index_from_records(records)

        self.assertEqual(index.retired_by["m1"], "m2")
        self.assertEqual(index.witness_by_update["m2"], ["m1"])

    def test_compressed_state_excludes_superseded_witness(self) -> None:
        records = [
            {
                "memory_id": "old",
                "memory_content": "The poster originally had a red border.",
                "is_update": "False",
                "original_memories": [],
                "timestamp": "2026-01-01 10:00:00",
            },
            {
                "memory_id": "new",
                "memory_content": "The poster now has a blue border after redesign.",
                "is_update": "True",
                "original_memories": ["The poster originally had a red border."],
                "timestamp": "2026-01-01 11:00:00",
            },
        ]
        index = build_state_index_from_records(records)

        state_only = [m.memory_id for m in index.candidates("VU", "state_table_no_test")]

        self.assertNotIn("old", state_only)
        self.assertIn("new", state_only)


if __name__ == "__main__":
    unittest.main()
