from __future__ import annotations

import unittest

from safeforget.experiments import value_score as module
from safeforget.worldmem import MemoryRecord, WorldMemSample


class WorldMemValueScoreTest(unittest.TestCase):
    def test_parse_score_response_uses_last_json_after_reasoning(self) -> None:
        text = 'Reasoning...\n{"score": 3, "rationale": "draft"}\nFinal: {"score": 8.5, "rationale": "missing OCR"}'
        parsed = module.parse_score_response(text)
        self.assertEqual(parsed["score"], 8.5)
        self.assertEqual(parsed["rationale"], "missing OCR")

    def test_parse_score_response_clamps_score(self) -> None:
        parsed = module.parse_score_response('{"score": 17, "rationale": "too high"}')
        self.assertEqual(parsed["score"], 10.0)

    def test_parse_score_response_accepts_score_line_fallback(self) -> None:
        parsed = module.parse_score_response("Score: 7\nRationale: contains missing color and OCR details")
        self.assertEqual(parsed["score"], 7.0)
        self.assertIn("Rationale", parsed["rationale"])

    def test_build_scoring_rows_deduplicates_trace_rows_and_attaches_memory_text(self) -> None:
        samples = [
            WorldMemSample(
                sample_id="s1",
                memories=(
                    MemoryRecord("w1", "The retired panel had serial 847.", False, timestamp="001"),
                    MemoryRecord("u1", "The panel was replaced.", True, original_memories=("The retired panel had serial 847.",), timestamp="002"),
                ),
                questions=(),
            )
        ]
        traces = [
            {"sample_id": "s1", "update_memory_id": "u1", "witness_memory_id": "w1", "probe_id": "p0"},
            {"sample_id": "s1", "update_memory_id": "u1", "witness_memory_id": "w1", "probe_id": "p1"},
        ]
        rows = module.build_scoring_rows(traces, samples)
        self.assertEqual(1, len(rows))
        self.assertEqual("The panel was replaced.", rows[0]["update_content"])
        self.assertEqual("The retired panel had serial 847.", rows[0]["witness_content"])


if __name__ == "__main__":
    unittest.main()
