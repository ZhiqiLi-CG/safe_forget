from __future__ import annotations

import unittest

from safeforget.retrieval import evidence_metrics, rank_memories
from safeforget.worldmem import MemoryRecord


class RetrievalMetricsTest(unittest.TestCase):
    def test_recall_at_k_counts_gold_ids_in_ranked_prefix(self) -> None:
        metrics = evidence_metrics(["m2", "m1", "m3"], ["m1", "m4"], k=2)

        self.assertEqual(metrics["recall_at_k"], 0.5)
        self.assertEqual(metrics["precision_at_k"], 0.5)
        self.assertEqual(metrics["hit_at_k"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)

    def test_ndcg_at_k_rewards_ranking_gold_evidence_early(self) -> None:
        metrics = evidence_metrics(["miss", "gold_b", "gold_a"], ["gold_a", "gold_b"], k=3)

        self.assertAlmostEqual(metrics["ndcg_at_k"], 0.693426, places=6)

    def test_rank_memories_prefers_question_overlap_then_recent_records(self) -> None:
        memories = [
            MemoryRecord("old", "The red mug was on the desk.", False, timestamp="2026-01-01 09:00:00"),
            MemoryRecord("new", "The blue mug is now on the shelf.", True, timestamp="2026-01-01 10:00:00"),
            MemoryRecord("other", "The calendar is on the shelf.", False, timestamp="2026-01-01 11:00:00"),
        ]

        ranked = rank_memories("Where is the blue mug now?", memories, k=2)

        self.assertEqual(ranked, ["new", "old"])


if __name__ == "__main__":
    unittest.main()
