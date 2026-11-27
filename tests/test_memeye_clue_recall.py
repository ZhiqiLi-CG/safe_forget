from __future__ import annotations

import importlib
import unittest


def load_runner_module():
    return importlib.import_module("safeforget.experiments.memeye_clue_recall")


class MemEyeClueRecallReportTest(unittest.TestCase):
    def test_render_report_includes_channel_rrf_policy_and_tag_slice(self) -> None:
        module = load_runner_module()
        row = {"n": 1.0, "hit_at_k": 1.0, "recall_at_k": 0.5, "precision_at_k": 0.2, "mrr": 1.0, "avg_candidates": 2.0}
        metrics = {
            "scene_stats": {"num_scenes": 1, "num_rounds": 2, "num_questions": 1},
            "policy_metrics": {
                "text_only": row,
                "caption_only": row,
                "caption_augmented": row,
                "channel_rrf": row,
            },
            "tag_metrics": {
                "text_only": {"X4": row},
                "caption_only": {"X4": row},
                "caption_augmented": {"X4": row},
                "channel_rrf": {"X4": row},
            },
            "paired_deltas": {
                "channel_rrf - caption_only recall@k": {"delta": 0.03, "ci_low": 0.01, "ci_high": 0.05}
            },
        }

        rendered = module._render_report(metrics)

        self.assertIn("channel_rrf", rendered)
        self.assertIn("channel_rrf - caption_only recall@k", rendered)
        self.assertIn("| channel_rrf | X4 |", rendered)


if __name__ == "__main__":
    unittest.main()
