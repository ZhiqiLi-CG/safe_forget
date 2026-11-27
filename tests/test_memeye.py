from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from safeforget.memeye import (
    MemEyeQuestion,
    MemEyeRound,
    MemEyeScene,
    evaluate_memeye_scenes,
    evaluate_memeye_clue_retrieval,
    _reciprocal_rank_fusion,
    load_memeye_scenes,
)


class MemEyeAdapterTest(unittest.TestCase):
    def test_load_memeye_scenes_reads_rounds_questions_and_tags(self) -> None:
        scene_obj = {
            "multi_session_dialogues": [
                {
                    "session_id": "BRAND_S7",
                    "date": "2024-02-01",
                    "dialogues": [
                        {
                            "round": "BRAND_S7:R1",
                            "user": "How should I file this ad?",
                            "assistant": "Treat it as a water campaign reference.",
                            "input_image": ["Brand/Ethos.png"],
                            "image_id": ["IMG_001"],
                            "image_caption": ["Ethos Water ad with a heart-shaped pour on a white background."],
                        }
                    ],
                }
            ],
            "human-annotated QAs": [
                {
                    "question_id": "Q1",
                    "point": [["X4"], ["Y1"]],
                    "question": "Which background matches the Ethos Water heart-shaped pour ad?",
                    "answer": "A",
                    "session_id": ["BRAND_S7"],
                    "clue": ["BRAND_S7:R1"],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Brand_Memory_Test.json"
            path.write_text(json.dumps(scene_obj), encoding="utf-8")

            scenes = load_memeye_scenes(Path(tmp))

        self.assertEqual(len(scenes), 1)
        self.assertEqual(scenes[0].scene_id, "Brand_Memory_Test")
        self.assertEqual(scenes[0].rounds[0].round_id, "BRAND_S7:R1")
        self.assertEqual(scenes[0].questions[0].tags, ("X4", "Y1"))
        self.assertEqual(scenes[0].questions[0].clue_round_ids, ("BRAND_S7:R1",))

    def test_load_memeye_scenes_preserves_mcq_option_sets(self) -> None:
        scene_obj = {
            "multi_session_dialogues": [],
            "human-annotated QAs": [
                {
                    "question_id": "Q1",
                    "point": [["X4"]],
                    "question": "Which background?",
                    "options": [{"A": "White", "B": "Black", "C": "Red", "D": "None", "answer": "A"}],
                    "answer": "A",
                    "session_id": ["S1"],
                    "clue": ["S1:R1"],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Brand_Memory_Test.json"
            path.write_text(json.dumps(scene_obj), encoding="utf-8")
            scenes = load_memeye_scenes(Path(tmp))

        self.assertEqual(scenes[0].questions[0].option_sets[0].options["A"], "White")
        self.assertEqual(scenes[0].questions[0].option_sets[0].answer, "A")

    def test_caption_augmented_policy_recovers_visual_clue_missed_by_text_only(self) -> None:
        rounds = (
            MemEyeRound(
                scene_id="brand",
                round_id="BRAND_S7:R1",
                session_id="BRAND_S7",
                date="2024-02-01",
                order=1,
                user="How should I file this ad?",
                assistant="Treat it as a water campaign reference.",
                image_captions=("Ethos Water ad with a heart-shaped pour on a white background.",),
            ),
            MemEyeRound(
                scene_id="brand",
                round_id="BRAND_S8:R1",
                session_id="BRAND_S8",
                date="2024-02-02",
                order=2,
                user="This black background ad is for a soda launch.",
                assistant="Put it with dark launch references.",
                image_captions=(),
            ),
        )
        questions = (
            MemEyeQuestion(
                scene_id="brand",
                question_id="Q1",
                question="Which background matches the Ethos Water heart-shaped pour ad?",
                answer="A",
                tags=("X4", "Y1"),
                session_ids=("BRAND_S7",),
                clue_round_ids=("BRAND_S7:R1",),
            ),
        )

        result = evaluate_memeye_clue_retrieval(rounds, questions, k=1)

        self.assertEqual(result.policy_metrics["caption_augmented"]["recall_at_k"], 1.0)
        self.assertEqual(result.policy_metrics["text_only"]["recall_at_k"], 0.0)
        self.assertIn("X4", result.tag_metrics["caption_augmented"])
        self.assertIn("channel_rrf", result.policy_metrics)

    def test_evaluate_memeye_scenes_keeps_candidates_scene_local(self) -> None:
        scenes = [
            MemEyeScene(
                scene_id="scene_a",
                rounds=(
                    MemEyeRound("scene_a", "A:R1", "A", "2024-01-01", 1, "alpha clue", "noted"),
                ),
                questions=(
                    MemEyeQuestion("scene_a", "Q1", "alpha clue?", "A", ("X1",), ("A",), ("A:R1",)),
                ),
            ),
            MemEyeScene(
                scene_id="scene_b",
                rounds=(
                    MemEyeRound("scene_b", "B:R1", "B", "2024-01-01", 1, "alpha distractor", "noted"),
                ),
                questions=(),
            ),
        ]

        result = evaluate_memeye_scenes(scenes, k=1)

        self.assertEqual(result.policy_metrics["text_only"]["avg_candidates"], 1.0)
        self.assertEqual(result.policy_metrics["text_only"]["recall_at_k"], 1.0)

    def test_channel_rrf_combines_text_caption_and_augmented_rankings(self) -> None:
        rounds = (
            MemEyeRound(
                scene_id="brand",
                round_id="R1",
                session_id="S1",
                date="2024-01-01",
                order=1,
                user="ethos archive note",
                assistant="heart pour reference",
                image_captions=("white background water ad",),
            ),
            MemEyeRound(
                scene_id="brand",
                round_id="R2",
                session_id="S1",
                date="2024-01-02",
                order=2,
                user="ethos heart pour",
                assistant="unrelated brand note",
                image_captions=("black soda poster",),
            ),
        )
        questions = (
            MemEyeQuestion(
                scene_id="brand",
                question_id="Q1",
                question="ethos heart pour white background",
                answer="A",
                tags=("X4",),
                session_ids=("S1",),
                clue_round_ids=("R1",),
            ),
        )

        result = evaluate_memeye_clue_retrieval(rounds, questions, k=1)

        self.assertEqual(result.policy_metrics["channel_rrf"]["recall_at_k"], 1.0)

    def test_channel_rrf_ignores_items_beyond_channel_activation_depth(self) -> None:
        fused = _reciprocal_rank_fusion(
            [
                ["gold", "a", "b", "c", "d", "tail"],
                ["x", "y", "z", "u", "v", "tail"],
                ["m", "n", "o", "p", "q", "tail"],
            ],
            [2.0, 1.0, 1.0],
            k=5,
        )

        self.assertIn("gold", fused)
        self.assertNotIn("tail", fused)


if __name__ == "__main__":
    unittest.main()
