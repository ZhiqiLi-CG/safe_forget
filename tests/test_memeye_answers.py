from __future__ import annotations

import importlib
import unittest
from types import SimpleNamespace


from safeforget.memeye import MemEyeOptionSet, MemEyeQuestion, MemEyeRound, memeye_retrieval_context


def load_runner_module():
    return importlib.import_module("safeforget.experiments.memeye_answers")


class MemEyeMcqTest(unittest.TestCase):
    def test_parse_answer_letter_accepts_short_and_sentence_outputs(self) -> None:
        module = load_runner_module()
        self.assertEqual(module._parse_answer_letter("B"), "B")
        self.assertEqual(module._parse_answer_letter("The answer is (C)."), "C")
        self.assertEqual(module._parse_answer_letter("unknown"), "")

    def test_parse_answer_letter_prefers_explicit_final_answer(self) -> None:
        module = load_runner_module()
        text = "I considered option A and option B first. Final answer: D"
        self.assertEqual(module._parse_answer_letter(text), "D")

    def test_arg_parser_exposes_max_tokens_for_reasoning_models(self) -> None:
        module = load_runner_module()
        args = module._build_arg_parser().parse_args([
            "--data-root", "/tmp/memeye",
            "--out-dir", "/tmp/out",
            "--max-tokens", "128",
        ])
        self.assertEqual(args.max_tokens, 128)

    def test_arg_parser_exposes_disable_thinking_for_qwen_chat_templates(self) -> None:
        module = load_runner_module()
        args = module._build_arg_parser().parse_args([
            "--data-root", "/tmp/memeye",
            "--out-dir", "/tmp/out",
            "--disable-thinking",
        ])
        self.assertTrue(args.disable_thinking)


    def test_filter_question_rows_selects_requested_scene_and_question_ids(self) -> None:
        module = load_runner_module()
        rows = [
            (SimpleNamespace(scene_id="scene_a"), SimpleNamespace(question_id="Q1")),
            (SimpleNamespace(scene_id="scene_b"), SimpleNamespace(question_id="Q1")),
            (SimpleNamespace(scene_id="scene_b"), SimpleNamespace(question_id="Q2")),
        ]

        filtered = module._filter_question_rows(rows, scene_ids=["scene_b"], question_ids=["Q2"])

        self.assertEqual([(scene.scene_id, question.question_id) for scene, question in filtered], [("scene_b", "Q2")])

    def test_chat_messages_force_single_letter_when_context_is_incomplete(self) -> None:
        module = load_runner_module()
        option_set = MemEyeOptionSet({"A": "red", "B": "blue", "C": "green", "D": "yellow"}, "B")

        messages = module._build_messages("What color was the sign?", option_set, "unrelated context")

        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("exactly one character", messages[0]["content"])
        self.assertIn("If the context is incomplete", messages[1]["content"])
        self.assertIn("Answer letter:", messages[1]["content"])

    def test_memeye_retrieval_context_lists_ranked_round_content(self) -> None:
        rounds = (
            MemEyeRound("scene", "R1", "S1", "2024-01-01", 1, "user", "assistant", ("white background ad",)),
        )
        question = MemEyeQuestion(
            "scene",
            "Q1",
            "Which background ad?",
            "A",
            ("X4",),
            ("S1",),
            ("R1",),
            (MemEyeOptionSet({"A": "White", "B": "Black", "C": "Red", "D": "None"}, "A"),),
        )

        predicted, context = memeye_retrieval_context(rounds, question, "caption_augmented", k=1)

        self.assertEqual(predicted, ["R1"])
        self.assertIn("white background ad", context)

    def test_chat_payload_uses_requested_completion_budget(self) -> None:
        module = load_runner_module()
        payload = module._chat_payload(
            "local-model",
            [{"role": "user", "content": "Choose A, B, C, or D."}],
            max_tokens=64,
        )

        self.assertEqual(payload["max_tokens"], 64)
        self.assertEqual(payload["temperature"], 0.0)

    def test_chat_payload_can_disable_thinking_via_chat_template(self) -> None:
        module = load_runner_module()
        payload = module._chat_payload(
            "qwen36-27b",
            [{"role": "user", "content": "Choose A, B, C, or D."}],
            max_tokens=16,
            disable_thinking=True,
        )

        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
