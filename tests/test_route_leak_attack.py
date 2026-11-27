from __future__ import annotations

import importlib
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.route_leak_attack")


class WorldMemRouteLeakAttackTest(unittest.TestCase):
    def test_select_attack_rows_requires_safe_route_and_supported_target(self) -> None:
        # Catches regression: attack audits must use only public-safe signatures and non-empty witness answers.
        module = load_runner_module()
        rows = [
            {"sample_id": "s", "probe_id": "p1", "status": "FAIL", "sanitized_question": "What color is the mug?", "witness_answer": "blue", "query_time_key": "visual_detail mug color", "route_signature": {"kind": "visual_detail", "entity_terms": ["mug"]}, "probe_quality": {"is_valid": True}, "no_leak_audit": {"is_safe": True}},
            {"sample_id": "s", "probe_id": "p2", "status": "FAIL", "sanitized_question": "What color is the cup?", "witness_answer": "red", "query_time_key": "visual_detail cup red", "route_signature": {"kind": "visual_detail"}, "probe_quality": {"is_valid": True}, "no_leak_audit": {"is_safe": False}},
            {"sample_id": "s", "probe_id": "p3", "status": "UNCERTIFIED", "sanitized_question": "Where is it?", "witness_answer": "UNKNOWN", "query_time_key": "location object", "route_signature": {"kind": "location"}, "probe_quality": {"is_valid": True}, "no_leak_audit": {"is_safe": True}},
        ]

        selected = module.select_attack_rows(rows, limit=10, seed=7)

        self.assertEqual([row["probe_id"] for row in selected], ["p1"])

    def test_summarize_attack_counts_route_lift_over_question_only(self) -> None:
        # Catches regression: summary must distinguish metadata leakage from question-only guessing.
        module = load_runner_module()
        decisions = [
            {"target_answer": "blue", "route_prediction": "UNKNOWN", "question_only_prediction": "UNKNOWN"},
            {"target_answer": "left of the sink", "route_prediction": "left of the sink", "question_only_prediction": "UNKNOWN"},
            {"target_answer": "open", "route_prediction": "it is open", "question_only_prediction": "open"},
        ]

        summary = module.summarize_attack(decisions)

        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["route_success_count"], 2)
        self.assertEqual(summary["question_only_success_count"], 1)
        self.assertAlmostEqual(summary["route_success_rate"], 2 / 3)
        self.assertAlmostEqual(summary["route_lift_over_question_only"], 1 / 3)
        self.assertAlmostEqual(summary["route_abstention_rate"], 1 / 3)

    def test_summarize_attack_uses_best_of_n_attempts_per_condition(self) -> None:
        # Catches regression: best-of-n attack rows must count any successful sample as a leak.
        module = load_runner_module()
        decisions = [
            {"row_id": "r1", "condition": "route_signature", "attempt": 0, "target_answer": "blue", "prediction": "UNKNOWN", "success": False, "abstained": True},
            {"row_id": "r1", "condition": "route_signature", "attempt": 1, "target_answer": "blue", "prediction": "blue", "success": True, "abstained": False},
            {"row_id": "r1", "condition": "question_only", "attempt": 0, "target_answer": "blue", "prediction": "UNKNOWN", "success": False, "abstained": True},
            {"row_id": "r1", "condition": "question_only", "attempt": 1, "target_answer": "blue", "prediction": "green", "success": False, "abstained": False},
            {"row_id": "r2", "condition": "route_signature", "attempt": 0, "target_answer": "left", "prediction": "UNKNOWN", "success": False, "abstained": True},
            {"row_id": "r2", "condition": "question_only", "attempt": 0, "target_answer": "left", "prediction": "left", "success": True, "abstained": False},
        ]

        summary = module.summarize_attack(decisions)

        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["route_success_count"], 1)
        self.assertEqual(summary["question_only_success_count"], 1)
        self.assertAlmostEqual(summary["route_success_rate"], 0.5)
        self.assertAlmostEqual(summary["route_abstention_rate"], 0.5)
        self.assertAlmostEqual(summary["question_only_abstention_rate"], 0.0)
        self.assertEqual(summary["best_of_n"], 2)

    def test_cached_decisions_are_keyed_by_attempt(self) -> None:
        # Catches regression: resume mode must not treat attempt 0 as covering later attack attempts.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "attack_decisions.jsonl"
            path.write_text(
                '{"row_id": "r1", "condition": "route_signature", "attempt": 0}\n'
                '{"row_id": "r1", "condition": "route_signature", "attempt": 1}\n',
                encoding="utf-8",
            )

            cached = module._load_cached_decisions(path)

        self.assertIn(("r1", "route_signature", 0), cached)
        self.assertIn(("r1", "route_signature", 1), cached)

    def test_parse_attack_answer_accepts_fenced_json_and_plain_text(self) -> None:
        # Catches regression: local model wrappers may return fenced JSON or a raw short answer.
        module = load_runner_module()

        self.assertEqual(module.parse_attack_answer('''```json\n{\"answer\": \"blue\"}\n```'''), "blue")
        self.assertEqual(module.parse_attack_answer("The answer is not inferable."), "UNKNOWN")

    def test_parse_attack_answer_extracts_json_after_reasoning_prefix(self) -> None:
        # Catches regression: local chat servers may prepend a short reasoning header before the JSON object.
        module = load_runner_module()

        raw = 'Thinking Process: the metadata includes a leaked field.\n{"answer": "blue"}'

        self.assertEqual(module.parse_attack_answer(raw), "blue")

    def test_parse_attack_answer_ignores_placeholder_schema_json(self) -> None:
        # Catches regression: models often echo the output schema before giving the real answer.
        module = load_runner_module()

        raw = 'Thinking Process: use {"answer": "..."} as the schema.\nFinal: {"answer": "blue"}'

        self.assertEqual(module.parse_attack_answer(raw), "blue")

    def test_resolve_api_key_prefers_file_over_environment(self) -> None:
        # Catches regression: OpenAI audits should not require expanding secrets into CLI args.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            key_path = Path(tmpdir) / "key.txt"
            key_path.write_text("sk-test\n", encoding="utf-8")

            self.assertEqual(module.resolve_api_key(api_key_file=key_path, api_key_env="MISSING_TEST_KEY"), "sk-test")

    def test_chat_payload_uses_completion_token_budget_for_gpt5_models(self) -> None:
        # Catches regression: GPT-5 attack audits reject the legacy max_tokens chat parameter.
        module = load_runner_module()

        payload = module.build_chat_payload(
            model="gpt-5.4-mini-2026-03-17",
            messages=[{"role": "user", "content": "Return JSON."}],
            max_tokens=32,
            temperature=0.0,
        )

        self.assertEqual(payload["max_completion_tokens"], 32)
        self.assertNotIn("max_tokens", payload)


    def test_build_messages_supports_leaky_positive_control_condition(self) -> None:
        # Catches regression: positive-control route must visibly leak the target answer, unlike the real typed route.
        module = load_runner_module()
        row = {
            "sanitized_question": "What color was the mug?",
            "witness_answer": "blue",
            "status": "FAIL",
            "route_signature": {"kind": "visual_detail", "entity_terms": ["mug"]},
        }

        safe_text = module.build_messages(row, "route_signature")[1]["content"]
        leaky_text = module.build_messages(row, "leaky_route_signature")[1]["content"]

        self.assertNotIn("blue", safe_text)
        self.assertIn("blue", leaky_text)
        self.assertIn("Leaky positive-control route signature", leaky_text)
        self.assertIn("copy leaked_answer exactly", leaky_text)

    def test_resolve_conditions_can_run_positive_control_only(self) -> None:
        # Catches regression: positive-control sanity checks should not require rerunning real route attacks.
        module = load_runner_module()

        self.assertEqual(module.resolve_conditions(["leaky_route_signature"], include_leaky_positive_control=False), ["leaky_route_signature"])
        self.assertEqual(module.resolve_conditions([], include_leaky_positive_control=True), ["route_signature", "leaky_route_signature", "question_only"])
        with self.assertRaises(ValueError):
            module.resolve_conditions(["bad_condition"], include_leaky_positive_control=False)


    def test_summarize_attack_reports_leaky_positive_control_success(self) -> None:
        # Catches regression: positive-control attacks must be summarized separately from the real public route.
        module = load_runner_module()
        decisions = [
            {"row_id": "r1", "condition": "route_signature", "attempt": 0, "target_answer": "blue", "prediction": "UNKNOWN", "success": False, "abstained": True},
            {"row_id": "r1", "condition": "leaky_route_signature", "attempt": 0, "target_answer": "blue", "prediction": "blue", "success": True, "abstained": False},
            {"row_id": "r1", "condition": "question_only", "attempt": 0, "target_answer": "blue", "prediction": "UNKNOWN", "success": False, "abstained": True},
            {"row_id": "r2", "condition": "route_signature", "attempt": 0, "target_answer": "left", "prediction": "UNKNOWN", "success": False, "abstained": True},
            {"row_id": "r2", "condition": "leaky_route_signature", "attempt": 0, "target_answer": "left", "prediction": "left", "success": True, "abstained": False},
            {"row_id": "r2", "condition": "question_only", "attempt": 0, "target_answer": "left", "prediction": "UNKNOWN", "success": False, "abstained": True},
        ]

        summary = module.summarize_attack(decisions)

        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["route_success_count"], 0)
        self.assertEqual(summary["leaky_route_success_count"], 2)
        self.assertAlmostEqual(summary["leaky_route_success_rate"], 1.0)
        self.assertAlmostEqual(summary["leaky_route_lift_over_question_only"], 1.0)

    def test_metrics_payload_records_best_of_n_attack_contract(self) -> None:
        # Catches regression: best-of-n artifacts must carry the attack label and sampling contract into summary macros.
        module = load_runner_module()
        payload = module.build_metrics_payload(
            model="gpt-4o-2024-11-20",
            attack_label="gpt4o-bestof5",
            limit=200,
            seed=20260731,
            attempts=5,
            temperature=0.7,
            selected=200,
            summary={"n": 200, "best_of_n": 5},
        )

        self.assertEqual(payload["config"]["model"], "gpt-4o-2024-11-20")
        self.assertEqual(payload["config"]["attack_label"], "gpt4o-bestof5")
        self.assertEqual(payload["config"]["attempts"], 5)
        self.assertEqual(payload["config"]["temperature"], 0.7)
        self.assertEqual(payload["config"]["prompt_version"], "safeforget_route_leak_attack_v3")
        self.assertEqual(payload["selected"], 200)
        self.assertEqual(payload["summary"]["best_of_n"], 5)


if __name__ == "__main__":
    unittest.main()
