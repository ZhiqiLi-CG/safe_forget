from __future__ import annotations

import importlib
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.uncertified_audit")


class WorldMemUncertifiedSemanticAuditTest(unittest.TestCase):
    def test_select_stratified_rows_balances_reasons_and_dedupes_seed_repeats(self) -> None:
        # Catches regression: audit samples should cover each reason while avoiding duplicate probe seeds for the same witness question.
        module = load_runner_module()
        rows = [
            {"status": "UNCERTIFIED", "sample_id": "s", "update_memory_id": "u", "witness_memory_id": "w1", "probe_id": "p0s1", "sanitized_question": "Where is the cup?", "compressed_answer": "UNKNOWN", "witness_answer": "UNKNOWN", "probe_quality": {"invalid_reasons": []}},
            {"status": "UNCERTIFIED", "sample_id": "s", "update_memory_id": "u", "witness_memory_id": "w1", "probe_id": "p0s2", "sanitized_question": "Where is the cup?", "compressed_answer": "UNKNOWN", "witness_answer": "UNKNOWN", "probe_quality": {"invalid_reasons": []}},
            {"status": "UNCERTIFIED", "sample_id": "s", "update_memory_id": "u", "witness_memory_id": "w2", "probe_id": "p1", "failure_stage": "probe_validation", "probe_quality": {"invalid_reasons": ["query_time_key_leak"]}},
            {"status": "UNCERTIFIED", "sample_id": "s", "update_memory_id": "u", "witness_memory_id": "w3", "probe_id": "p2", "failure_stage": "zero_valid_probes", "probe_quality": {"invalid_reasons": []}},
            {"status": "FAIL", "sample_id": "s", "witness_memory_id": "w4"},
        ]

        selected = module.select_audit_rows(rows, limit=3, seed=7)

        self.assertEqual(len(selected), 3)
        self.assertEqual({module.classify_uncertified_reason(row) for row in selected}, {"unanswerable_witness", "unsafe_key", "malformed_or_no_valid_probe"})
        duplicate_keys = [module.dedupe_key(row) for row in selected]
        self.assertEqual(len(duplicate_keys), len(set(duplicate_keys)))

    def test_protocol_boundary_rows_are_labeled_without_model_call(self) -> None:
        # Catches regression: unsafe-key and zero-valid-probe rows are protocol boundaries, not semantic judge calls.
        module = load_runner_module()
        row = {
            "status": "UNCERTIFIED",
            "sample_id": "s",
            "witness_memory_id": "w",
            "failure_stage": "probe_validation",
            "probe_quality": {"invalid_reasons": ["query_time_key_leak"]},
        }

        decision = module.protocol_boundary_decision(row, model="qwen-test", prompt_variant="strict")

        self.assertEqual(decision["retention_label"], "PROTOCOL_BOUNDARY")
        self.assertFalse(decision["model_called"])
        self.assertEqual(decision["reason"], "unsafe_key")

    def test_summarize_reports_majority_semantic_rate_and_fleiss_kappa(self) -> None:
        # Catches regression: agreement must be over independent label votes, not over already-aggregated majorities.
        module = load_runner_module()
        decisions = [
            {"row_id": "r1", "prompt_variant": "a", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r1", "prompt_variant": "b", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r1", "prompt_variant": "c", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r2", "prompt_variant": "a", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r2", "prompt_variant": "b", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r2", "prompt_variant": "c", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r3", "prompt_variant": "a", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r3", "prompt_variant": "b", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r3", "prompt_variant": "c", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r4", "prompt_variant": "a", "retention_label": "SEMANTIC_RISK", "model_called": True},
            {"row_id": "r4", "prompt_variant": "b", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
            {"row_id": "r4", "prompt_variant": "c", "retention_label": "PROBE_OR_CONTEXT_BAD", "model_called": True},
        ]

        summary = module.summarize_audit([], decisions)

        self.assertEqual(summary["majority_label_counts"], {"PROBE_OR_CONTEXT_BAD": 2, "SEMANTIC_RISK": 2})
        self.assertAlmostEqual(summary["semantic_risk_rate"], 0.5)
        self.assertAlmostEqual(summary["fleiss_kappa"], 1.0 / 3.0, places=4)

    def test_parse_audit_response_accepts_fenced_json_and_normalizes_labels(self) -> None:
        module = load_runner_module()

        parsed = module.parse_audit_response("```json\n{\"probe_quality\":\"valid\",\"witness_grounding\":\"supported\",\"compressed_gap\":\"gap\",\"retention_label\":\"semantic_risk\",\"rationale\":\"old state only in witness\"}\n```")

        self.assertEqual(parsed["probe_quality"], "VALID")
        self.assertEqual(parsed["witness_grounding"], "SUPPORTED")
        self.assertEqual(parsed["compressed_gap"], "GAP")
        self.assertEqual(parsed["retention_label"], "SEMANTIC_RISK")

    def test_parse_audit_response_recovers_labels_from_truncated_rationale(self) -> None:
        # Catches regression: local judges often emit complete enum fields before truncating a long rationale.
        module = load_runner_module()

        parsed = module.parse_audit_response('{"probe_quality":"VALID","witness_grounding":"SUPPORTED","compressed_gap":"GAP","retention_label":"SEMANTIC_RISK","rationale":"unfinished')

        self.assertEqual(parsed["retention_label"], "SEMANTIC_RISK")
        self.assertIn("recovered", parsed["rationale"])

    def test_resolve_api_key_prefers_file_over_environment(self) -> None:
        # Catches regression: external audit runs should read secrets from a file without logging them.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            key_path = Path(tmpdir) / "key.txt"
            key_path.write_text("sk-test\n", encoding="utf-8")

            self.assertEqual(module.resolve_api_key(api_key_file=key_path, api_key_env="MISSING_TEST_KEY"), "sk-test")

    def test_chat_payload_uses_completion_token_budget_for_gpt5_models(self) -> None:
        # Catches regression: GPT-5 chat-completions models reject the legacy max_tokens parameter.
        module = load_runner_module()

        payload = module.build_chat_payload(
            model="gpt-5.4-mini-2026-03-17",
            messages=[{"role": "user", "content": "Return JSON."}],
            max_tokens=384,
            use_response_format=True,
            disable_thinking=False,
        )

        self.assertEqual(payload["max_completion_tokens"], 384)
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(payload["response_format"], {"type": "json_object"})


if __name__ == "__main__":
    unittest.main()
