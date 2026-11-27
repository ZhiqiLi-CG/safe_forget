from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.second_verifier")


SAFE_METADATA = {
    "probe_quality": {"is_valid": True, "invalid_reasons": []},
    "no_leak_audit": {"is_safe": True, "leaked_terms": []},
}


class WorldMemSecondVerifierTest(unittest.TestCase):
    def test_parse_verifier_json_accepts_fenced_payload(self) -> None:
        module = load_runner_module()

        parsed = module.parse_verifier_response('```json\n{"status":"fail","rationale":"missing slot"}\n```')

        self.assertEqual("FAIL", parsed["status"])
        self.assertEqual("missing slot", parsed["rationale"])

    def test_parse_verifier_json_recovers_status_from_truncated_rationale(self) -> None:
        module = load_runner_module()

        parsed = module.parse_verifier_response('{"status":"FAIL","rationale":"the answers disagree')

        self.assertEqual("FAIL", parsed["status"])
        self.assertIn("recovered", parsed["rationale"])

    def test_non_rejudgeable_rows_remain_protocol_uncertified(self) -> None:
        module = load_runner_module()
        rows = [
            {
                "sample_id": "s1",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "probe_id": "p1",
                "status": "UNCERTIFIED",
                "failure_stage": "probe_validation",
                "sanitized_question": "What color was the mug?",
                "compressed_answer": "blue",
                "witness_answer": "red",
                "probe_quality": {"is_valid": False, "invalid_reasons": ["query_time_key_leak"]},
                "no_leak_audit": {"is_safe": False},
            }
        ]

        rewritten = module.rewrite_certificate_rows(rows, {})

        self.assertEqual("UNCERTIFIED", rewritten[0]["status"])
        self.assertEqual("protocol_safety_boundary", rewritten[0]["second_verifier_decision_source"])
        self.assertEqual("UNCERTIFIED", rewritten[0]["second_verifier_status"])

    def test_rejudgeable_rows_use_second_verifier_status(self) -> None:
        module = load_runner_module()
        row = {
            "sample_id": "s1",
            "update_memory_id": "u1",
            "witness_memory_id": "w1",
            "probe_id": "p1",
            "status": "PASS",
            "sanitized_question": "What color was the mug?",
            "compressed_answer": "blue",
            "witness_answer": "red",
            **SAFE_METADATA,
        }
        key = module.trace_key(row, "gpt-test", "v1")

        rewritten = module.rewrite_certificate_rows(
            [row],
            {key: {"trace_key": key, "status": "FAIL", "rationale": "answers disagree", "model": "gpt-test"}},
            model="gpt-test",
            prompt_version="v1",
        )

        self.assertEqual("FAIL", rewritten[0]["status"])
        self.assertEqual("PASS", rewritten[0]["original_status"])
        self.assertEqual("independent_second_verifier", rewritten[0]["second_verifier_decision_source"])

    def test_metrics_include_kappa_and_witness_preservation_overlap(self) -> None:
        module = load_runner_module()
        original = [
            {"sample_id": "s1", "witness_memory_id": "w1", "status": "PASS", "probe_id": "p1", **SAFE_METADATA},
            {"sample_id": "s1", "witness_memory_id": "w2", "status": "FAIL", "probe_id": "p2", **SAFE_METADATA},
            {"sample_id": "s1", "witness_memory_id": "w3", "status": "UNCERTIFIED", "probe_id": "p3", **SAFE_METADATA},
        ]
        rewritten = [
            {**original[0], "status": "PASS", "original_status": "PASS", "second_verifier_decision_source": "independent_second_verifier"},
            {**original[1], "status": "FAIL", "original_status": "FAIL", "second_verifier_decision_source": "independent_second_verifier"},
            {**original[2], "status": "FAIL", "original_status": "UNCERTIFIED", "second_verifier_decision_source": "independent_second_verifier"},
        ]

        metrics = module.summarize_verifier_run(original, rewritten, model="gpt-test", prompt_version="v1")

        self.assertEqual(3, metrics["num_source_rows"])
        self.assertEqual(3, metrics["num_openai_rejudged_rows"])
        self.assertAlmostEqual(2 / 3, metrics["row_agreement"]["accuracy"])
        self.assertLess(metrics["row_agreement"]["cohen_kappa"], 1.0)
        self.assertEqual(2, metrics["witness_preservation"]["original_preserved"])
        self.assertEqual(2, metrics["witness_preservation"]["second_verifier_preserved"])
        self.assertAlmostEqual(1.0, metrics["witness_preservation"]["jaccard"])

    def test_write_outputs_creates_trace_and_metrics_files(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rows = [
                {
                    "sample_id": "s1",
                    "update_memory_id": "u1",
                    "witness_memory_id": "w1",
                    "probe_id": "p1",
                    "status": "PASS",
                    "sanitized_question": "What color was the mug?",
                    "compressed_answer": "blue",
                    "witness_answer": "red",
                    **SAFE_METADATA,
                }
            ]
            key = module.trace_key(rows[0], "gpt-test", "v1")
            decisions = {key: {"trace_key": key, "status": "FAIL", "rationale": "answers disagree", "model": "gpt-test"}}

            payload = module.write_outputs(rows, decisions, out_dir, model="gpt-test", prompt_version="v1")

            self.assertEqual("FAIL", json.loads((out_dir / "gpt_certificate_traces.jsonl").read_text().strip())["status"])
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertEqual(1, payload["metrics"]["num_openai_rejudged_rows"])


if __name__ == "__main__":
    unittest.main()
