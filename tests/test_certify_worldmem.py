from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def load_runner_module():
    return importlib.import_module("safeforget.experiments.certify_worldmem")


def load_manifest_module():
    return importlib.import_module("safeforget.experiments.build_manifests")


class WorldMemExecutableCertificateCliTest(unittest.TestCase):
    def test_resume_pair_key_includes_generation_seed(self) -> None:
        # Catches regression: a completed seed must not suppress another seed's certificate trace.
        module = load_runner_module()

        key_a = module._pair_key(
            {"sample_id": "s1", "update_memory_id": "u1", "witness_memory_id": "w1", "generation_seed": 11}
        )
        key_b = module._pair_key(
            {"sample_id": "s1", "update_memory_id": "u1", "witness_memory_id": "w1", "generation_seed": 12}
        )

        self.assertNotEqual(key_a, key_b)
        self.assertEqual(key_a, ("s1", "u1", "w1", 11))
        self.assertEqual(key_a, module._pair_key_from_parts("s1", "u1", "w1", 11))

    def test_generation_failure_emits_uncertified_trace_with_witness_identity(self) -> None:
        # Catches regression: a failed generator call cannot silently discard a witness from downstream gates.
        module = load_runner_module()
        update = module.MemoryRecord("u1", "compressed memory", True)
        witness = module.MemoryRecord("w1", "retired visual witness", False)

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "artifact"
            argv = [
                "runner",
                "--data-root",
                temp_dir,
                "--out-dir",
                str(out_dir),
                "--limit-updates",
                "1",
                "--probe-seeds",
                "11",
            ]
            with (
                patch.object(module, "load_worldmem_samples", return_value=[object()]),
                patch.object(module, "_iter_update_witnesses", return_value=[("sample-1", "write:u1", update, witness)]),
                patch.object(module, "_chat", side_effect=RuntimeError("generator unavailable")),
                patch.object(sys, "argv", argv),
            ):
                self.assertEqual(module.main(), 0)

            traces = [json.loads(line) for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(traces), 1)
        trace = traces[0]
        self.assertEqual(trace["generation_seed"], 11)
        self.assertEqual(trace["sample_id"], "sample-1")
        self.assertEqual(trace["update_memory_id"], "u1")
        self.assertEqual(trace["witness_memory_id"], "w1")
        self.assertEqual(trace["status"], "UNCERTIFIED")
        self.assertEqual(trace["failure_stage"], "generation")


    def test_execution_requests_record_replayable_payloads_for_both_branches(self) -> None:
        # Catches regression: executor calls must be independently replayable from JSONL artifacts.
        module = load_runner_module()
        update = module.MemoryRecord("u1", "The panel has a blue stripe.", True)
        witness = module.MemoryRecord("w1", "The retired panel has a blue stripe.", False)
        responses = [
            {"content": '[{"kind": "visual_detail", "question": "What visual detail does the panel have?", "key_terms": ["panel"]}]', "usage": {}, "latency_ms": 1.0},
            {"content": "blue stripe", "usage": {}, "latency_ms": 1.0},
            {"content": "blue stripe", "usage": {}, "latency_ms": 1.0},
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "artifact"
            argv = ["runner", "--data-root", temp_dir, "--out-dir", str(out_dir), "--limit-updates", "1", "--max-probes", "1", "--probe-seeds", "11"]
            with (
                patch.object(module, "load_worldmem_samples", return_value=[object()]),
                patch.object(module, "_iter_update_witnesses", return_value=[("sample-1", "write:u1", update, witness)]),
                patch.object(module, "_chat", side_effect=responses),
                patch.object(sys, "argv", argv),
            ):
                self.assertEqual(module.main(), 0)

            execution_requests = [json.loads(line) for line in (out_dir / "execution_requests.jsonl").read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(execution_requests), 2)
        for request_row, branch in zip(execution_requests, ("compressed", "witness"), strict=True):
            self.assertEqual(request_row["sample_id"], "sample-1")
            self.assertEqual(request_row["update_memory_id"], "u1")
            self.assertEqual(request_row["witness_memory_id"], "w1")
            self.assertEqual(request_row["generation_seed"], 11)
            self.assertTrue(request_row["probe_id"])
            self.assertEqual(request_row["branch"], branch)
            self.assertEqual(request_row["endpoint"], "http://127.0.0.1:8002/v1")
            self.assertEqual(request_row["model"], "gemma-4-31b-it")
            self.assertEqual(request_row["max_tokens"], 96)
            self.assertEqual(request_row["temperature"], 0.0)
            self.assertEqual(request_row["timeout"], 120.0)
            self.assertEqual(request_row["seed"], 11)
            self.assertEqual(request_row["messages"][0]["role"], "system")
            self.assertEqual(request_row["messages"][1]["role"], "user")

    def test_build_worldmem_manifests_writes_interactive_and_broad_files(self) -> None:
        module = load_manifest_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "worldmem"
            out_dir = Path(temp_dir) / "manifests"
            rows = [
                ("agent/gui/webarena_lite/a.json", "a"),
                ("agent/embodied/eb_nav_long_horizon/b.json", "b"),
                ("lifelong/project/other/c.json", "c"),
            ]
            for rel, sample_id in rows:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"sample_id": sample_id, "memory_points": [], "qa_checkpoints": []}), encoding="utf-8")
            argv = [
                "builder",
                "--data-root",
                str(root),
                "--out-dir",
                str(out_dir),
                "--interactive-limit",
                "10",
                "--broad-limit",
                "2",
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(module.main(), 0)

            interactive = json.loads((out_dir / "interactive_transition_manifest.json").read_text(encoding="utf-8"))
            broad = json.loads((out_dir / "broad_grouped_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue((out_dir / "manifest_summary.json").exists())

        self.assertEqual(interactive["sample_ids"], ["b", "a"])
        self.assertEqual(broad["num_samples"], 2)

if __name__ == "__main__":
    unittest.main()
