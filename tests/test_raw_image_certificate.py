from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.raw_image_certificate")


class WorldMemRawImageValidationTest(unittest.TestCase):
    def test_resolve_memory_image_path_uses_session_attachment_file_path(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            sample_dir = Path(tmp) / "family"
            image_path = sample_dir / "images" / "sample_01" / "sample_01_img_001.png"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"fake png")
            sample_obj = {
                "sample_id": "sample_01",
                "sessions": [
                    {
                        "dialogue": [
                            {
                                "attachments": [
                                    {
                                        "image_id": "sample_01_img_001",
                                        "file_path": "images/sample_01/sample_01_img_001.png",
                                    }
                                ]
                            }
                        ]
                    }
                ],
            }
            raw_memory = {"memory_id": "m1", "image_id": "sample_01_img_001", "_image_path": "sample_01_img_001"}

            resolved = module.resolve_memory_image_path(sample_dir / "sample_01.json", sample_obj, raw_memory)

            self.assertEqual(image_path, resolved)

    def test_select_validation_rows_skips_unusable_rows_and_keeps_unique_witnesses(self) -> None:
        module = load_runner_module()
        rows = [
            {"sample_id": "s1", "witness_memory_id": "w1", "probe_id": "p1", "sanitized_question": "What color is the cup?", "status": "FAIL", "image_path": "/tmp/a.png", "family": "gui", "update_content": "latest", "witness_content": "old"},
            {"sample_id": "s1", "witness_memory_id": "w1", "probe_id": "p2", "sanitized_question": "Duplicate witness", "status": "PASS", "image_path": "/tmp/a.png", "family": "gui", "update_content": "latest", "witness_content": "old"},
            {"sample_id": "s2", "witness_memory_id": "w2", "probe_id": "p3", "sanitized_question": "", "status": "FAIL", "image_path": "/tmp/b.png", "family": "nav", "update_content": "latest", "witness_content": "old"},
            {"sample_id": "s3", "witness_memory_id": "w3", "probe_id": "p4", "sanitized_question": "Where is the bowl?", "status": "UNCERTIFIED", "image_path": "/tmp/c.png", "family": "nav", "update_content": "latest", "witness_content": "old"},
        ]

        selected = module.select_validation_rows(rows, limit=5)

        self.assertEqual(["p1", "p4"], [row["probe_id"] for row in selected])
        self.assertEqual(2, len({(row["sample_id"], row["witness_memory_id"]) for row in selected}))

    def test_select_complete_witness_rows_keeps_all_usable_probes_for_selected_witnesses(self) -> None:
        # Catches regression: the image-native complete-subset mode must not silently
        # collapse each witness to a single probe row.
        module = load_runner_module()
        rows = [
            {"sample_id": "s1", "witness_memory_id": "w1", "probe_id": "p1", "sanitized_question": "Q1", "status": "FAIL", "image_path": "/tmp/a.png", "family": "gui", "update_content": "latest", "witness_content": "old"},
            {"sample_id": "s1", "witness_memory_id": "w1", "probe_id": "p2", "sanitized_question": "Q2", "status": "PASS", "image_path": "/tmp/a.png", "family": "gui", "update_content": "latest", "witness_content": "old"},
            {"sample_id": "s2", "witness_memory_id": "w2", "probe_id": "p3", "sanitized_question": "Q3", "status": "UNCERTIFIED", "image_path": "/tmp/b.png", "family": "nav", "update_content": "latest", "witness_content": "old"},
            {"sample_id": "s3", "witness_memory_id": "w3", "probe_id": "p4", "sanitized_question": "", "status": "FAIL", "image_path": "/tmp/c.png", "family": "nav", "update_content": "latest", "witness_content": "old"},
        ]

        selected = module.select_complete_witness_rows(rows, witness_limit=1)

        self.assertEqual(["p1", "p2"], [row["probe_id"] for row in selected])
        self.assertEqual({("s1", "w1")}, {(row["sample_id"], row["witness_memory_id"]) for row in selected})

    def test_build_raw_image_messages_do_not_include_witness_text(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "frame.png"
            image_path.write_bytes(b"png-bytes")
            row = {
                "sanitized_question": "What object was visible?",
                "update_content": "The updated memory says the object moved to the counter.",
                "witness_content": "The retired witness says the secret answer was a blue ladle.",
            }

            messages = module.build_raw_image_messages(row, image_path)

            payload = json.dumps(messages)
            self.assertIn("data:image/png;base64,", payload)
            self.assertIn("What object was visible?", payload)
            self.assertIn("updated memory", payload.lower())
            self.assertNotIn("blue ladle", payload.lower())
            self.assertNotIn("secret answer", payload.lower())

    def test_summarize_metrics_reports_status_and_preservation_agreement(self) -> None:
        module = load_runner_module()
        rows = [
            {"sample_id": "s1", "witness_memory_id": "w1", "text_status": "PASS", "image_status": "PASS", "family": "gui"},
            {"sample_id": "s1", "witness_memory_id": "w1", "text_status": "FAIL", "image_status": "UNCERTIFIED", "family": "gui"},
            {"sample_id": "s2", "witness_memory_id": "w2", "text_status": "FAIL", "image_status": "PASS", "family": "nav"},
        ]

        metrics = module.summarize_metrics(rows)

        self.assertEqual(3, metrics["n"])
        self.assertAlmostEqual(1 / 3, metrics["status_agreement"])
        self.assertAlmostEqual(2 / 3, metrics["preservation_agreement"])
        self.assertEqual(1, metrics["confusion"]["FAIL"]["UNCERTIFIED"])
        self.assertAlmostEqual(1.0, metrics["by_family"]["gui"]["preservation_agreement"])
        self.assertEqual(2, metrics["certificate_n"])
        self.assertAlmostEqual(0.5, metrics["certificate_preservation_agreement"])
        self.assertAlmostEqual(0.0, metrics["certificate_status_agreement"])
        self.assertEqual(1, metrics["certificate_confusion"]["FAIL"]["UNCERTIFIED"])

    def test_run_validation_classifies_string_status_without_falling_to_error(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            image_path = out_dir / "frame.png"
            image_path.write_bytes(b"png-bytes")
            row = {
                "sample_id": "s1",
                "dataset": "d",
                "domain": "dom",
                "family": "fam",
                "update_memory_id": "u1",
                "witness_memory_id": "w1",
                "probe_id": "p1",
                "status": "PASS",
                "sanitized_question": "What color is the marker?",
                "update_content": "The marker is red.",
                "witness_content": "The marker is red.",
                "image_id": "img1",
                "image_path": str(image_path),
            }
            calls = iter([
                {"content": "red", "usage": {}, "latency_ms": 1.0},
                {"content": "red", "usage": {}, "latency_ms": 1.0},
                {"content": "red", "usage": {}, "latency_ms": 1.0},
            ])
            old_chat = module.chat
            module.chat = lambda *args, **kwargs: next(calls)
            try:
                traces = module.run_validation([row], "http://unused/v1", "model", 16, 1.0, 7, out_dir, False)
            finally:
                module.chat = old_chat

            self.assertEqual("PASS", traces[0]["text_status"])
            self.assertEqual("PASS", traces[0]["image_status"])
            self.assertNotIn("error", traces[0])

    def test_validation_key_includes_sample_id_for_resume_safety(self) -> None:
        module = load_runner_module()

        left = module.validation_key({"sample_id": "s1", "probe_id": "p"})
        right = module.validation_key({"sample_id": "s2", "probe_id": "p"})

        self.assertNotEqual(left, right)
        self.assertEqual(("s1", "p"), left)

    def test_summarize_metrics_reports_wilson_interval_for_preservation(self) -> None:
        module = load_runner_module()
        rows = [
            {"text_status": "PASS", "image_status": "PASS", "family": "gui"},
            {"text_status": "FAIL", "image_status": "UNCERTIFIED", "family": "gui"},
            {"text_status": "FAIL", "image_status": "PASS", "family": "nav"},
        ]

        metrics = module.summarize_metrics(rows)

        self.assertEqual(2, metrics["preservation_agreement_count"])
        self.assertEqual(3, metrics["preservation_agreement_n"])
        self.assertEqual([0.208, 0.939], [round(x, 3) for x in metrics["preservation_agreement_wilson95"]])


if __name__ == "__main__":
    unittest.main()
