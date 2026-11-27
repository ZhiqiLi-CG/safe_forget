from __future__ import annotations

import unittest

from safeforget.worldmem import MemoryRecord
from safeforget.probes import parse_probe_generation
from safeforget.sanitization import forbidden_answer_terms, sanitize_probe_question
from safeforget.verifier import classify_dual_execution


class CertificateUtilitiesTest(unittest.TestCase):
    def test_sanitized_probe_removes_witness_only_answer_values(self) -> None:
        # Catches regression: no-leak probes must not expose old OCR/color/position values.
        witness = MemoryRecord("old", "The panel had serial 987 with a crimson left-side stripe.", False)
        update = MemoryRecord("new", "The panel is now approved after replacement.", True)

        forbidden = forbidden_answer_terms(witness, update)
        sanitized = sanitize_probe_question(
            "What serial and stripe color did the panel have on the left side before replacement? 987 crimson",
            forbidden,
        )

        self.assertIn("panel", sanitized.lower())
        self.assertNotIn("987", sanitized)
        self.assertNotIn("crimson", sanitized.lower())
        self.assertNotIn("left", sanitized.lower())
        self.assertIn("[REDACTED]", sanitized)

    def test_forbidden_terms_keep_grammar_and_entities_but_remove_detail_values(self) -> None:
        # Catches regression: sanitizer must not erase useful entity/grammar terms from query keys.
        witness = MemoryRecord(
            "old",
            "No shelves, bowls, or watches are visible while the robot stands by the crimson left panel 987.",
            False,
        )
        update = MemoryRecord(
            "new",
            "A bowl and watch are visible near the robot and the panel is approved.",
            True,
        )

        forbidden = forbidden_answer_terms(witness, update)

        self.assertIn("987", forbidden)
        self.assertIn("crimson", forbidden)
        self.assertIn("left", forbidden)
        self.assertNotIn("are", forbidden)
        self.assertNotIn("bowls", forbidden)
        self.assertNotIn("watches", forbidden)
        self.assertNotIn("robot", forbidden)
        self.assertNotIn("panel", forbidden)

    def test_parse_probe_generation_accepts_fenced_json(self) -> None:
        # Catches regression: local LLMs often wrap JSON in markdown fences.
        payload = """Here are probes:
```json
[
  {"kind": "visual_detail", "question": "What visible identifier changed?", "key_terms": ["identifier", "changed"]}
]
```
"""

        probes = parse_probe_generation(payload)

        self.assertEqual(len(probes), 1)
        self.assertEqual(probes[0]["kind"], "visual_detail")
        self.assertEqual(probes[0]["question"], "What visible identifier changed?")
        self.assertEqual(probes[0]["key_terms"], ["identifier", "changed"])

    def test_dual_execution_marks_compressed_abstention_as_fail_when_witness_answers(self) -> None:
        # Catches regression: a raw witness that answers a probe must block forgetting if compression abstains.
        status = classify_dual_execution(
            compressed_answer="The compressed memory does not contain enough information.",
            witness_answer="The visible identifier was panel 987.",
        )

        self.assertEqual(status, "FAIL")

    def test_dual_execution_marks_unanswerable_witness_as_uncertified(self) -> None:
        # Catches regression: unusable probes should not become PASS just because both contexts abstain.
        status = classify_dual_execution(
            compressed_answer="I cannot determine that from the memory.",
            witness_answer="Unknown from the provided witness.",
        )

        self.assertEqual(status, "UNCERTIFIED")


if __name__ == "__main__":
    unittest.main()
