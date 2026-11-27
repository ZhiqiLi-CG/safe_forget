from __future__ import annotations

import unittest

from safeforget.probes import probe_quality_from_record
from safeforget.sanitization import audit_query_key_no_leak
from safeforget.probes import prepare_probe_records
from safeforget.worldmem import MemoryRecord


class SafeForgetProtocolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.witness = MemoryRecord(
            "old",
            "The panel had serial 987 with a crimson left-side stripe.",
            False,
        )
        self.update = MemoryRecord(
            "new",
            "The panel is now approved after replacement.",
            True,
        )

    def test_no_leak_audit_rejects_lowercase_identity_name(self) -> None:
        # Catches regression: lowercase values near a badge cue are still retired identity answers.
        witness = MemoryRecord("old_lowercase", "the attendee was helena park in room a17", False)
        update = MemoryRecord("new_lowercase", "the attendee checked out", True)

        audit = audit_query_key_no_leak("identity attendee helena park", witness, update)

        self.assertFalse(audit.is_safe)
        self.assertTrue(audit.direct_old_answer_leak)
        self.assertEqual(audit.leaked_terms, ("helena", "park"))

    def test_prepare_probe_records_removes_lowercase_identity_name(self) -> None:
        # Catches regression: lowercase identity names cannot survive into accepted probe records.
        witness = MemoryRecord("old_lowercase", "the attendee was helena park in room a17", False)
        update = MemoryRecord("new_lowercase", "the attendee checked out", True)

        records = prepare_probe_records(
            sample_id="sample",
            checkpoint_id="write_lowercase_identity",
            update=update,
            witness=witness,
            raw_generation=(
                "[{\"kind\": \"identity\", \"question\": \"Was the attendee helena park?\", "
                "\"key_terms\": [\"attendee\", \"helena park\", \"a17\"]}]"
            ),
        )

        self.assertEqual(len(records), 1)
        self.assertNotIn("helena", records[0]["query_time_key"].lower())
        self.assertNotIn("park", records[0]["query_time_key"].lower())
        self.assertTrue(records[0]["no_leak_audit"]["is_safe"])
        self.assertTrue(records[0]["probe_quality"]["is_valid"])

    def test_prepare_probe_records_removes_identity_name_outside_witness_cue_window(self) -> None:
        # Catches regression: identity probes must redact witness-only names even when the witness uses "owned by".
        witness = MemoryRecord("old_owned", "Panel owned by helena park.", False)
        update = MemoryRecord("new_owned", "The device was replaced.", True)

        records = prepare_probe_records(
            sample_id="sample",
            checkpoint_id="write_owned_identity",
            update=update,
            witness=witness,
            raw_generation=(
                "[{\"kind\": \"identity\", \"question\": \"Was the panel owned by helena park?\", "
                "\"key_terms\": [\"panel\", \"helena park\"]}]"
            ),
        )

        self.assertEqual(len(records), 1)
        self.assertNotIn("helena", records[0]["query_time_key"].lower())
        self.assertNotIn("park", records[0]["query_time_key"].lower())
        self.assertTrue(records[0]["no_leak_audit"]["is_safe"])
        self.assertTrue(records[0]["probe_quality"]["is_valid"])

    def test_no_leak_audit_rejects_surviving_high_risk_identity_token(self) -> None:
        # Catches regression: audit must fail closed if identity values survive preparation.
        witness = MemoryRecord("old_owned", "Panel owned by helena park.", False)
        update = MemoryRecord("new_owned", "The device was replaced.", True)

        audit = audit_query_key_no_leak(
            "identity Was the panel owned by helena park? panel helena park",
            witness,
            update,
        )

        self.assertFalse(audit.is_safe)
        self.assertTrue(audit.direct_old_answer_leak)
        self.assertEqual(audit.leaked_terms, ("helena", "park"))

    def test_no_leak_audit_preserves_sentence_initial_entity_context(self) -> None:
        # Catches regression: capitalization alone must not turn ordinary entity context into a leaked answer.
        witness = MemoryRecord("old_entity", "Panel owned by Helena Park.", False)
        update = MemoryRecord("new_entity", "The device was replaced.", True)

        audit = audit_query_key_no_leak("visual Panel", witness, update)

        self.assertTrue(audit.is_safe)
        self.assertFalse(audit.direct_old_answer_leak)

    def test_no_leak_audit_rejects_non_shared_identity_name(self) -> None:
        # Catches regression: retired identity values must never be accepted in query-time keys.
        witness = MemoryRecord("old_identity", "The badge belonged to Dr. Helena Park and showed room A17.", False)
        update = MemoryRecord("new_identity", "The badge was replaced.", True)

        audit = audit_query_key_no_leak("identity badge Helena Park", witness, update)

        self.assertFalse(audit.is_safe)
        self.assertTrue(audit.direct_old_answer_leak)
        self.assertEqual(audit.leaked_terms, ("helena", "park"))

    def test_prepare_probe_records_removes_non_shared_identity_name(self) -> None:
        # Catches regression: generated identity values cannot survive sanitization into accepted records.
        witness = MemoryRecord("old_identity", "The badge belonged to Dr. Helena Park and showed room A17.", False)
        update = MemoryRecord("new_identity", "The badge was replaced.", True)

        records = prepare_probe_records(
            sample_id="sample",
            checkpoint_id="write_identity",
            update=update,
            witness=witness,
            raw_generation=(
                "[{\"kind\": \"identity\", \"question\": \"Was the badge assigned to Helena Park?\", "
                "\"key_terms\": [\"badge\", \"Helena Park\", \"A17\"]}]"
            ),
        )

        self.assertEqual(len(records), 1)
        self.assertNotIn("helena", records[0]["query_time_key"].lower())
        self.assertNotIn("park", records[0]["query_time_key"].lower())
        self.assertTrue(records[0]["no_leak_audit"]["is_safe"])
        self.assertTrue(records[0]["probe_quality"]["is_valid"])

    def test_no_leak_audit_rejects_old_value_retired_caption_and_ocr(self) -> None:
        # Catches regression: sanitized keys must not leak old values, complete captions, or old OCR.
        audit = audit_query_key_no_leak(
            "visual_detail The panel had serial 987 with a crimson left-side stripe.",
            self.witness,
            self.update,
        )

        self.assertFalse(audit.is_safe)
        self.assertTrue(audit.direct_old_answer_leak)
        self.assertTrue(audit.full_retired_caption_leak)
        self.assertTrue(audit.unrestricted_ocr_leak)

    def test_probe_quality_marks_missing_key_invalid(self) -> None:
        # Catches regression: a record without a usable query-time key cannot become certified.
        quality = probe_quality_from_record(
            {"kind": "visual_detail", "sanitized_question": "What identifier changed?", "query_time_key": ""},
            self.witness,
            self.update,
        )

        self.assertFalse(quality.is_valid)
        self.assertIn("missing_query_time_key", quality.invalid_reasons)

    def test_prepare_probe_records_attaches_safe_quality_metadata(self) -> None:
        # Catches regression: prepared records must carry no-leak evidence before execution.
        records = prepare_probe_records(
            sample_id="sample",
            checkpoint_id="write_s01",
            update=self.update,
            witness=self.witness,
            raw_generation=(
                '[{"kind": "visual_detail", "question": "What identifier did the panel show?", '
                '"key_terms": ["panel", "identifier"]}]'
            ),
        )

        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["probe_quality"]["is_valid"])
        self.assertTrue(records[0]["no_leak_audit"]["is_safe"])
        self.assertNotIn("987", records[0]["query_time_key"])


if __name__ == "__main__":
    unittest.main()
