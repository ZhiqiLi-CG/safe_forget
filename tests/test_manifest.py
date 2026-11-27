from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, sample_metadata_from_path


class WorldMemManifestTest(unittest.TestCase):
    def test_sample_metadata_from_path_extracts_domain_family_dataset(self) -> None:
        root = Path("/data/root")
        path = root / "agent" / "embodied" / "eb_nav_complex_instruction" / "eb_nav_complex_instruction_01.json"

        metadata = sample_metadata_from_path(root, path)

        self.assertEqual(metadata["source_path"], "agent/embodied/eb_nav_complex_instruction/eb_nav_complex_instruction_01.json")
        self.assertEqual(metadata["domain"], "agent/embodied")
        self.assertEqual(metadata["family"], "agent/embodied/eb_nav_complex_instruction")
        self.assertEqual(metadata["dataset"], "eb_nav_complex_instruction")


    def test_sample_metadata_for_two_level_dataset_does_not_use_filename_as_family(self) -> None:
        root = Path("/data/root")
        path = root / "lifelong" / "personal" / "personal_03.json"

        metadata = sample_metadata_from_path(root, path)

        self.assertEqual(metadata["domain"], "lifelong/personal")
        self.assertEqual(metadata["family"], "lifelong/personal")
        self.assertEqual(metadata["dataset"], "personal")

    def test_load_worldmem_samples_attaches_metadata(self) -> None:
        sample_obj = {
            "sample_id": "s1",
            "memory_points": [],
            "qa_checkpoints": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent" / "gui" / "webarena_lite" / "sample.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(sample_obj), encoding="utf-8")

            samples = load_worldmem_samples(Path(tmp), small_only=False)

        self.assertEqual(samples[0].source_path, "agent/gui/webarena_lite/sample.json")
        self.assertEqual(samples[0].domain, "agent/gui")
        self.assertEqual(samples[0].family, "agent/gui/webarena_lite")
        self.assertEqual(samples[0].dataset, "webarena_lite")

    def test_filter_worldmem_samples_applies_manifest_and_family(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, sample_id in [
                ("agent/gui/webarena_lite/a.json", "a"),
                ("agent/embodied/eb_nav_long_horizon/b.json", "b"),
            ]:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"sample_id": sample_id, "memory_points": [], "qa_checkpoints": []}), encoding="utf-8")
            samples = load_worldmem_samples(root, small_only=False)

        filtered = filter_worldmem_samples(
            samples,
            manifest_ids={"a", "b"},
            include_domains=set(),
            include_families={"agent/gui/webarena_lite"},
            include_datasets=set(),
        )

        self.assertEqual([sample.sample_id for sample in filtered], ["a"])


if __name__ == "__main__":
    unittest.main()
