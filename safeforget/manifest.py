"""Sample metadata, sample manifests and sample filters for WorldMemArena."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from safeforget.worldmem import WorldMemSample


def sample_metadata_from_path(root: Path, path: Path) -> dict[str, str]:
    relative = Path(path).relative_to(root).as_posix()
    parts = relative.split("/")
    dataset = parts[-2] if len(parts) >= 2 else ""
    domain = "/".join(parts[:2]) if len(parts) >= 2 else ""
    family = "/".join(parts[:3]) if len(parts) >= 4 else domain
    return {
        "source_path": relative,
        "domain": domain,
        "family": family,
        "dataset": dataset,
    }


def load_sample_manifest(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        ids = payload.get("sample_ids", [])
    else:
        ids = payload
    return {str(sample_id) for sample_id in ids}


def filter_worldmem_samples(
    samples: list[WorldMemSample],
    manifest_ids: set[str] | None = None,
    include_domains: set[str] | None = None,
    include_families: set[str] | None = None,
    include_datasets: set[str] | None = None,
) -> list[WorldMemSample]:
    include_domains = include_domains or set()
    include_families = include_families or set()
    include_datasets = include_datasets or set()
    filtered: list[WorldMemSample] = []
    for sample in samples:
        if manifest_ids is not None and sample.sample_id not in manifest_ids:
            continue
        if include_domains and sample.domain not in include_domains:
            continue
        if include_families and sample.family not in include_families:
            continue
        if include_datasets and sample.dataset not in include_datasets:
            continue
        filtered.append(sample)
    return filtered
