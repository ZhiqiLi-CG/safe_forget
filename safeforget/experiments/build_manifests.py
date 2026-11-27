from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


from safeforget.selection import select_evenly_spaced
from safeforget.worldmem import load_worldmem_samples

INTERACTIVE_DATASETS = {
    "eb_nav_complex_instruction",
    "eb_alfred_complex_instruction",
    "webarena_lite",
    "eb_nav_long_horizon",
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _manifest(name: str, samples, description: str) -> dict[str, object]:
    return {
        "name": name,
        "description": description,
        "sample_ids": [sample.sample_id for sample in samples],
        "num_samples": len(samples),
        "dataset_counts": dict(sorted(Counter(sample.dataset for sample in samples).items())),
        "family_counts": dict(sorted(Counter(sample.family for sample in samples).items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the WorldMemArena sample manifests used by the experiments.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--interactive-limit", type=int, default=120)
    parser.add_argument("--broad-limit", type=int, default=120)
    parser.add_argument("--small-only", action="store_true")
    args = parser.parse_args()

    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    interactive = [sample for sample in samples if sample.dataset in INTERACTIVE_DATASETS]
    interactive = select_evenly_spaced(interactive, args.interactive_limit)
    broad = select_evenly_spaced(samples, args.broad_limit)

    interactive_payload = _manifest(
        "interactive_transition_v1",
        interactive,
        "Preregistered interactive transition families: eb_nav_complex_instruction, eb_alfred_complex_instruction, webarena_lite, eb_nav_long_horizon.",
    )
    broad_payload = _manifest("broad_grouped_v1", broad, "Evenly spaced support manifest across all local WorldMem samples.")
    _write_json(args.out_dir / "interactive_transition_manifest.json", interactive_payload)
    _write_json(args.out_dir / "broad_grouped_manifest.json", broad_payload)
    _write_json(args.out_dir / "manifest_summary.json", {"interactive_transition_v1": interactive_payload, "broad_grouped_v1": broad_payload})
    print(json.dumps({"interactive": interactive_payload["num_samples"], "broad": broad_payload["num_samples"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
