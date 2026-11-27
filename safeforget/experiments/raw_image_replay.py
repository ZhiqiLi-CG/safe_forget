from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest

BOOTSTRAP_SEED = 13
REPLAY_BRANCHES = {"text": "text_status", "image": "image_status"}
POLICY_COMPARISONS = (
    ("executable_safe_forget", "state_table_no_test"),
    ("executable_safe_forget", "executable_fail_only"),
    ("all_certified_witnesses", "executable_safe_forget"),
)
CROSS_BRANCH_POLICIES = (
    "state_table_no_test",
    "executable_fail_only",
    "executable_safe_forget",
    "all_certified_witnesses",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _status(value: object) -> str:
    status = str(value or "").strip().upper()
    return status if status in {"PASS", "FAIL", "UNCERTIFIED"} else "UNCERTIFIED"


def certificate_rows_from_raw_image_rows(rows: Iterable[dict[str, Any]], status_field: str) -> list[dict[str, Any]]:
    """Convert cached raw-image validation rows into gate-compatible certificates.

    The replay intentionally copies only certificate identifiers and the requested
    status field. It does not copy witness text, image paths, branch answers, or
    route keys, so the downstream gate tests the retain/delete action rather than
    a query-time leakage channel.
    """

    converted: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        witness_id = str(row.get("witness_memory_id", "")).strip()
        update_id = str(row.get("update_memory_id", "")).strip()
        probe_id = str(row.get("probe_id", "")).strip()
        if not sample_id or not witness_id or not probe_id:
            continue
        converted.append({
            "sample_id": sample_id,
            "update_memory_id": update_id,
            "witness_memory_id": witness_id,
            "probe_id": f"{probe_id}:{status_field}",
            "status": _status(row.get(status_field)),
        })
    return converted


def _score_by_question(traces: list[dict[str, Any]], policy: str, split: str) -> dict[tuple[str, str, str], float]:
    scores: dict[tuple[str, str, str], float] = {}
    for row in traces:
        if row.get("policy") != policy or split not in row.get("splits", []):
            continue
        scores[(str(row.get("sample_id", "")), str(row.get("checkpoint_id", "")), str(row.get("question", "")))] = float(row["metrics"]["recall_at_k"])
    return scores


def _paired_delta(traces: list[dict[str, Any]], method: str, baseline: str, split: str, n_resamples: int) -> dict[str, float]:
    method_scores = _score_by_question(traces, method, split)
    baseline_scores = _score_by_question(traces, baseline, split)
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=n_resamples,
        seed=BOOTSTRAP_SEED,
    )


def _paired_delta_between_runs(
    method_traces: list[dict[str, Any]],
    baseline_traces: list[dict[str, Any]],
    policy: str,
    split: str,
    n_resamples: int,
) -> dict[str, float]:
    method_scores = _score_by_question(method_traces, policy, split)
    baseline_scores = _score_by_question(baseline_traces, policy, split)
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=n_resamples,
        seed=BOOTSTRAP_SEED,
    )


def _split_counts(traces: list[dict[str, Any]], split: str) -> int:
    return len({
        (str(row.get("sample_id", "")), str(row.get("checkpoint_id", "")), str(row.get("question", "")))
        for row in traces
        if row.get("policy") == "executable_safe_forget" and split in row.get("splits", [])
    })


def _summarize_branch(samples, rows: list[dict[str, Any]], status_field: str, k: int, random_seeds: Iterable[int], resamples: int) -> dict[str, Any]:
    cert_rows = certificate_rows_from_raw_image_rows(rows, status_field)
    cert_index = build_certificate_index(cert_rows)
    result = evaluate_worldmem_executable_gate(samples, cert_index, k=k, random_seeds=random_seeds)
    paired = {
        split: {
            f"{method} - {baseline}": _paired_delta(result["traces"], method, baseline, split, resamples)
            for method, baseline in POLICY_COMPARISONS
        }
        for split in ("impacted_hard_update", "certified_sample_hard_update")
    }
    return {
        "status_field": status_field,
        "certificate_rows": len(cert_rows),
        "coverage": result["coverage"],
        "policies": result["policies"],
        "split_metrics": result["split_metrics"],
        "paired_bootstrap": paired,
        "traces": result["traces"],
    }


def evaluate_raw_image_downstream_replay(
    samples,
    raw_rows: list[dict[str, Any]],
    k: int = 5,
    random_seeds: Iterable[int] = (20260730,),
    resamples: int = 5000,
) -> dict[str, Any]:
    branches = {
        name: _summarize_branch(samples, raw_rows, status_field, k, tuple(random_seeds), resamples)
        for name, status_field in REPLAY_BRANCHES.items()
    }
    image_vs_text = {
        policy: {
            split: _paired_delta_between_runs(
                branches["image"]["traces"],
                branches["text"]["traces"],
                policy,
                split,
                resamples,
            )
            for split in ("impacted_hard_update", "certified_sample_hard_update")
        }
        for policy in CROSS_BRANCH_POLICIES
    }
    shared_split_counts = {
        split: min(_split_counts(branches["text"]["traces"], split), _split_counts(branches["image"]["traces"], split))
        for split in ("impacted_hard_update", "certified_sample_hard_update")
    }
    return {
        "text": {key: value for key, value in branches["text"].items() if key != "traces"},
        "image": {key: value for key, value in branches["image"].items() if key != "traces"},
        "image_vs_text": image_vs_text,
        "shared_split_counts": shared_split_counts,
    }


def _render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# WorldMem Raw-Image Downstream Replay",
        "",
        "This offline replay rebuilds the WorldMem gate twice from the same cached raw-image validation rows: once with text-witness statuses and once with image-witness statuses. It copies only certificate identifiers and statuses, never witness text, branch answers, image paths, or route keys.",
    ]
    for branch in ("text", "image"):
        metrics = payload[branch]["split_metrics"]
        coverage = payload[branch]["coverage"]
        lines.extend([
            "",
            f"## {branch.title()} Status Replay",
            "",
            f"Certified witnesses: {int(coverage['num_certified_witnesses'])}; preserved witnesses: {int(coverage['num_preserved_witnesses'])}.",
            "",
            "| Split | Policy | n | Recall@5 | Avg witnesses |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for split in ("impacted_hard_update", "certified_sample_hard_update"):
            for policy in ("state_table_no_test", "executable_fail_only", "executable_safe_forget", "all_certified_witnesses"):
                row = metrics[policy][split]
                lines.append(f"| {split} | {policy} | {int(row['n'])} | {row['recall_at_k']:.4f} | {row['avg_witnesses']:.2f} |")
        lines.extend([
            "",
            "| Split | Comparison | n | Delta Recall@5 | 95% CI |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for split, comparisons in payload[branch]["paired_bootstrap"].items():
            for comparison, row in comparisons.items():
                lines.append(f"| {split} | {comparison} | {int(row['n'])} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |")
    lines.extend([
        "",
        "## Image vs. Text Status Replay",
        "",
        "| Policy | Split | n | Image - Text Delta Recall@5 | 95% CI |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for policy, split_rows in payload["image_vs_text"].items():
        for split, row in split_rows.items():
            lines.append(f"| {policy} | {split} | {int(row['n'])} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay WorldMem retrieval from cached raw-image certificate statuses.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--raw-image-traces", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730, 20260731, 20260732, 20260733, 20260734])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    args = parser.parse_args()

    rows = read_jsonl(args.raw_image_traces)
    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    payload = evaluate_raw_image_downstream_replay(samples, rows, k=args.k, random_seeds=tuple(args.random_seeds), resamples=args.resamples)
    payload["config"] = {
        "data_root": str(args.data_root),
        "raw_image_traces": str(args.raw_image_traces),
        "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
        "k": args.k,
        "random_seeds": args.random_seeds,
        "resamples": args.resamples,
        "bootstrap": {"unit": "question", "resamples": args.resamples, "seed": BOOTSTRAP_SEED},
        "num_samples": len(samples),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "metrics.json", payload)
    (args.out_dir / "report.md").write_text(_render_report(payload), encoding="utf-8")
    for branch_name, status_field in REPLAY_BRANCHES.items():
        cert_rows = certificate_rows_from_raw_image_rows(rows, status_field)
        _write_jsonl(args.out_dir / f"certificate_rows_{branch_name}.jsonl", cert_rows)

    summary = {
        "shared_split_counts": payload["shared_split_counts"],
        "text_safe_forget": payload["text"]["split_metrics"]["executable_safe_forget"]["impacted_hard_update"],
        "image_safe_forget": payload["image"]["split_metrics"]["executable_safe_forget"]["impacted_hard_update"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
