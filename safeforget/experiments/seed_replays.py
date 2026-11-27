from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest


BOOTSTRAP_SEED = 13
DEFAULT_POLICIES = (
    "state_table_no_test",
    "executable_fail_only",
    "executable_safe_forget",
    "exec_typed_route_trigger",
    "all_certified_witnesses",
)
DEFAULT_COMPARISONS = (
    ("executable_safe_forget", "state_table_no_test"),
    ("executable_safe_forget", "executable_fail_only"),
    ("exec_typed_route_trigger", "state_table_no_test"),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def group_rows_by_seed(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if "generation_seed" not in row:
            continue
        seed = int(row["generation_seed"])
        grouped.setdefault(seed, []).append(row)
    return dict(sorted(grouped.items()))


def mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(values) / len(values)
    if len(values) == 1:
        std = 0.0
    else:
        std = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
    return {"mean": mean, "std": std, "min": min(values), "max": max(values)}


def _score_by_question(traces: list[dict[str, Any]], policy: str, split: str) -> dict[tuple[str, str, str], float]:
    scores: dict[tuple[str, str, str], float] = {}
    for row in traces:
        if row.get("policy") != policy or split not in row.get("splits", []):
            continue
        scores[(row["sample_id"], row["checkpoint_id"], row["question"])] = float(row["metrics"]["recall_at_k"])
    return scores


def _paired_delta(
    traces: list[dict[str, Any]],
    method: str,
    baseline: str,
    split: str,
    n_resamples: int,
) -> dict[str, float]:
    method_scores = _score_by_question(traces, method, split)
    baseline_scores = _score_by_question(traces, baseline, split)
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=n_resamples,
        seed=BOOTSTRAP_SEED,
    )


def _comparison_label(method: str, baseline: str) -> str:
    return f"{method} - {baseline}"


def evaluate_seed(
    rows: list[dict[str, Any]],
    samples: list[Any],
    k: int,
    random_seeds: list[int],
    probe_key_budget: int,
    resamples: int,
    split: str,
) -> dict[str, Any]:
    result = evaluate_worldmem_executable_gate(
        samples,
        build_certificate_index(rows),
        k=k,
        random_seeds=random_seeds,
        probe_key_budget=probe_key_budget,
    )
    traces = result["traces"]
    paired = {
        split: {
            _comparison_label(method, baseline): _paired_delta(traces, method, baseline, split, resamples)
            for method, baseline in DEFAULT_COMPARISONS
        }
    }
    return {
        "coverage": result["coverage"],
        "split_metrics": result["split_metrics"],
        "paired_bootstrap": paired,
    }


def summarize_seed_metrics(per_seed: dict[int, dict[str, Any]], split: str = "impacted_hard_update") -> dict[str, Any]:
    seeds = sorted(per_seed)
    policy_summary: dict[str, dict[str, dict[str, float]]] = {}
    for policy in DEFAULT_POLICIES:
        rows = [
            per_seed[seed].get("split_metrics", {}).get(policy, {}).get(split, {})
            for seed in seeds
        ]
        policy_summary[policy] = {
            "recall_at_k": mean_std([float(row.get("recall_at_k", 0.0)) for row in rows]),
            "avg_witnesses": mean_std([float(row.get("avg_witnesses", 0.0)) for row in rows]),
        }

    delta_summary: dict[str, dict[str, Any]] = {}
    for method, baseline in DEFAULT_COMPARISONS:
        label = _comparison_label(method, baseline)
        rows = [
            per_seed[seed].get("paired_bootstrap", {}).get(split, {}).get(label, {})
            for seed in seeds
        ]
        delta_summary[label] = {
            "delta": mean_std([float(row.get("delta", 0.0)) for row in rows]),
            "ci_low": mean_std([float(row.get("ci_low", 0.0)) for row in rows]),
            "ci_high": mean_std([float(row.get("ci_high", 0.0)) for row in rows]),
            "n": mean_std([float(row.get("n", 0.0)) for row in rows]),
            "positive_ci_low_count": sum(1 for row in rows if float(row.get("ci_low", 0.0)) > 0.0),
        }

    coverage = {
        "num_certified_samples": mean_std([float(per_seed[seed].get("coverage", {}).get("num_certified_samples", 0.0)) for seed in seeds]),
        "num_certified_witnesses": mean_std([float(per_seed[seed].get("coverage", {}).get("num_certified_witnesses", 0.0)) for seed in seeds]),
        "num_preserved_witnesses": mean_std([float(per_seed[seed].get("coverage", {}).get("num_preserved_witnesses", 0.0)) for seed in seeds]),
        "preserved_witness_rate": mean_std([float(per_seed[seed].get("coverage", {}).get("preserved_witness_rate", 0.0)) for seed in seeds]),
    }
    return {
        "num_seeds": len(seeds),
        "seeds": seeds,
        "split": split,
        "policies": policy_summary,
        "deltas": delta_summary,
        "coverage": coverage,
    }


def render_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# WorldMem Probe-Seed Robustness",
        "",
        f"Seeds: {', '.join(str(seed) for seed in summary.get('seeds', []))}.",
        "",
        "## Delta Summary",
        "",
        "| Comparison | Mean delta | Std | Min | Max | Positive seeds |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for comparison, row in summary.get("deltas", {}).items():
        delta = row.get("delta", {})
        lines.append(
            f"| {comparison} | {float(delta.get('mean', 0.0)):+.4f} | {float(delta.get('std', 0.0)):.4f} | "
            f"{float(delta.get('min', 0.0)):+.4f} | {float(delta.get('max', 0.0)):+.4f} | {int(row.get('positive_ci_low_count', 0))}/{int(summary.get('num_seeds', 0))} |"
        )
    lines.extend([
        "",
        "## Policy Summary",
        "",
        "| Policy | Mean Recall@5 | Std | Mean active witnesses |",
        "| --- | ---: | ---: | ---: |",
    ])
    for policy, row in summary.get("policies", {}).items():
        recall = row.get("recall_at_k", {})
        witnesses = row.get("avg_witnesses", {})
        lines.append(
            f"| {policy} | {float(recall.get('mean', 0.0)):.4f} | {float(recall.get('std', 0.0)):.4f} | {float(witnesses.get('mean', 0.0)):.4f} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", payload)
    (out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate WorldMem SafeForget robustness across cached probe-generation seeds.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--certificate-traces", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--probe-key-budget", type=int, default=0)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730, 20260731, 20260732, 20260733, 20260734])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--split", default="impacted_hard_update")
    args = parser.parse_args()

    rows = read_jsonl(args.certificate_traces)
    grouped = group_rows_by_seed(rows)
    samples = load_worldmem_samples(args.data_root, small_only=bool(args.small_only))
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    per_seed = {
        seed: evaluate_seed(
            seed_rows,
            samples,
            k=args.k,
            random_seeds=args.random_seeds,
            probe_key_budget=args.probe_key_budget,
            resamples=args.resamples,
            split=args.split,
        )
        for seed, seed_rows in grouped.items()
    }
    payload = {
        "config": {
            "data_root": str(args.data_root),
            "certificate_traces": str(args.certificate_traces),
            "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
            "small_only": bool(args.small_only),
            "include_domain": list(args.include_domain),
            "include_family": list(args.include_family),
            "include_dataset": list(args.include_dataset),
            "k": args.k,
            "probe_key_budget": args.probe_key_budget,
            "random_seeds": args.random_seeds,
            "resamples": args.resamples,
            "bootstrap": {"unit": "question", "resamples": args.resamples, "seed": BOOTSTRAP_SEED},
        },
        "summary": summarize_seed_metrics(per_seed, split=args.split),
        "per_seed": {str(seed): metrics for seed, metrics in per_seed.items()},
    }
    write_outputs(payload, args.out_dir)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
