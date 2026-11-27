from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest


BOOTSTRAP_SEED = 13


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_value_scores(path: Path | None) -> dict[tuple[str, str], float]:
    if path is None or not path.exists():
        return {}
    if path.suffix == ".jsonl":
        rows = _read_jsonl(path)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("scores", []) if isinstance(payload, dict) else []
    scores: dict[tuple[str, str], float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        sample_id = str(row.get("sample_id", ""))
        witness_id = str(row.get("witness_memory_id", ""))
        if sample_id and witness_id:
            scores[(sample_id, witness_id)] = float(row.get("score", 0.0) or 0.0)
    return scores


def _policy_label(policy: str) -> str:
    if policy == "same_count_transition_verifier":
        return "witness_visible_transition_upper"
    if policy == "value_score_budget_080":
        return "value_score_budget_0.8x"
    if policy == "value_score_budget_120":
        return "value_score_budget_1.2x"
    return policy


def _comparison_label(method: str, baseline: str) -> str:
    return f"{_policy_label(method)} - {_policy_label(baseline)}"


def _score_by_question(traces: list[dict[str, Any]], policy: str, split: str) -> dict[tuple[str, str, str], float]:
    scores: dict[tuple[str, str, str], float] = {}
    for row in traces:
        if row["policy"] != policy or split not in row.get("splits", []):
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


def _table(metrics: dict[str, dict[str, dict[str, float]]], split: str, policies: list[str]) -> list[str]:
    lines = [
        f"### {split}",
        "",
        "| Policy | n | Recall@5 | NDCG@5 | Hit@5 | MRR | Avg Candidates | Avg Witnesses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy in policies:
        row = metrics[policy][split]
        lines.append(
            f"| {_policy_label(policy)} | {int(row['n'])} | {row['recall_at_k']:.4f} | {row['ndcg_at_k']:.4f} | {row['hit_at_k']:.4f} | {row['mrr']:.4f} | {row['avg_candidates']:.1f} | {row['avg_witnesses']:.1f} |"
        )
    return lines


def _aggregate_trace_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "n": 0.0,
            "hit_at_k": 0.0,
            "recall_at_k": 0.0,
            "precision_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "avg_candidates": 0.0,
            "avg_witnesses": 0.0,
            "avg_selected_witnesses": 0.0,
        }
    metric_keys = ("hit_at_k", "recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")
    return {
        "n": float(len(rows)),
        **{key: sum(float(row["metrics"][key]) for row in rows) / len(rows) for key in metric_keys},
        "avg_candidates": sum(float(row.get("candidate_count", 0)) for row in rows) / len(rows),
        "avg_witnesses": sum(float(row.get("active_witness_count", 0)) for row in rows) / len(rows),
        "avg_selected_witnesses": sum(float(len(row.get("selected_witness_ids", []))) for row in rows) / len(rows),
    }


def _slice_metrics(traces: list[dict[str, Any]], policies: list[str], split: str) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    grouped: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        dimension: {} for dimension in ("dataset", "family", "question_type")
    }
    for row in traces:
        if split not in row.get("splits", []):
            continue
        policy = str(row.get("policy", ""))
        if policy not in policies:
            continue
        for dimension in grouped:
            value = str(row.get(dimension, ""))
            if not value:
                continue
            grouped[dimension].setdefault(value, {}).setdefault(policy, []).append(row)

    payload: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for dimension, value_map in grouped.items():
        payload[dimension] = {}
        for value in sorted(value_map):
            payload[dimension][value] = {
                policy: _aggregate_trace_rows(value_map[value].get(policy, []))
                for policy in policies
            }
    return payload


def _cost_summary(traces: list[dict[str, Any]], policies: list[str], split: str) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {policy: [] for policy in policies}
    for row in traces:
        if split in row.get("splits", []):
            policy = str(row.get("policy", ""))
            if policy in grouped:
                grouped[policy].append(row)
    return {policy: _aggregate_trace_rows(rows) for policy, rows in grouped.items()}


def _paired_delta_for_keys(
    traces: list[dict[str, Any]],
    method: str,
    baseline: str,
    split: str,
    n_resamples: int,
    dimension: str | None = None,
    value: str | None = None,
) -> dict[str, float]:
    method_scores: dict[tuple[str, str, str], float] = {}
    baseline_scores: dict[tuple[str, str, str], float] = {}
    for row in traces:
        if split not in row.get("splits", []):
            continue
        if dimension is not None and str(row.get(dimension, "")) != value:
            continue
        policy = row.get("policy")
        if policy != method and policy != baseline:
            continue
        key = (row["sample_id"], row["checkpoint_id"], row["question"])
        score = float(row["metrics"]["recall_at_k"])
        if policy == method:
            method_scores[key] = score
        else:
            baseline_scores[key] = score
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=n_resamples,
        seed=BOOTSTRAP_SEED,
    )


def _paired_by_slice(
    traces: list[dict[str, Any]],
    comparisons: list[tuple[str, str]],
    split: str,
    n_resamples: int,
    min_n: int = 30,
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    payload: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for dimension in ("dataset", "question_type"):
        payload[dimension] = {}
        values = sorted({str(row.get(dimension, "")) for row in traces if split in row.get("splits", []) and str(row.get(dimension, ""))})
        for value in values:
            any_rows = [row for row in traces if split in row.get("splits", []) and str(row.get(dimension, "")) == value and row.get("policy") == comparisons[0][0]]
            if len(any_rows) < min_n:
                continue
            payload[dimension][value] = {
                _comparison_label(method, baseline): _paired_delta_for_keys(traces, method, baseline, split, n_resamples, dimension, value)
                for method, baseline in comparisons
            }
    return payload


def _render_cost_rows(cost_summary: dict[str, dict[str, float]], policies: list[str]) -> list[str]:
    lines = [
        "",
        "## Cost Frontier",
        "",
        "| Policy | n | Recall@5 | Avg Candidates | Avg Witnesses | Avg Selected Witnesses |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy in policies:
        row = cost_summary.get(policy, {})
        if not row:
            continue
        lines.append(
            f"| {_policy_label(policy)} | {int(row['n'])} | {row['recall_at_k']:.4f} | {row['avg_candidates']:.1f} | {row['avg_witnesses']:.2f} | {row['avg_selected_witnesses']:.2f} |"
        )
    return lines


def _render_slice_rows(slice_metrics: dict[str, Any], split: str, policies: list[str], min_n: int = 10) -> list[str]:
    lines = [
        "",
        f"## Slice Metrics ({split})",
        "",
        "| Dimension | Slice | Policy | n | Recall@5 | Avg Witnesses |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for dimension in ("dataset", "question_type"):
        for value, policy_rows in slice_metrics.get(dimension, {}).items():
            for policy in policies:
                row = policy_rows.get(policy)
                if row is None or row.get("n", 0.0) < min_n:
                    continue
                lines.append(
                    f"| {dimension} | {value} | {_policy_label(policy)} | {int(row['n'])} | {row['recall_at_k']:.4f} | {row['avg_witnesses']:.2f} |"
                )
    return lines


def _render_report(payload: dict[str, Any]) -> str:
    metrics = payload["split_metrics"]
    policies = payload["policies"]
    coverage = payload["coverage"]
    lines = [
        "# WorldMem Executable SafeForget Gate",
        "",
        "This run evaluates downstream evidence retrieval after applying executable forgetting certificates. The gate preserves a retired witness only when at least one sanitized probe is FAIL or UNCERTIFIED under dual execution; PASS-only witnesses are treated as safely forgettable.",
        "",
        "## Coverage",
        "",
        f"Certified samples: {int(coverage['num_certified_samples'])}/{int(coverage['num_samples'])}.",
        f"Certified witnesses: {int(coverage['num_certified_witnesses'])}; preserved witnesses: {int(coverage['num_preserved_witnesses'])} ({coverage['preserved_witness_rate']:.3f}).",
        f"Impacted hard-update questions: {int(coverage['num_impacted_hard_update_questions'])}/{int(coverage['num_hard_update_questions'])} ({coverage['impacted_hard_update_question_rate']:.3f}).",
        "",
        "## Metrics",
        "",
        *_table(metrics, "impacted_hard_update", policies),
        "",
        *_table(metrics, "certified_sample_hard_update", policies),
        *_render_cost_rows(payload.get("cost_summary", {}).get("impacted_hard_update", {}), policies),
        *_render_slice_rows(payload.get("slice_metrics", {}).get("impacted_hard_update", {}), "impacted_hard_update", policies),
        "",
        "## Paired Bootstrap",
        "",
        "| Split | Comparison | n | Delta Recall@5 | 95% CI |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for split, comparisons in payload["paired_bootstrap"].items():
        for comparison, row in comparisons.items():
            lines.append(
                f"| {split} | {comparison} | {int(row['n'])} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |"
            )
    lines.extend(
        [
            "",
            "## Leakage Boundary",
            "",
            "Query-time retrieval uses only sanitized probe keys and aggregate execution status. Raw witness text, old answer values, raw generated questions, and raw LLM answers remain in the offline audit artifact and are not used by the downstream gate.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate downstream WorldMem retrieval with executable SafeForget certificate gates.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--certificate-traces", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--probe-key-budget", type=int, default=0, help="Optional cap for query-time probe-key trigger witnesses; 0 means uncapped.")
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730, 20260731, 20260732, 20260733, 20260734])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--value-score-metrics", type=Path, default=None, help="Optional write-time witness value scores for the same-count value-score baseline.")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    args = parser.parse_args()

    cert_rows = _read_jsonl(args.certificate_traces)
    cert_index = build_certificate_index(cert_rows)
    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    value_scores = _load_value_scores(args.value_score_metrics)
    result = evaluate_worldmem_executable_gate(
        samples,
        cert_index,
        k=args.k,
        random_seeds=args.random_seeds,
        probe_key_budget=args.probe_key_budget,
        value_scores=value_scores or None,
    )

    comparisons = [
        ("executable_safe_forget", "state_table_no_test"),
        ("executable_safe_forget", "executable_fail_only"),
        ("exec_typed_route_trigger", "state_table_no_test"),
        ("exec_typed_route_trigger", "same_count_recent"),
        ("exec_typed_route_trigger", "same_count_static_loss"),
        ("exec_typed_route_trigger", "same_count_transition_summary"),
        ("exec_typed_route_trigger", "same_count_transition_verifier"),
        ("exec_probe_key_trigger", "state_table_no_test"),
        ("exec_probe_key_trigger", "same_count_static_loss"),
        ("executable_safe_forget", "same_count_transition_summary"),
        ("all_certified_witnesses", "executable_safe_forget"),
    ]
    if value_scores:
        comparisons.append(("executable_safe_forget", "value_score_budget_080"))
        comparisons.append(("executable_safe_forget", "same_count_value_score"))
        comparisons.append(("executable_safe_forget", "value_score_budget_120"))
    for seed in args.random_seeds:
        comparisons.append(("executable_safe_forget", f"same_count_random_seed{seed}"))

    paired = {}
    for split in ("impacted_hard_update", "certified_sample_hard_update"):
        paired[split] = {
            _comparison_label(method, baseline): _paired_delta(result["traces"], method, baseline, split, args.resamples)
            for method, baseline in comparisons
        }

    payload = {
        "config": {
            "data_root": str(args.data_root),
            "certificate_traces": str(args.certificate_traces),
            "small_only": bool(args.small_only),
            "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
            "value_score_metrics": str(args.value_score_metrics) if args.value_score_metrics else "",
            "include_domain": list(args.include_domain),
            "include_family": list(args.include_family),
            "include_dataset": list(args.include_dataset),
            "k": args.k,
            "probe_key_budget": args.probe_key_budget,
            "random_seeds": args.random_seeds,
            "resamples": args.resamples,
            "bootstrap": {"unit": "question", "resamples": args.resamples, "seed": BOOTSTRAP_SEED},
            "num_samples": len(samples),
        },
        "coverage": result["coverage"],
        "policies": result["policies"],
        "split_metrics": result["split_metrics"],
        "slice_metrics": {
            split: _slice_metrics(result["traces"], result["policies"], split)
            for split in ("impacted_hard_update", "certified_sample_hard_update")
        },
        "cost_summary": {
            split: _cost_summary(result["traces"], result["policies"], split)
            for split in ("impacted_hard_update", "certified_sample_hard_update")
        },
        "paired_bootstrap": paired,
        "paired_bootstrap_by_slice": {
            split: _paired_by_slice(
                result["traces"],
                [
                    ("executable_safe_forget", "state_table_no_test"),
                    ("executable_safe_forget", "executable_fail_only"),
                    ("exec_typed_route_trigger", "same_count_transition_summary"),
                ],
                split,
                args.resamples,
            )
            for split in ("impacted_hard_update", "certified_sample_hard_update")
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.out_dir / "metrics.json", payload)
    _write_json(args.out_dir / "paired_bootstrap.json", paired)
    _write_jsonl(args.out_dir / "traces.jsonl", result["traces"])
    (args.out_dir / "report.md").write_text(_render_report(payload), encoding="utf-8")

    print(json.dumps({"coverage": result["coverage"], "impacted_hard_update": result["split_metrics"]["executable_safe_forget"]["impacted_hard_update"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
