from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest

BOOTSTRAP_SEED = 13
DEFAULT_SPLIT = "impacted_hard_update"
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


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _probe_ordinal(row: dict[str, Any]) -> int:
    probe_id = str(row.get("probe_id", ""))
    match = re.search(r":(\d+):seed:", probe_id)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)", probe_id)
    return int(match.group(1)) if match else 0


def _row_sort_key(indexed_row: tuple[int, dict[str, Any]]) -> tuple[str, str, str, int, int, str, int]:
    original_index, row = indexed_row
    return (
        str(row.get("sample_id", "")),
        str(row.get("update_memory_id", "")),
        str(row.get("witness_memory_id", "")),
        int(row.get("generation_seed", 0) or 0),
        _probe_ordinal(row),
        str(row.get("probe_id", "")),
        original_index,
    )


def limit_probe_rows_per_witness(rows: list[dict[str, Any]], probe_limit: int) -> list[dict[str, Any]]:
    """Return the first K probe rows per candidate witness under a stable order.

    ``probe_limit <= 0`` means no cap. The cap is per (sample, retired witness)
    because the cost question is how many executable tests are spent before
    granting or denying deletion permission for each witness.
    """

    sorted_rows = [row for _idx, row in sorted(enumerate(rows), key=_row_sort_key)]
    if probe_limit <= 0:
        return sorted_rows
    counts: dict[tuple[str, str], int] = {}
    limited: list[dict[str, Any]] = []
    for row in sorted_rows:
        key = (str(row.get("sample_id", "")), str(row.get("witness_memory_id", "")))
        count = counts.get(key, 0)
        if count >= probe_limit:
            continue
        limited.append(row)
        counts[key] = count + 1
    return limited


def _score_by_question(traces: list[dict[str, Any]], policy: str, split: str) -> dict[tuple[str, str, str], float]:
    scores: dict[tuple[str, str, str], float] = {}
    for row in traces:
        if row.get("policy") != policy or split not in row.get("splits", []):
            continue
        scores[(str(row.get("sample_id", "")), str(row.get("checkpoint_id", "")), str(row.get("question", "")))] = float(row.get("metrics", {}).get("recall_at_k", 0.0))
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


def future_needed_deletion_by_policy(traces: list[dict[str, Any]], split: str = DEFAULT_SPLIT) -> dict[str, dict[str, float]]:
    """Compute future-needed witness deletion rates from gate traces.

    The downstream gold evidence is read only after a write-time policy has been
    constructed, so this is an audit metric rather than an input to any policy.
    Each witness is counted once per sample even if several future questions use it.
    """

    eligible_by_sample: dict[str, set[str]] = defaultdict(set)
    gold_by_sample: dict[str, set[str]] = defaultdict(set)
    selected_by_policy: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in traces:
        if split not in row.get("splits", []):
            continue
        sample_id = str(row.get("sample_id", ""))
        policy = str(row.get("policy", ""))
        if not sample_id or not policy:
            continue
        selected = {str(wid) for wid in row.get("selected_witness_ids", []) if str(wid)}
        selected_by_policy[policy][sample_id].update(selected)
        if policy == "all_certified_witnesses":
            eligible_by_sample[sample_id].update(selected)
            gold_by_sample[sample_id].update(str(wid) for wid in row.get("gold_memory_ids", []) if str(wid))

    future_needed_by_sample = {
        sample_id: set(gold_by_sample.get(sample_id, set())) & set(eligible)
        for sample_id, eligible in eligible_by_sample.items()
    }
    policies = sorted(selected_by_policy)
    summaries: dict[str, dict[str, float]] = {}
    for policy in policies:
        candidate_total = 0
        future_total = 0
        retained_total = 0
        retained_future = 0
        for sample_id in sorted(eligible_by_sample):
            eligible = set(eligible_by_sample.get(sample_id, set()))
            future_needed = set(future_needed_by_sample.get(sample_id, set()))
            selected = set(selected_by_policy.get(policy, {}).get(sample_id, set())) & eligible
            candidate_total += len(eligible)
            future_total += len(future_needed)
            retained_total += len(selected)
            retained_future += len(selected & future_needed)
        unsafe_deleted = future_total - retained_future
        summaries[policy] = {
            "n_samples": float(len(eligible_by_sample)),
            "candidate_witnesses": float(candidate_total),
            "future_needed_witnesses": float(future_total),
            "retained_candidate_witnesses": float(retained_total),
            "retained_future_needed_witnesses": float(retained_future),
            "unsafe_deleted_future_needed_witnesses": float(unsafe_deleted),
            "candidate_retention_rate": retained_total / max(1, candidate_total),
            "future_needed_retention_rate": retained_future / max(1, future_total),
            "unsafe_deletion_rate": unsafe_deleted / max(1, future_total),
        }
    return summaries


def evaluate_probe_limit(
    rows: list[dict[str, Any]],
    samples: list[Any],
    probe_limit: int,
    k: int,
    random_seeds: Iterable[int],
    probe_key_budget: int,
    resamples: int,
    split: str,
) -> dict[str, Any]:
    limited_rows = limit_probe_rows_per_witness(rows, probe_limit)
    result = evaluate_worldmem_executable_gate(
        samples,
        build_certificate_index(limited_rows),
        k=k,
        random_seeds=random_seeds,
        probe_key_budget=probe_key_budget,
    )
    paired = {
        split: {
            _comparison_label(method, baseline): _paired_delta(result["traces"], method, baseline, split, resamples)
            for method, baseline in DEFAULT_COMPARISONS
        }
    }
    return {
        "config": {
            "probe_limit": int(probe_limit),
            "input_probe_rows": float(len(rows)),
            "used_probe_rows": float(len(limited_rows)),
            "used_probe_fraction": len(limited_rows) / max(1, len(rows)),
            "k": int(k),
            "probe_key_budget": int(probe_key_budget),
            "random_seeds": list(random_seeds),
            "bootstrap": {"unit": "question", "resamples": int(resamples), "seed": BOOTSTRAP_SEED},
        },
        "coverage": result["coverage"],
        "policies": result["policies"],
        "split_metrics": result["split_metrics"],
        "future_needed_witnesses": future_needed_deletion_by_policy(result["traces"], split=split),
        "paired_bootstrap": paired,
    }


def _metric(payload: dict[str, Any], policy: str, split: str, key: str) -> float:
    return float(payload.get("split_metrics", {}).get(policy, {}).get(split, {}).get(key, 0.0))


def _delta(payload: dict[str, Any], split: str, method: str, baseline: str) -> dict[str, float]:
    return dict(payload.get("paired_bootstrap", {}).get(split, {}).get(_comparison_label(method, baseline), {}))


def _sort_probe_limit(value: int) -> tuple[int, int]:
    return (1, 0) if value <= 0 else (0, value)


def summarize_probe_budget_curve(metrics_paths: list[Path], split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    payloads = [json.loads(Path(path).read_text(encoding="utf-8")) for path in metrics_paths]
    payloads.sort(key=lambda payload: _sort_probe_limit(int(payload.get("config", {}).get("probe_limit", 0))))
    full_payload = next((payload for payload in payloads if int(payload.get("config", {}).get("probe_limit", 0)) <= 0), payloads[-1] if payloads else {})
    full_recall = _metric(full_payload, "executable_safe_forget", split, "recall_at_k")
    full_rows = float(full_payload.get("config", {}).get("used_probe_rows", 0.0)) or float(full_payload.get("config", {}).get("input_probe_rows", 0.0))
    curve: list[dict[str, float | int | str]] = []
    for payload in payloads:
        config = payload.get("config", {})
        limit = int(config.get("probe_limit", 0))
        safe_recall = _metric(payload, "executable_safe_forget", split, "recall_at_k")
        safe_vs_state = _delta(payload, split, "executable_safe_forget", "state_table_no_test")
        safe_vs_fail = _delta(payload, split, "executable_safe_forget", "executable_fail_only")
        future_needed = payload.get("future_needed_witnesses", {}) if isinstance(payload.get("future_needed_witnesses", {}), dict) else {}
        safe_future = future_needed.get("executable_safe_forget", {}) if isinstance(future_needed.get("executable_safe_forget", {}), dict) else {}
        fail_future = future_needed.get("executable_fail_only", {}) if isinstance(future_needed.get("executable_fail_only", {}), dict) else {}
        state_future = future_needed.get("state_table_no_test", {}) if isinstance(future_needed.get("state_table_no_test", {}), dict) else {}
        row = {
            "probe_limit": limit,
            "label": "all" if limit <= 0 else str(limit),
            "used_probe_rows": float(config.get("used_probe_rows", 0.0)),
            "input_probe_rows": float(config.get("input_probe_rows", 0.0)),
            "used_probe_fraction": float(config.get("used_probe_rows", 0.0)) / max(1.0, full_rows),
            "preserved_witnesses": float(payload.get("coverage", {}).get("num_preserved_witnesses", 0.0)),
            "certified_witnesses": float(payload.get("coverage", {}).get("num_certified_witnesses", 0.0)),
            "safe_forget_recall": safe_recall,
            "safe_forget_avg_witnesses": _metric(payload, "executable_safe_forget", split, "avg_witnesses"),
            "typed_route_recall": _metric(payload, "exec_typed_route_trigger", split, "recall_at_k"),
            "typed_route_avg_witnesses": _metric(payload, "exec_typed_route_trigger", split, "avg_witnesses"),
            "fail_only_recall": _metric(payload, "executable_fail_only", split, "recall_at_k"),
            "safe_forget_vs_state_delta": float(safe_vs_state.get("delta", 0.0)),
            "safe_forget_vs_state_ci_low": float(safe_vs_state.get("ci_low", 0.0)),
            "safe_forget_vs_state_ci_high": float(safe_vs_state.get("ci_high", 0.0)),
            "safe_forget_vs_fail_only_delta": float(safe_vs_fail.get("delta", 0.0)),
            "safe_forget_vs_fail_only_ci_low": float(safe_vs_fail.get("ci_low", 0.0)),
            "safe_forget_vs_fail_only_ci_high": float(safe_vs_fail.get("ci_high", 0.0)),
            "safe_forget_unsafe_deletion_rate": float(safe_future.get("unsafe_deletion_rate", 0.0)),
            "safe_forget_future_needed_retention_rate": float(safe_future.get("future_needed_retention_rate", 0.0)),
            "safe_forget_retained_future_needed_witnesses": float(safe_future.get("retained_future_needed_witnesses", 0.0)),
            "safe_forget_future_needed_witnesses": float(safe_future.get("future_needed_witnesses", 0.0)),
            "fail_only_unsafe_deletion_rate": float(fail_future.get("unsafe_deletion_rate", 0.0)),
            "state_unsafe_deletion_rate": float(state_future.get("unsafe_deletion_rate", 0.0)),
            "recall_fraction_of_full": safe_recall / max(1e-12, full_recall),
        }
        curve.append(row)
    return {"split": split, "full_probe_limit": int(full_payload.get("config", {}).get("probe_limit", 0) or 0), "curve": curve}


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# WorldMem Probe-Budget Curve",
        "",
        "This offline replay limits each candidate witness to the first K cached executable probes, then rebuilds the same certificate gate and impacted-question retrieval frontier.",
        "",
        "| Probe limit | Probe rows | Row fraction | Preserved witnesses | Unsafe deletion | SafeForget R@5 | Fraction of full R@5 | SafeForget vs fail-only | Typed route R@5 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.get("curve", []):
        lines.append(
            f"| {row.get('label')} | {row.get('used_probe_rows', 0.0):.0f} | {row.get('used_probe_fraction', 0.0):.3f} | "
            f"{row.get('preserved_witnesses', 0.0):.0f} | {row.get('safe_forget_unsafe_deletion_rate', 0.0):.3f} | {row.get('safe_forget_recall', 0.0):.4f} | "
            f"{row.get('recall_fraction_of_full', 0.0):.3f} | {row.get('safe_forget_vs_fail_only_delta', 0.0):+.4f} | "
            f"{row.get('typed_route_recall', 0.0):.4f} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", summary)
    (out_dir / "report.md").write_text(render_report(summary), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay WorldMem certificate gates under a per-witness probe budget curve.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--certificate-traces", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    parser.add_argument("--probe-limits", nargs="+", type=int, default=[1, 2, 3, 0], help="Per-witness probe caps; 0 means all cached probes.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--probe-key-budget", type=int, default=0)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730, 20260731, 20260732, 20260733, 20260734])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)

    rows = read_jsonl(args.certificate_traces)
    samples = load_worldmem_samples(args.data_root, small_only=bool(args.small_only))
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )

    metric_paths: list[Path] = []
    for probe_limit in args.probe_limits:
        payload = evaluate_probe_limit(
            rows,
            samples,
            probe_limit=int(probe_limit),
            k=args.k,
            random_seeds=args.random_seeds,
            probe_key_budget=args.probe_key_budget,
            resamples=args.resamples,
            split=args.split,
        )
        limit_dir = args.out_dir / ("all" if int(probe_limit) <= 0 else f"k{int(probe_limit)}")
        write_json(limit_dir / "metrics.json", payload)
        metric_paths.append(limit_dir / "metrics.json")

    summary = summarize_probe_budget_curve(metric_paths, split=args.split)
    write_outputs(summary, args.out_dir)
    print(json.dumps({"split": args.split, "curve": summary["curve"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
