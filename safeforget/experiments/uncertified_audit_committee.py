from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest

MODEL_LABELS = ("SEMANTIC_RISK", "PROBE_OR_CONTEXT_BAD")
ALL_LABELS = ("SEMANTIC_RISK", "PROBE_OR_CONTEXT_BAD", "PROTOCOL_BOUNDARY")
BOOTSTRAP_SEED = 17


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def dedupe_key(row: dict[str, Any]) -> str:
    payload = {
        "sample_id": str(row.get("sample_id", "")),
        "update_memory_id": str(row.get("update_memory_id", "")),
        "witness_memory_id": str(row.get("witness_memory_id", "")),
        "question": str(row.get("sanitized_question") or row.get("query_time_key") or row.get("probe_id") or ""),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def row_id(row: dict[str, Any]) -> str:
    return hashlib.sha1(dedupe_key(row).encode("utf-8")).hexdigest()[:16]


def normalize_label(value: object) -> str:
    label = str(value or "").strip().replace("-", "_").upper()
    return label if label in ALL_LABELS else ""


def majority_label(labels: list[str]) -> str:
    counts = Counter(label for label in labels if label)
    if not counts:
        return "TIE"
    top = max(counts.values())
    winners = sorted(label for label, count in counts.items() if count == top)
    return winners[0] if len(winners) == 1 else "TIE"


def model_label(decisions: list[dict[str, Any]]) -> str:
    return majority_label([normalize_label(row.get("retention_label")) for row in decisions])


def _cohen_kappa(a: list[str], b: list[str], labels: tuple[str, ...] = MODEL_LABELS) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x in labels and y in labels]
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(1 for x, y in pairs if x == y) / n
    counts_a = Counter(x for x, _ in pairs)
    counts_b = Counter(y for _, y in pairs)
    expected = sum((counts_a[label] / n) * (counts_b[label] / n) for label in labels)
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0
    return (observed - expected) / (1.0 - expected)


def _wilson(successes: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    phat = successes / n
    denom = 1.0 + z * z / n
    center = phat + z * z / (2.0 * n)
    margin = z * ((phat * (1.0 - phat) + z * z / (4.0 * n)) / n) ** 0.5
    return [(center - margin) / denom, (center + margin) / denom]


def _model_votes_by_row(decisions: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    by_row_model: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for decision in decisions:
        rid = str(decision.get("row_id", ""))
        model = str(decision.get("model", ""))
        if not rid or not model:
            continue
        by_row_model[rid][model].append(decision)
    out: dict[str, dict[str, str]] = {}
    for rid, by_model in by_row_model.items():
        out[rid] = {model: model_label(rows) for model, rows in sorted(by_model.items())}
    return out


def summarize_committee(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    votes_by_row = _model_votes_by_row(decisions)
    committee_labels: dict[str, str] = {}
    majority_counts: Counter[str] = Counter()
    for rid, model_votes in sorted(votes_by_row.items()):
        label = majority_label(list(model_votes.values()))
        committee_labels[rid] = label
        majority_counts[label] += 1

    model_judged = [rid for rid, label in committee_labels.items() if label in MODEL_LABELS]
    semantic_rows = sum(1 for rid in model_judged if committee_labels[rid] == "SEMANTIC_RISK")
    probe_bad_rows = sum(1 for rid in model_judged if committee_labels[rid] == "PROBE_OR_CONTEXT_BAD")
    protocol_rows = sum(1 for label in committee_labels.values() if label == "PROTOCOL_BOUNDARY")
    ci = _wilson(semantic_rows, len(model_judged))

    models = sorted({model for votes in votes_by_row.values() for model in votes})
    pairwise: dict[str, float] = {}
    for i, left in enumerate(models):
        for right in models[i + 1:]:
            a: list[str] = []
            b: list[str] = []
            for votes in votes_by_row.values():
                if left in votes and right in votes:
                    a.append(votes[left])
                    b.append(votes[right])
            kappa = _cohen_kappa(a, b)
            if kappa is not None:
                pairwise[f"{left}__{right}"] = kappa
    mean_kappa = sum(pairwise.values()) / len(pairwise) if pairwise else None

    return {
        "num_rows": len(committee_labels),
        "num_model_judged_rows": len(model_judged),
        "num_protocol_boundary_rows": protocol_rows,
        "semantic_risk_rows": semantic_rows,
        "probe_or_context_bad_rows": probe_bad_rows,
        "semantic_risk_rate": semantic_rows / len(model_judged) if model_judged else 0.0,
        "semantic_risk_rate_wilson_ci": ci,
        "majority_label_counts": dict(sorted(majority_counts.items())),
        "models": models,
        "pairwise_cohen_kappa": dict(sorted(pairwise.items())),
        "mean_pairwise_cohen_kappa": mean_kappa,
        "committee_labels": committee_labels,
    }


def rewrite_uncertified_rows_by_committee(rows: list[dict[str, Any]], committee_labels: dict[str, str]) -> list[dict[str, Any]]:
    rewritten: list[dict[str, Any]] = []
    for row in rows:
        next_row = dict(row)
        if str(next_row.get("status", "")).upper() == "UNCERTIFIED":
            label = committee_labels.get(row_id(next_row), "")
            if label != "SEMANTIC_RISK":
                next_row["status"] = "PASS"
                next_row["committee_original_status"] = "UNCERTIFIED"
                next_row["committee_removed_label"] = label or "UNLABELED"
            else:
                next_row["committee_retained_label"] = label
        rewritten.append(next_row)
    return rewritten


def _score_by_question(traces: list[dict[str, Any]], policy: str, split: str) -> dict[tuple[str, str, str], float]:
    scores: dict[tuple[str, str, str], float] = {}
    for row in traces:
        if row.get("policy") != policy or split not in row.get("splits", []):
            continue
        scores[(row["sample_id"], row["checkpoint_id"], row["question"])] = float(row["metrics"]["recall_at_k"])
    return scores


def _paired_delta(traces: list[dict[str, Any]], method: str, baseline: str, split: str, resamples: int) -> dict[str, float]:
    method_scores = _score_by_question(traces, method, split)
    baseline_scores = _score_by_question(traces, baseline, split)
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=resamples,
        seed=BOOTSTRAP_SEED,
    )


def _split_row(traces: list[dict[str, Any]], policy: str, split: str) -> dict[str, float]:
    rows = [row for row in traces if row.get("policy") == policy and split in row.get("splits", [])]
    if not rows:
        return {"n": 0.0, "recall_at_k": 0.0, "avg_witnesses": 0.0}
    return {
        "n": float(len(rows)),
        "recall_at_k": sum(float(row["metrics"]["recall_at_k"]) for row in rows) / len(rows),
        "avg_witnesses": sum(float(row.get("active_witness_count", 0)) for row in rows) / len(rows),
    }


def _evaluate_committee_policy(args: argparse.Namespace, committee_labels: dict[str, str]) -> dict[str, Any]:
    if not args.data_root or not args.certificate_traces:
        return {}
    cert_rows = read_jsonl(args.certificate_traces)
    rewritten = rewrite_uncertified_rows_by_committee(cert_rows, committee_labels)
    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    result = evaluate_worldmem_executable_gate(
        samples,
        build_certificate_index(rewritten),
        k=args.k,
        random_seeds=args.random_seeds,
        probe_key_budget=args.probe_key_budget,
    )
    traces = result["traces"]
    split = "impacted_hard_update"
    return {
        "coverage": result.get("coverage", {}),
        "rewritten_uncertified_rows": sum(1 for row in rewritten if row.get("committee_original_status") == "UNCERTIFIED"),
        "retained_semantic_uncertified_rows": sum(1 for row in rewritten if row.get("committee_retained_label") == "SEMANTIC_RISK"),
        "impacted_hard_update": _split_row(traces, "executable_safe_forget", split),
        "safe_vs_state_impacted_delta": _paired_delta(traces, "executable_safe_forget", "state_table_no_test", split, args.resamples),
        "safe_vs_fail_only_impacted_delta": _paired_delta(traces, "executable_safe_forget", "executable_fail_only", split, args.resamples),
    }


def _load_decisions_from_audit_dir(path: Path) -> list[dict[str, Any]]:
    decisions_path = path / "audit_decisions.jsonl"
    return read_jsonl(decisions_path)


def render_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# WorldMem UNCERTIFIED Cross-Model Committee",
        "",
        "Each model contributes at most one row-level vote. Multiple prompt variants from the same model are collapsed before cross-model majority voting.",
        "",
        "## Summary",
        "",
        f"- Models: {', '.join(summary.get('models', []))}",
        f"- Committee rows: {summary['num_rows']}",
        f"- Model-judged rows: {summary['num_model_judged_rows']}",
        f"- Semantic-risk majority rows: {summary['semantic_risk_rows']}",
        f"- Semantic-risk rate: {summary['semantic_risk_rate']:.4f}",
    ]
    if summary.get("mean_pairwise_cohen_kappa") is not None:
        lines.append(f"- Mean pairwise Cohen kappa: {summary['mean_pairwise_cohen_kappa']:.4f}")
    policy = payload.get("committee_policy", {})
    if policy:
        impacted = policy.get("impacted_hard_update", {})
        delta = policy.get("safe_vs_fail_only_impacted_delta", {})
        lines.extend([
            "",
            "## Committee-Confirmed Policy",
            "",
            f"- Recall@5: {float(impacted.get('recall_at_k', 0.0)):.4f}",
            f"- Active witnesses: {float(impacted.get('avg_witnesses', 0.0)):.4f}",
            f"- Delta vs fail-only: {float(delta.get('delta', 0.0)):+.4f}",
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize a cross-model UNCERTIFIED semantic-risk committee and optional gate replay.")
    parser.add_argument("--audit-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--certificate-traces", type=Path, default=None)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--probe-key-budget", type=int, default=0)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    args = parser.parse_args()

    decisions: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    for audit_dir in args.audit_dirs:
        rows = _load_decisions_from_audit_dir(audit_dir)
        decisions.extend(rows)
        metrics_path = audit_dir / "metrics.json"
        model = audit_dir.name
        if metrics_path.exists():
            model = str(read_json(metrics_path).get("config", {}).get("model", model))
        sources[model] = str(audit_dir)

    summary = summarize_committee(decisions)
    policy = _evaluate_committee_policy(args, summary["committee_labels"])
    labels = [{"row_id": rid, "committee_label": label} for rid, label in sorted(summary["committee_labels"].items())]
    summary_public = {key: value for key, value in summary.items() if key != "committee_labels"}
    payload = {
        "config": {
            "audit_dirs": [str(path) for path in args.audit_dirs],
            "data_root": str(args.data_root) if args.data_root else "",
            "certificate_traces": str(args.certificate_traces) if args.certificate_traces else "",
            "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
            "k": args.k,
            "random_seeds": args.random_seeds,
            "resamples": args.resamples,
            "bootstrap": {"unit": "question", "resamples": args.resamples, "seed": BOOTSTRAP_SEED},
        },
        "sources": sources,
        "summary": summary_public,
        "committee_labels": labels,
        "committee_policy": policy,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "metrics.json", payload)
    write_jsonl(args.out_dir / "committee_labels.jsonl", labels)
    (args.out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"summary": summary_public, "committee_policy": policy}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
