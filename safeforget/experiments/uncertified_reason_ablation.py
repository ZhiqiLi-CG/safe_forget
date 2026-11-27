from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest
from safeforget.uncertified import classify_uncertified_reason


BOOTSTRAP_SEED = 13

REASON_LABELS = {
    "unanswerable_witness": "unanswerable witness",
    "unsafe_key": "unsafe route metadata",
    "malformed_or_no_valid_probe": "malformed/no-valid probe",
    "other_valid": "other valid uncertain",
    "other_valid_uncertified": "other valid uncertain",
}


def _reason_label(reason: object) -> str:
    key = str(reason)
    return REASON_LABELS.get(key, _tex_escape(key))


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


def reason_inventory(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    reason_rows: Counter[str] = Counter()
    by_witness: dict[tuple[str, str], dict[str, Counter[str]]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id", ""))
        witness_id = str(row.get("witness_memory_id", ""))
        if not sample_id or not witness_id:
            continue
        status = str(row.get("status", "PENDING")).upper()
        entry = by_witness.setdefault((sample_id, witness_id), {"statuses": Counter(), "reasons": Counter()})
        entry["statuses"][status] += 1
        if status == "UNCERTIFIED":
            reason = classify_uncertified_reason(row)
            reason_rows[reason] += 1
            entry["reasons"][reason] += 1

    witness_reasons: Counter[str] = Counter()
    for entry in by_witness.values():
        statuses = entry["statuses"]
        if statuses["FAIL"] > 0 or statuses["UNCERTIFIED"] <= 0:
            continue
        active_reasons = [reason for reason, count in entry["reasons"].items() if count > 0]
        if len(active_reasons) == 1:
            witness_reasons[active_reasons[0]] += 1
        elif active_reasons:
            witness_reasons["mixed_uncertified_reasons"] += 1
    return {
        "rows": dict(sorted(reason_rows.items())),
        "uncertified_only_witnesses": dict(sorted(witness_reasons.items())),
    }


def rewrite_uncertified_rows_for_reason(rows: list[dict[str, Any]], keep_reason: str) -> list[dict[str, Any]]:
    rewritten: list[dict[str, Any]] = []
    for row in rows:
        next_row = dict(row)
        status = str(next_row.get("status", "")).upper()
        if status == "UNCERTIFIED":
            reason = classify_uncertified_reason(next_row)
            if reason != keep_reason:
                next_row["status"] = "PASS"
                next_row["ablation_original_status"] = "UNCERTIFIED"
                next_row["ablation_removed_reason"] = reason
        rewritten.append(next_row)
    return rewritten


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


def _split_row(traces: list[dict[str, Any]], policy: str, split: str) -> dict[str, float]:
    return _aggregate_trace_rows(
        [row for row in traces if row.get("policy") == policy and split in row.get("splits", [])]
    )


def _evaluate_reason(
    samples: list[Any],
    rows: list[dict[str, Any]],
    keep_reason: str,
    k: int,
    random_seeds: list[int],
    probe_key_budget: int,
    resamples: int,
) -> dict[str, Any]:
    rewritten_rows = rewrite_uncertified_rows_for_reason(rows, keep_reason)
    result = evaluate_worldmem_executable_gate(
        samples,
        build_certificate_index(rewritten_rows),
        k=k,
        random_seeds=random_seeds,
        probe_key_budget=probe_key_budget,
    )
    traces = result["traces"]
    return {
        "coverage": result["coverage"],
        "impacted_hard_update": _split_row(traces, "executable_safe_forget", "impacted_hard_update"),
        "certified_sample_hard_update": _split_row(traces, "executable_safe_forget", "certified_sample_hard_update"),
        "safe_vs_state_impacted_delta": _paired_delta(
            traces,
            "executable_safe_forget",
            "state_table_no_test",
            "impacted_hard_update",
            resamples,
        ),
        "safe_vs_fail_only_impacted_delta": _paired_delta(
            traces,
            "executable_safe_forget",
            "executable_fail_only",
            "impacted_hard_update",
            resamples,
        ),
        "safe_vs_state_full_hard_delta": _paired_delta(
            traces,
            "executable_safe_forget",
            "state_table_no_test",
            "certified_sample_hard_update",
            resamples,
        ),
        "safe_vs_fail_only_full_hard_delta": _paired_delta(
            traces,
            "executable_safe_forget",
            "executable_fail_only",
            "certified_sample_hard_update",
            resamples,
        ),
    }


def _tex_escape(text: str) -> str:
    return text.replace("_", "\\_")


def _format_ci(row: dict[str, Any]) -> str:
    return f"[{float(row.get('ci_low', 0.0)):+.4f}, {float(row.get('ci_high', 0.0)):+.4f}]"


def render_tex(payload: dict[str, Any]) -> str:
    inventory_rows = payload.get("reason_inventory", {}).get("rows", {})
    ablations = payload.get("ablations", {})
    ordered = sorted(
        ablations.items(),
        key=lambda item: float(item[1].get("safe_vs_fail_only_impacted_delta", {}).get("delta", 0.0)),
        reverse=True,
    )
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "UNCERTIFIED reason kept & Rows & Recall@5 & Active witnesses & $\\Delta$ vs. FAIL-retain & 95\\% CI \\\\",
        "\\midrule",
    ]
    for reason, row in ordered:
        impacted = row.get("impacted_hard_update", {})
        delta = row.get("safe_vs_fail_only_impacted_delta", {})
        lines.append(
            f"{_reason_label(reason)} & {int(inventory_rows.get(reason, 0))} & "
            f"{float(impacted.get('recall_at_k', 0.0)):.4f} & "
            f"{float(impacted.get('avg_witnesses', 0.0)):.2f} & "
            f"{float(delta.get('delta', 0.0)):+.4f} & {_format_ci(delta)} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\caption{UNCERTIFIED reason ablation on impacted WorldMem hard-update questions. Each row keeps FAIL witnesses and only the listed UNCERTIFIED reason; other UNCERTIFIED probe rows are demoted to PASS before rebuilding the certificate index.}",
            "\\label{tab:uncertified-reason-ablation}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# WorldMem UNCERTIFIED Reason Ablation",
        "",
        "This offline ablation reuses cached certificate traces. For each reason, FAIL rows are kept, UNCERTIFIED rows of that reason are kept, and all other UNCERTIFIED rows are demoted to PASS before rebuilding the retrieval gate.",
        "",
        "## Inventory",
        "",
        "| Reason | UNCERTIFIED rows | UNCERTIFIED-only witnesses |",
        "| --- | ---: | ---: |",
    ]
    row_counts = payload.get("reason_inventory", {}).get("rows", {})
    witness_counts = payload.get("reason_inventory", {}).get("uncertified_only_witnesses", {})
    for reason in sorted(row_counts):
        lines.append(f"| {reason} | {int(row_counts[reason])} | {int(witness_counts.get(reason, 0))} |")
    lines.extend(
        [
            "",
            "## Impacted Hard-Update Results",
            "",
            "| Reason kept | Recall@5 | Avg witnesses | Delta vs FAIL-retain | 95% CI |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    ordered = sorted(
        payload.get("ablations", {}).items(),
        key=lambda item: float(item[1].get("safe_vs_fail_only_impacted_delta", {}).get("delta", 0.0)),
        reverse=True,
    )
    for reason, row in ordered:
        impacted = row["impacted_hard_update"]
        delta = row["safe_vs_fail_only_impacted_delta"]
        lines.append(
            f"| {reason} | {impacted['recall_at_k']:.4f} | {impacted['avg_witnesses']:.2f} | {delta['delta']:+.4f} | {_format_ci(delta)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ablate which UNCERTIFIED reasons preserve SafeForget witnesses.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--certificate-traces", required=True, type=Path)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--probe-key-budget", type=int, default=0)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    args = parser.parse_args()

    cert_rows = _read_jsonl(args.certificate_traces)
    inventory = reason_inventory(cert_rows)
    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    ablations = {
        reason: _evaluate_reason(
            samples,
            cert_rows,
            reason,
            args.k,
            args.random_seeds,
            args.probe_key_budget,
            args.resamples,
        )
        for reason in sorted(inventory["rows"])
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
            "num_samples": len(samples),
        },
        "reason_inventory": inventory,
        "ablations": ablations,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.out_dir / "metrics.json", payload)
    _write_jsonl(args.out_dir / "input_traces.jsonl", cert_rows)
    (args.out_dir / "reason_ablation.tex").write_text(render_tex(payload), encoding="utf-8")
    (args.out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"reason_inventory": inventory, "ablations": ablations}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
