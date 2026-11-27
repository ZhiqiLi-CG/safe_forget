from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import random
from pathlib import Path
from typing import Any


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest
from safeforget.experiments.uncertified_audit_committee import read_json, read_jsonl, row_id, write_json, write_jsonl

MODEL_LABELS = ("SEMANTIC_RISK", "PROBE_OR_CONTEXT_BAD")
ALL_LABELS = ("SEMANTIC_RISK", "PROBE_OR_CONTEXT_BAD", "PROTOCOL_BOUNDARY", "UNRESOLVED")
BINARY_LABELS = ("YES", "NO")
SUBJUDGMENT_FIELDS = {
    "probe_valid": "probe_quality",
    "witness_supported": "witness_grounding",
    "compressed_gap": "compressed_gap",
}
SUBJUDGMENT_GOLD_KEYS = {
    "probe_valid": ("gold_probe_valid", "expected_probe_valid", "synthetic_gold_probe_valid"),
    "witness_supported": ("gold_witness_supported", "expected_witness_supported", "synthetic_gold_witness_supported"),
    "compressed_gap": ("gold_compressed_gap", "expected_compressed_gap", "synthetic_gold_compressed_gap"),
}
GOLD_LABEL_KEYS = ("gold_retention_label", "expected_retention_label", "synthetic_gold_label", "gold_label", "expected_label")
BOOTSTRAP_SEED = 17


def clean(value: object) -> str:
    return str(value or "").strip().replace("-", "_").upper()


def normalize_label(value: object) -> str:
    label = clean(value)
    return label if label in ALL_LABELS else "UNRESOLVED"


def structured_decision_label(row: dict[str, Any]) -> str:
    label = normalize_label(row.get("retention_label"))
    if label == "PROTOCOL_BOUNDARY":
        return "PROTOCOL_BOUNDARY"
    probe_quality = clean(row.get("probe_quality"))
    witness_grounding = clean(row.get("witness_grounding"))
    compressed_gap = clean(row.get("compressed_gap"))
    if (
        label == "SEMANTIC_RISK"
        and probe_quality in {"VALID", "AMBIGUOUS"}
        and witness_grounding == "SUPPORTED"
        and compressed_gap in {"GAP", "AMBIGUOUS"}
    ):
        return "SEMANTIC_RISK"
    if (
        label == "PROBE_OR_CONTEXT_BAD"
        or probe_quality == "BAD"
        or witness_grounding == "UNSUPPORTED"
        or compressed_gap == "NO_GAP"
    ):
        return "PROBE_OR_CONTEXT_BAD"
    return "UNRESOLVED"


def majority_label(labels: list[str]) -> str:
    counts = Counter(label for label in labels if label)
    if not counts:
        return "UNRESOLVED"
    top_count = max(counts.values())
    winners = sorted(label for label, count in counts.items() if count == top_count)
    return winners[0] if len(winners) == 1 else "UNRESOLVED"


def model_structured_label(decisions: list[dict[str, Any]]) -> str:
    return majority_label([structured_decision_label(row) for row in decisions])


def _binary_subjudgment(field: str, value: object) -> str:
    label = clean(value)
    if field == "probe_valid":
        return "YES" if label == "VALID" else "NO"
    if field == "witness_supported":
        return "YES" if label == "SUPPORTED" else "NO"
    if field == "compressed_gap":
        return "YES" if label == "GAP" else "NO"
    return "NO"


def model_subjudgment_label(decisions: list[dict[str, Any]], field: str) -> str:
    source_field = SUBJUDGMENT_FIELDS[field]
    return majority_label([_binary_subjudgment(field, row.get(source_field)) for row in decisions])


def _subjudgment_agreement(
    by_row_model: dict[str, dict[str, list[dict[str, Any]]]],
    models: list[str],
) -> dict[str, Any]:
    votes_by_field: dict[str, dict[str, dict[str, str]]] = {}
    for field in SUBJUDGMENT_FIELDS:
        votes_by_field[field] = {
            rid: {model: model_subjudgment_label(by_model.get(model, []), field) for model in models}
            for rid, by_model in sorted(by_row_model.items())
        }

    pairwise_by_field: dict[str, dict[str, float]] = {}
    mean_by_field: dict[str, float | None] = {}
    label_counts: dict[str, dict[str, dict[str, int]]] = {}
    all_kappas: list[float] = []
    for field, row_votes in votes_by_field.items():
        field_pairwise: dict[str, float] = {}
        for i, left in enumerate(models):
            for right in models[i + 1:]:
                a = [votes[left] for votes in row_votes.values()]
                b = [votes[right] for votes in row_votes.values()]
                kappa = _cohen_kappa(a, b, BINARY_LABELS)
                if kappa is not None:
                    field_pairwise[f"{left}__{right}"] = kappa
                    all_kappas.append(kappa)
        pairwise_by_field[field] = dict(sorted(field_pairwise.items()))
        mean_by_field[field] = sum(field_pairwise.values()) / len(field_pairwise) if field_pairwise else None
        label_counts[field] = {
            model: dict(sorted(Counter(votes[model] for votes in row_votes.values()).items()))
            for model in models
        }
    return {
        "subjudgment_votes_by_row": votes_by_field,
        "subjudgment_pairwise_binary_cohen_kappa": pairwise_by_field,
        "subjudgment_mean_binary_cohen_kappa_by_field": mean_by_field,
        "subjudgment_mean_binary_cohen_kappa": sum(all_kappas) / len(all_kappas) if all_kappas else None,
        "subjudgment_model_label_counts": label_counts,
    }


def _gold_label(row: dict[str, Any]) -> str | None:
    for key in GOLD_LABEL_KEYS:
        if row.get(key) is not None:
            label = normalize_label(row.get(key))
            return label if label in MODEL_LABELS else None
    return None


def _gold_binary(row: dict[str, Any], field: str) -> str | None:
    for key in SUBJUDGMENT_GOLD_KEYS[field]:
        if row.get(key) is None:
            continue
        value = row.get(key)
        if isinstance(value, bool):
            return "YES" if value else "NO"
        label = clean(value)
        if label in {"TRUE", "YES", "1", "VALID", "SUPPORTED", "GAP"}:
            return "YES"
        if label in {"FALSE", "NO", "0", "BAD", "AMBIGUOUS", "UNSUPPORTED", "NO_GAP"}:
            return "NO"
    return None


def _safe_div(num: int, den: int) -> float:
    return num / den if den else 0.0


def _confusion_matrix(gold_by_row: dict[str, str], pred_by_row: dict[str, str]) -> dict[str, dict[str, int]]:
    labels = (*MODEL_LABELS, "PROTOCOL_BOUNDARY", "UNRESOLVED")
    matrix = {gold: {pred: 0 for pred in labels} for gold in MODEL_LABELS}
    for rid, gold in sorted(gold_by_row.items()):
        pred = normalize_label(pred_by_row.get(rid, "UNRESOLVED"))
        matrix[gold][pred] = matrix[gold].get(pred, 0) + 1
    return matrix


def _model_confusion_matrices(
    gold_by_row: dict[str, str],
    model_votes_by_row: dict[str, dict[str, str]],
    models: list[str],
) -> dict[str, dict[str, dict[str, int]]]:
    matrices: dict[str, dict[str, dict[str, int]]] = {}
    for model in models:
        pred_by_row = {rid: votes.get(model, "UNRESOLVED") for rid, votes in model_votes_by_row.items()}
        matrices[model] = _confusion_matrix(gold_by_row, pred_by_row)
    return matrices


def _synthetic_calibration(
    decisions: list[dict[str, Any]],
    labels_by_row: dict[str, str],
    model_votes_by_row: dict[str, dict[str, str]],
    subjudgment_votes_by_row: dict[str, dict[str, dict[str, str]]],
    models: list[str],
) -> dict[str, Any]:
    gold_labels: dict[str, str] = {}
    gold_subjudgments: dict[str, dict[str, str]] = defaultdict(dict)
    for row in decisions:
        rid = str(row.get("row_id", ""))
        if not rid:
            continue
        gold = _gold_label(row)
        if gold is not None:
            gold_labels[rid] = gold
        for field in SUBJUDGMENT_FIELDS:
            gold_binary = _gold_binary(row, field)
            if gold_binary is not None:
                gold_subjudgments[rid][field] = gold_binary

    cross_correct = sum(1 for rid, gold in gold_labels.items() if labels_by_row.get(rid) == gold)
    model_accuracy: dict[str, float] = {}
    model_correct: dict[str, int] = {}
    for model in models:
        correct = sum(1 for rid, gold in gold_labels.items() if model_votes_by_row.get(rid, {}).get(model) == gold)
        model_correct[model] = correct
        model_accuracy[model] = _safe_div(correct, len(gold_labels))

    sub_correct: dict[str, int] = {}
    sub_total: dict[str, int] = {}
    sub_accuracy: dict[str, float] = {}
    for field in SUBJUDGMENT_FIELDS:
        for rid, field_gold in gold_subjudgments.items():
            if field not in field_gold:
                continue
            votes = subjudgment_votes_by_row.get(field, {}).get(rid, {})
            values = [votes.get(model, "UNRESOLVED") for model in models]
            cross = values[0] if values and all(value == values[0] for value in values) else "UNRESOLVED"
            sub_total[field] = sub_total.get(field, 0) + 1
            if cross == field_gold[field]:
                sub_correct[field] = sub_correct.get(field, 0) + 1
        sub_accuracy[field] = _safe_div(sub_correct.get(field, 0), sub_total.get(field, 0))

    return {
        "num_gold_rows": len(gold_labels),
        "cross_model_label_correct": cross_correct,
        "cross_model_label_accuracy": _safe_div(cross_correct, len(gold_labels)),
        "model_label_correct": dict(sorted(model_correct.items())),
        "model_label_accuracy": dict(sorted(model_accuracy.items())),
        "cross_model_label_confusion": _confusion_matrix(gold_labels, labels_by_row),
        "model_label_confusion": _model_confusion_matrices(gold_labels, model_votes_by_row, models),
        "subjudgment_correct": dict(sorted(sub_correct.items())),
        "subjudgment_gold_rows": dict(sorted(sub_total.items())),
        "subjudgment_accuracy": dict(sorted(sub_accuracy.items())),
    }


def _cohen_kappa(a: list[str], b: list[str], labels: tuple[str, ...]) -> float | None:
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


def summarize_gpt_family(decisions: list[dict[str, Any]], required_models: list[str] | None = None) -> dict[str, Any]:
    by_row_model: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in decisions:
        rid = str(row.get("row_id", ""))
        model = str(row.get("model", ""))
        if rid and model:
            by_row_model[rid][model].append(row)
    models = sorted(required_models or {model for by_model in by_row_model.values() for model in by_model})
    labels_by_row: dict[str, str] = {}
    model_votes_by_row: dict[str, dict[str, str]] = {}
    for rid, by_model in sorted(by_row_model.items()):
        votes = {model: model_structured_label(by_model.get(model, [])) for model in models}
        model_votes_by_row[rid] = votes
        vote_values = [votes[model] for model in models]
        labels_by_row[rid] = vote_values[0] if vote_values and all(vote == vote_values[0] for vote in vote_values) else "UNRESOLVED"

    cross_counts = Counter(labels_by_row.values())
    model_counts: dict[str, dict[str, int]] = {}
    for model in models:
        model_counts[model] = dict(sorted(Counter(votes[model] for votes in model_votes_by_row.values()).items()))

    pairwise: dict[str, float] = {}
    pairwise_all: dict[str, float] = {}
    for i, left in enumerate(models):
        for right in models[i + 1:]:
            a = [votes[left] for votes in model_votes_by_row.values()]
            b = [votes[right] for votes in model_votes_by_row.values()]
            model_kappa = _cohen_kappa(a, b, MODEL_LABELS)
            if model_kappa is not None:
                pairwise[f"{left}__{right}"] = model_kappa
            all_kappa = _cohen_kappa(a, b, ALL_LABELS)
            if all_kappa is not None:
                pairwise_all[f"{left}__{right}"] = all_kappa

    subjudgment = _subjudgment_agreement(by_row_model, models)
    semantic_rows = int(cross_counts.get("SEMANTIC_RISK", 0))
    bad_rows = int(cross_counts.get("PROBE_OR_CONTEXT_BAD", 0))
    model_judged_high_confidence = semantic_rows + bad_rows
    agreement_rows = sum(count for label, count in cross_counts.items() if label != "UNRESOLVED")
    summary = {
        "num_rows": len(labels_by_row),
        "models": models,
        "num_models": len(models),
        "label_counts": dict(sorted(cross_counts.items())),
        "model_label_counts": model_counts,
        "agreement_rows": agreement_rows,
        "agreement_rate": agreement_rows / len(labels_by_row) if labels_by_row else 0.0,
        "high_confidence_model_judged_rows": model_judged_high_confidence,
        "high_confidence_semantic_rows": semantic_rows,
        "high_confidence_probe_or_context_bad_rows": bad_rows,
        "high_confidence_semantic_rate": semantic_rows / model_judged_high_confidence if model_judged_high_confidence else 0.0,
        "high_confidence_semantic_rate_wilson_ci": _wilson(semantic_rows, model_judged_high_confidence),
        "unresolved_rows": int(cross_counts.get("UNRESOLVED", 0)),
        "protocol_boundary_rows": int(cross_counts.get("PROTOCOL_BOUNDARY", 0)),
        "pairwise_model_judged_cohen_kappa": dict(sorted(pairwise.items())),
        "pairwise_all_label_cohen_kappa": dict(sorted(pairwise_all.items())),
        "mean_model_judged_cohen_kappa": sum(pairwise.values()) / len(pairwise) if pairwise else None,
        "mean_all_label_cohen_kappa": sum(pairwise_all.values()) / len(pairwise_all) if pairwise_all else None,
        "subjudgment_pairwise_binary_cohen_kappa": subjudgment["subjudgment_pairwise_binary_cohen_kappa"],
        "subjudgment_mean_binary_cohen_kappa_by_field": subjudgment["subjudgment_mean_binary_cohen_kappa_by_field"],
        "subjudgment_mean_binary_cohen_kappa": subjudgment["subjudgment_mean_binary_cohen_kappa"],
        "subjudgment_model_label_counts": subjudgment["subjudgment_model_label_counts"],
        "synthetic_calibration": _synthetic_calibration(
            decisions, labels_by_row, model_votes_by_row, subjudgment["subjudgment_votes_by_row"], models
        ),
        "labels_by_row": labels_by_row,
        "model_votes_by_row": model_votes_by_row,
    }
    return summary


def attach_synthetic_calibration(summary: dict[str, Any], calibration_payload: dict[str, Any]) -> dict[str, Any]:
    """Attach known-label synthetic calibration metrics without mixing them into real audit rows."""

    merged = dict(summary)
    calibration_summary = calibration_payload.get("summary", {}) if isinstance(calibration_payload, dict) else {}
    if isinstance(calibration_summary, dict):
        synthetic = calibration_summary.get("synthetic_calibration", {})
        if isinstance(synthetic, dict):
            merged["synthetic_calibration"] = synthetic
        if calibration_summary.get("subjudgment_mean_binary_cohen_kappa") is not None:
            merged["synthetic_calibration_subjudgment_kappa"] = calibration_summary["subjudgment_mean_binary_cohen_kappa"]
        field_kappas = calibration_summary.get("subjudgment_mean_binary_cohen_kappa_by_field", {})
        if isinstance(field_kappas, dict):
            merged["synthetic_calibration_subjudgment_kappa_by_field"] = field_kappas
    return merged


def rewrite_uncertified_rows_by_labels(rows: list[dict[str, Any]], labels: dict[str, str], retain_labels: set[str]) -> list[dict[str, Any]]:
    rewritten: list[dict[str, Any]] = []
    for row in rows:
        next_row = dict(row)
        if str(next_row.get("status", "")).upper() == "UNCERTIFIED":
            label = labels.get(row_id(next_row), "UNRESOLVED")
            if label not in retain_labels:
                next_row["status"] = "PASS"
                next_row["gpt_family_original_status"] = "UNCERTIFIED"
                next_row["gpt_family_removed_label"] = label
            else:
                next_row["gpt_family_retained_label"] = label
        rewritten.append(next_row)
    return rewritten


def perturb_semantic_labels(labels: dict[str, str], flip_rate: float, seed: int) -> dict[str, str]:
    """Demote a reproducible fraction of high-confidence semantic labels.

    The sensitivity analysis asks whether the semantic-only replay is a knife-edge
    artifact of perfectly trusted GPT-family audit labels. We model false-positive
    semantic-risk labels conservatively by turning a random fraction into
    PROBE_OR_CONTEXT_BAD, which removes those rows from the semantic-only retain
    set. Non-semantic labels are left untouched.
    """

    if flip_rate < 0.0 or flip_rate > 1.0:
        raise ValueError("flip_rate must be in [0, 1]")
    perturbed = dict(labels)
    semantic_ids = sorted(rid for rid, label in labels.items() if label == "SEMANTIC_RISK")
    num_to_flip = int(round(len(semantic_ids) * flip_rate))
    if num_to_flip <= 0:
        return perturbed
    rng = random.Random(seed)
    for rid in rng.sample(semantic_ids, min(num_to_flip, len(semantic_ids))):
        perturbed[rid] = "PROBE_OR_CONTEXT_BAD"
    return perturbed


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


def evaluate_policy(args: argparse.Namespace, labels: dict[str, str], name: str, retain_labels: set[str]) -> dict[str, Any]:
    if not args.data_root or not args.certificate_traces:
        return {}
    cert_rows = read_jsonl(args.certificate_traces)
    rewritten = rewrite_uncertified_rows_by_labels(cert_rows, labels, retain_labels)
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
        "name": name,
        "retain_labels": sorted(retain_labels),
        "coverage": result.get("coverage", {}),
        "rewritten_uncertified_rows": sum(1 for row in rewritten if row.get("gpt_family_original_status") == "UNCERTIFIED"),
        "retained_uncertified_rows": sum(1 for row in rewritten if row.get("gpt_family_retained_label")),
        "retained_semantic_uncertified_rows": sum(1 for row in rewritten if row.get("gpt_family_retained_label") == "SEMANTIC_RISK"),
        "retained_unresolved_uncertified_rows": sum(1 for row in rewritten if row.get("gpt_family_retained_label") == "UNRESOLVED"),
        "impacted_hard_update": _split_row(traces, "executable_safe_forget", split),
        "safe_vs_state_impacted_delta": _paired_delta(traces, "executable_safe_forget", "state_table_no_test", split, args.resamples),
        "safe_vs_fail_only_impacted_delta": _paired_delta(traces, "executable_safe_forget", "executable_fail_only", split, args.resamples),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_label_noise_sensitivity(args: argparse.Namespace, labels: dict[str, str]) -> list[dict[str, Any]]:
    if not getattr(args, "label_noise_rates", None):
        return []
    rows: list[dict[str, Any]] = []
    for rate in args.label_noise_rates:
        seed_runs: list[dict[str, Any]] = []
        for seed in args.label_noise_seeds:
            perturbed = perturb_semantic_labels(labels, rate, seed)
            policy = evaluate_policy(args, perturbed, f"semantic_only_label_noise_{rate:.2f}_seed_{seed}", {"SEMANTIC_RISK"})
            if policy:
                semantic_before = sum(1 for label in labels.values() if label == "SEMANTIC_RISK")
                semantic_after = sum(1 for label in perturbed.values() if label == "SEMANTIC_RISK")
                policy["noise_rate"] = rate
                policy["seed"] = seed
                policy["semantic_rows_before_noise"] = semantic_before
                policy["semantic_rows_after_noise"] = semantic_after
                policy["semantic_rows_demoted"] = semantic_before - semantic_after
                seed_runs.append(policy)
        if not seed_runs:
            continue
        recall_values = [float(run["impacted_hard_update"].get("recall_at_k", 0.0)) for run in seed_runs]
        active_values = [float(run["impacted_hard_update"].get("avg_witnesses", 0.0)) for run in seed_runs]
        delta_values = [float(run["safe_vs_fail_only_impacted_delta"].get("delta", 0.0)) for run in seed_runs]
        rows.append({
            "noise_rate": rate,
            "num_seed_runs": len(seed_runs),
            "seeds": [run["seed"] for run in seed_runs],
            "semantic_rows_demoted_mean": _mean([float(run["semantic_rows_demoted"]) for run in seed_runs]),
            "recall_at_k_mean": _mean(recall_values),
            "recall_at_k_min": min(recall_values),
            "recall_at_k_max": max(recall_values),
            "avg_witnesses_mean": _mean(active_values),
            "safe_vs_fail_only_delta_mean": _mean(delta_values),
            "safe_vs_fail_only_delta_min": min(delta_values),
            "safe_vs_fail_only_delta_max": max(delta_values),
            "seed_runs": seed_runs,
        })
    return rows


def render_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# WorldMem GPT-Family High-Confidence UNCERTIFIED Audit",
        "",
        "GPT-family decisions are derived from structured subquestions, collapsed within model across prompt variants, then intersected across GPT-4o and GPT-5.4-mini. This is a model-based audit, not an expert reference set.",
        "",
        "## Summary",
        "",
        f"- Models: {', '.join(summary.get('models', []))}",
        f"- Rows: {summary['num_rows']}",
        f"- Cross-model agreement rows: {summary['agreement_rows']} ({summary['agreement_rate']:.4f})",
        f"- High-confidence semantic-risk rows: {summary['high_confidence_semantic_rows']}",
        f"- High-confidence probe/context-bad rows: {summary['high_confidence_probe_or_context_bad_rows']}",
        f"- High-confidence semantic-risk rate: {summary['high_confidence_semantic_rate']:.4f}",
    ]
    if summary.get("mean_model_judged_cohen_kappa") is not None:
        lines.append(f"- Model-judged Cohen kappa: {summary['mean_model_judged_cohen_kappa']:.4f}")
    if summary.get("subjudgment_mean_binary_cohen_kappa") is not None:
        lines.append(f"- Binary subjudgment Cohen kappa: {summary['subjudgment_mean_binary_cohen_kappa']:.4f}")
    calibration = summary.get("synthetic_calibration", {})
    if calibration.get("num_gold_rows", 0):
        lines.append(f"- Synthetic calibration accuracy: {calibration['cross_model_label_accuracy']:.4f} over {calibration['num_gold_rows']} rows")
    for key, policy in payload.get("policies", {}).items():
        impacted = policy.get("impacted_hard_update", {})
        delta = policy.get("safe_vs_fail_only_impacted_delta", {})
        lines.extend([
            "",
            f"## Policy: {key}",
            "",
            f"- Recall@5: {float(impacted.get('recall_at_k', 0.0)):.4f}",
            f"- Active witnesses: {float(impacted.get('avg_witnesses', 0.0)):.4f}",
            f"- Delta vs fail-only: {float(delta.get('delta', 0.0)):+.4f}",
        ])
    if payload.get("label_noise_sensitivity"):
        lines.extend(["", "## Semantic-label Noise Sensitivity", ""] )
        for row in payload["label_noise_sensitivity"]:
            lines.append(
                f"- {float(row['noise_rate']):.0%} demotion noise: "
                f"mean Recall@5 {float(row['recall_at_k_mean']):.4f}, "
                f"mean delta vs fail-only {float(row['safe_vs_fail_only_delta_mean']):+.4f} "
                f"(min {float(row['safe_vs_fail_only_delta_min']):+.4f})"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize GPT-family high-confidence UNCERTIFIED semantic-risk audit and optional gate replay.")
    parser.add_argument("--audit-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--required-model", action="append", default=[])
    parser.add_argument("--calibration-metrics", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--certificate-traces", type=Path, default=None)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--probe-key-budget", type=int, default=0)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--label-noise-rates", type=float, nargs="*", default=[])
    parser.add_argument("--label-noise-seeds", type=int, nargs="+", default=[17, 18, 19, 20, 21])
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    args = parser.parse_args()

    decisions: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    for audit_dir in args.audit_dirs:
        rows = read_jsonl(audit_dir / "audit_decisions.jsonl")
        decisions.extend(rows)
        metrics_path = audit_dir / "metrics.json"
        model = audit_dir.name
        if metrics_path.exists():
            model = str(read_json(metrics_path).get("config", {}).get("model", model))
        sources[model] = str(audit_dir)

    summary = summarize_gpt_family(decisions, required_models=args.required_model or None)
    if args.calibration_metrics and args.calibration_metrics.exists():
        summary = attach_synthetic_calibration(summary, read_json(args.calibration_metrics))
    labels = summary["labels_by_row"]
    policies = {
        "semantic_only": evaluate_policy(args, labels, "semantic_only", {"SEMANTIC_RISK"}),
        "semantic_plus_unresolved": evaluate_policy(args, labels, "semantic_plus_unresolved", {"SEMANTIC_RISK", "UNRESOLVED"}),
    }
    label_noise_sensitivity = evaluate_label_noise_sensitivity(args, labels)
    labels_public = [{"row_id": rid, "gpt_family_label": label} for rid, label in sorted(labels.items())]
    summary_public = {key: value for key, value in summary.items() if key not in {"labels_by_row", "model_votes_by_row"}}
    payload = {
        "config": {
            "audit_dirs": [str(path) for path in args.audit_dirs],
            "required_models": args.required_model,
            "calibration_metrics": str(args.calibration_metrics) if args.calibration_metrics else "",
            "data_root": str(args.data_root) if args.data_root else "",
            "certificate_traces": str(args.certificate_traces) if args.certificate_traces else "",
            "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
            "k": args.k,
            "random_seeds": args.random_seeds,
            "resamples": args.resamples,
            "label_noise_rates": args.label_noise_rates,
            "label_noise_seeds": args.label_noise_seeds,
            "bootstrap": {"unit": "question", "resamples": args.resamples, "seed": BOOTSTRAP_SEED},
        },
        "sources": sources,
        "summary": summary_public,
        "gpt_family_labels": labels_public,
        "policies": policies,
        "label_noise_sensitivity": label_noise_sensitivity,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "metrics.json", payload)
    write_jsonl(args.out_dir / "gpt_family_labels.jsonl", labels_public)
    (args.out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"summary": summary_public, "policies": policies, "label_noise_sensitivity": label_noise_sensitivity}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
