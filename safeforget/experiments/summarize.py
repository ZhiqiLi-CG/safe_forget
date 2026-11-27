from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from safeforget.uncertified import classify_uncertified_reason


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ci_above_zero(row: dict[str, Any]) -> bool:
    return float(row.get("ci_low", 0.0)) > 0.0 and float(row.get("delta", 0.0)) > 0.0


WORLD_MEM_MAIN_COMPARISONS = {
    "safe_forget_vs_state": "faithful_comparison",
    "safe_forget_vs_fail_only": "faithful_comparison",
    "typed_route_vs_state": "deployable_bridge",
}

MEMEYE_MAIN_COMPARISONS = {
    "rrf_vs_text": "answer_validation",
    "caption_only_vs_text": "answer_validation",
}

WORLD_MEM_ANSWER_MAIN_COMPARISONS = {
    "safe_forget_vs_state": "behavioral_closure",
    "safe_forget_vs_fail_only": "behavioral_closure",
    "typed_route_vs_state": "deployable_answer_bridge",
}

SECOND_VERIFIER_MAIN_COMPARISONS = {
    "safe_forget_vs_state": "independent_verifier_robustness",
    "safe_forget_vs_fail_only": "independent_verifier_robustness",
}

WORLD_MEM_TEX_KEYS = (
    "safe_forget_vs_state",
    "safe_forget_vs_fail_only",
    "typed_route_vs_state",
    "typed_route_vs_transition_summary",
    "typed_route_vs_static_loss",
    "typed_route_vs_recent",
)

MEMEYE_TEX_KEYS = (
    "rrf_vs_text",
    "caption_only_vs_text",
    "rrf_vs_caption",
    "caption_augmented_vs_caption",
)

WORLD_MEM_ANSWER_TEX_KEYS = (
    "safe_forget_vs_state",
    "safe_forget_vs_fail_only",
    "typed_route_vs_state",
    "typed_route_vs_fail_only",
)

SECOND_VERIFIER_TEX_KEYS = (
    "safe_forget_vs_state",
    "safe_forget_vs_fail_only",
    "typed_route_vs_state",
)

SEED_ROBUSTNESS_COMPARISONS = {
    "executable_safe_forget - state_table_no_test": "SafeForgetVsState",
    "executable_safe_forget - executable_fail_only": "SafeForgetVsFailOnly",
    "exec_typed_route_trigger - state_table_no_test": "TypedRouteVsState",
}

WORLD_MEM_SLICE_COMPARISONS = (
    "executable_safe_forget - state_table_no_test",
    "executable_safe_forget - executable_fail_only",
)


def _extract_delta(metrics: dict[str, Any], split: str, comparison: str) -> dict[str, Any]:
    row = metrics.get("paired_bootstrap", {}).get(split, {}).get(comparison, {})
    return {
        "comparison": comparison,
        "split": split,
        "n": float(row.get("n", 0.0)),
        "delta": float(row.get("delta", 0.0)),
        "ci_low": float(row.get("ci_low", 0.0)),
        "ci_high": float(row.get("ci_high", 0.0)),
        "ci_above_zero": _ci_above_zero(row),
    }


def _extract_memeye_delta(metrics: dict[str, Any], comparison: str) -> dict[str, Any]:
    row = metrics.get("paired_bootstrap", {}).get(comparison, {})
    return {
        "comparison": comparison,
        "n": float(row.get("n", 0.0)),
        "delta": float(row.get("delta", 0.0)),
        "ci_low": float(row.get("ci_low", 0.0)),
        "ci_high": float(row.get("ci_high", 0.0)),
        "ci_above_zero": _ci_above_zero(row),
    }


def _ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _uncertified_reason_analysis(path_value: object) -> dict[str, Any]:
    if not path_value:
        return {"rows": {}, "uncertified_only_witnesses": {}}
    path = Path(str(path_value))
    if not path.exists():
        return {"rows": {}, "uncertified_only_witnesses": {}}

    reason_rows: Counter[str] = Counter()
    by_witness: dict[tuple[str, str], dict[str, Counter[str]]] = {}
    for row in _read_jsonl(path):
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


def _certificate_metrics_path(certificate_traces: object) -> Path | None:
    if not certificate_traces:
        return None
    path = Path(str(certificate_traces))
    metrics = path.with_name("metrics.json")
    return metrics if metrics.exists() else None


def _certificate_cost(certificate_traces: object, certificate_metrics_path: Path | None = None) -> dict[str, Any]:
    if not certificate_traces:
        return {}
    path = Path(str(certificate_traces))
    if not path.exists():
        return {}
    token_totals = Counter()
    latency_totals = Counter()
    rows = _read_jsonl(path)
    for row in rows:
        for prefix in ("compressed", "witness"):
            usage = row.get(f"{prefix}_usage") or {}
            if isinstance(usage, dict):
                token_totals[f"{prefix}_prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                token_totals[f"{prefix}_completion_tokens"] += int(usage.get("completion_tokens") or 0)
            latency_key = f"{prefix}_latency_ms"
            if latency_key in row and row.get(latency_key) is not None:
                latency_totals[latency_key] += float(row.get(latency_key) or 0.0)
    total_tokens = sum(token_totals.values())
    metrics = _read_json(certificate_metrics_path) if certificate_metrics_path and certificate_metrics_path.exists() else {}
    return {
        "num_trace_rows": len(rows),
        "total_execution_tokens": int(total_tokens),
        "avg_execution_tokens_per_probe": _ratio(float(total_tokens), float(len(rows))),
        "compressed_prompt_tokens": int(token_totals["compressed_prompt_tokens"]),
        "compressed_completion_tokens": int(token_totals["compressed_completion_tokens"]),
        "witness_prompt_tokens": int(token_totals["witness_prompt_tokens"]),
        "witness_completion_tokens": int(token_totals["witness_completion_tokens"]),
        "total_dual_execution_latency_ms": float(latency_totals["compressed_latency_ms"] + latency_totals["witness_latency_ms"]),
        "avg_generator_latency_ms": float(metrics.get("avg_generator_latency_ms", 0.0)),
        "avg_executor_latency_ms": float(metrics.get("avg_executor_latency_ms", 0.0)),
    }


def _certificate_inventory(path_value: object) -> dict[str, Any]:
    if not path_value:
        return {}
    path = Path(str(path_value))
    if not path.exists():
        return {}

    status_rows: Counter[str] = Counter()
    by_witness: dict[tuple[str, str], Counter[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id", ""))
        witness_id = str(row.get("witness_memory_id", ""))
        if not sample_id or not witness_id:
            continue
        status = str(row.get("status", "PENDING")).upper()
        status_rows[status] += 1
        by_witness.setdefault((sample_id, witness_id), Counter())[status] += 1

    witness_classes: Counter[str] = Counter()
    for counts in by_witness.values():
        has_fail = counts.get("FAIL", 0) > 0
        has_uncertified = counts.get("UNCERTIFIED", 0) > 0
        has_pass = counts.get("PASS", 0) > 0
        if has_fail and has_uncertified:
            witness_classes["fail_and_uncertified"] += 1
        elif has_fail:
            witness_classes["fail_only"] += 1
        elif has_uncertified:
            witness_classes["uncertified_only"] += 1
        elif has_pass:
            witness_classes["pass_only"] += 1
        else:
            witness_classes["other"] += 1

    preserved = witness_classes["fail_only"] + witness_classes["fail_and_uncertified"] + witness_classes["uncertified_only"]
    witness_pairs = sum(witness_classes.values())
    return {
        "probe_rows": int(sum(status_rows.values())),
        "pass_probe_rows": int(status_rows["PASS"]),
        "fail_probe_rows": int(status_rows["FAIL"]),
        "uncertified_probe_rows": int(status_rows["UNCERTIFIED"]),
        "witness_pairs": int(witness_pairs),
        "pass_only_witnesses": int(witness_classes["pass_only"]),
        "fail_only_witnesses": int(witness_classes["fail_only"]),
        "fail_and_uncertified_witnesses": int(witness_classes["fail_and_uncertified"]),
        "uncertified_only_witnesses": int(witness_classes["uncertified_only"]),
        "preserved_witnesses": int(preserved),
        "fail_preserved_witnesses": int(witness_classes["fail_only"] + witness_classes["fail_and_uncertified"]),
        "uncertified_witnesses": int(witness_classes["uncertified_only"] + witness_classes["fail_and_uncertified"]),
        "pass_only_share_of_candidates": _ratio(float(witness_classes["pass_only"]), float(witness_pairs)),
        "uncertified_only_share_of_preserved": _ratio(float(witness_classes["uncertified_only"]), float(preserved)),
    }


def _impacted_policy_row(worldmem_summary: dict[str, Any], policy: str) -> dict[str, Any]:
    split_metrics = worldmem_summary.get("split_metrics", {})
    if not isinstance(split_metrics, dict):
        return {}
    row = split_metrics.get(policy, {}).get("impacted_hard_update", {})
    return row if isinstance(row, dict) else {}


def _worldmem_mechanism(worldmem_summary: dict[str, Any]) -> dict[str, float]:
    safe_delta = float(worldmem_summary.get("safe_forget_vs_state", {}).get("delta", 0.0))
    typed_delta = float(worldmem_summary.get("typed_route_vs_state", {}).get("delta", 0.0))
    safe_witnesses = float(_impacted_policy_row(worldmem_summary, "executable_safe_forget").get("avg_witnesses", 0.0))
    typed_witnesses = float(_impacted_policy_row(worldmem_summary, "exec_typed_route_trigger").get("avg_witnesses", 0.0))
    witness_fraction = _ratio(typed_witnesses, safe_witnesses)
    return {
        "typed_route_gain_recovery_rate": _ratio(typed_delta, safe_delta),
        "typed_route_witness_fraction": witness_fraction,
        "typed_route_witness_reduction": max(0.0, 1.0 - witness_fraction),
    }


def _policy_metric(policy_metrics: Any, policy: str, metric: str) -> float | None:
    if not isinstance(policy_metrics, dict):
        return None
    row = policy_metrics.get(policy, {})
    if not isinstance(row, dict) or metric not in row:
        return None
    return float(row[metric])


def _memeye_mechanism(policy_metrics: Any) -> dict[str, float]:
    text_clue = _policy_metric(policy_metrics, "text_only", "clue_recall_at_k")
    mechanism: dict[str, float] = {}
    if text_clue is None:
        return mechanism
    for policy, key in (
        ("caption_only", "caption_only_clue_vs_text_delta"),
        ("caption_augmented", "caption_augmented_clue_vs_text_delta"),
        ("channel_rrf", "rrf_clue_vs_text_delta"),
    ):
        value = _policy_metric(policy_metrics, policy, "clue_recall_at_k")
        if value is not None:
            mechanism[key] = value - text_clue
    return mechanism


def _comparison_row(section: str, key: str, role: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "section": section,
        "key": key,
        "role": role,
        "comparison": row.get("comparison", ""),
        "split": row.get("split", ""),
        "n": float(row.get("n", 0.0)),
        "delta": float(row.get("delta", 0.0)),
        "ci_low": float(row.get("ci_low", 0.0)),
        "ci_high": float(row.get("ci_high", 0.0)),
    }


def _main_comparisons(
    worldmem_summary: dict[str, Any],
    memeye_summary: dict[str, Any],
    worldmem_answer_summary: dict[str, Any] | None = None,
    second_verifier_summary: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for key, role in WORLD_MEM_MAIN_COMPARISONS.items():
        row = worldmem_summary.get(key, {})
        if isinstance(row, dict) and row.get("ci_above_zero"):
            rows_out.append(_comparison_row("worldmem", key, role, row))
    for key, role in WORLD_MEM_ANSWER_MAIN_COMPARISONS.items():
        row = (worldmem_answer_summary or {}).get(key, {})
        if isinstance(row, dict) and row.get("ci_above_zero"):
            rows_out.append(_comparison_row("worldmem_answer", key, role, row))
    for key, role in SECOND_VERIFIER_MAIN_COMPARISONS.items():
        row = (second_verifier_summary or {}).get(key, {})
        if isinstance(row, dict) and row.get("ci_above_zero"):
            rows_out.append(_comparison_row("second_verifier", key, role, row))
    for key, role in MEMEYE_MAIN_COMPARISONS.items():
        row = memeye_summary.get(key, {})
        if isinstance(row, dict) and row.get("ci_above_zero"):
            rows_out.append(_comparison_row("memeye", key, role, row))
    return rows_out


def _slice_source(metrics: dict[str, Any], split: str) -> dict[str, Any]:
    payload = metrics.get("paired_bootstrap_by_slice", {})
    if split in payload and isinstance(payload[split], dict):
        return payload[split]
    return payload if isinstance(payload, dict) else {}


def _positive_worldmem_slices(metrics: dict[str, Any], split: str, min_n: int = 10) -> list[dict[str, Any]]:
    source = _slice_source(metrics, split)
    rows: list[dict[str, Any]] = []
    for dimension in ("dataset", "family", "question_type"):
        values = source.get(dimension, {})
        if not isinstance(values, dict):
            continue
        for value in sorted(values):
            comparison_rows = values.get(value, {})
            if not isinstance(comparison_rows, dict):
                continue
            for comparison in WORLD_MEM_SLICE_COMPARISONS:
                row = comparison_rows.get(comparison, {})
                if not isinstance(row, dict) or not _ci_above_zero(row) or float(row.get("n", 0.0)) < min_n:
                    continue
                rows.append({
                    "dimension": dimension,
                    "slice": value,
                    "comparison": comparison,
                    "role": "faithful_comparison",
                    "split": split,
                    "n": float(row.get("n", 0.0)),
                    "delta": float(row.get("delta", 0.0)),
                    "ci_low": float(row.get("ci_low", 0.0)),
                    "ci_high": float(row.get("ci_high", 0.0)),
                })
    return rows


def _summarize_memeye(metrics: dict[str, Any]) -> dict[str, Any]:
    policy_metrics = metrics.get("policy_metrics", {})
    return {
        "policy_metrics": policy_metrics,
        "mechanism": _memeye_mechanism(policy_metrics),
        "rrf_vs_caption": _extract_memeye_delta(metrics, "channel_rrf - caption_only accuracy"),
        "rrf_vs_text": _extract_memeye_delta(metrics, "channel_rrf - text_only accuracy"),
        "caption_augmented_vs_caption": _extract_memeye_delta(metrics, "caption_augmented - caption_only accuracy"),
        "caption_only_vs_text": _extract_memeye_delta(metrics, "caption_only - text_only accuracy"),
    }


def _extract_worldmem_answer_delta(metrics: dict[str, Any], comparison: str) -> dict[str, Any]:
    row = metrics.get("paired_bootstrap", {}).get(comparison, {})
    return {
        "comparison": comparison,
        "n": float(row.get("n", 0.0)),
        "delta": float(row.get("delta", 0.0)),
        "ci_low": float(row.get("ci_low", 0.0)),
        "ci_high": float(row.get("ci_high", 0.0)),
        "ci_above_zero": _ci_above_zero(row),
    }


def _summarize_worldmem_answer(metrics: dict[str, Any]) -> dict[str, Any]:
    policy_metrics = metrics.get("policy_metrics", {})
    return {
        "policy_metrics": policy_metrics if isinstance(policy_metrics, dict) else {},
        "retrieval_answer_slices": metrics.get("retrieval_answer_slices", {}) if isinstance(metrics.get("retrieval_answer_slices", {}), dict) else {},
        "safe_forget_vs_state": _extract_worldmem_answer_delta(metrics, "executable_safe_forget - state_table_no_test"),
        "safe_forget_vs_fail_only": _extract_worldmem_answer_delta(metrics, "executable_safe_forget - executable_fail_only"),
        "typed_route_vs_state": _extract_worldmem_answer_delta(metrics, "exec_typed_route_trigger - state_table_no_test"),
        "typed_route_vs_fail_only": _extract_worldmem_answer_delta(metrics, "exec_typed_route_trigger - executable_fail_only"),
    }


def _extract_second_verifier_delta(payload: dict[str, Any], comparison: str) -> dict[str, Any]:
    row = payload.get("gate_metrics", {}).get("paired_bootstrap", {}).get("impacted_hard_update", {}).get(comparison, {})
    return {
        "comparison": comparison,
        "split": "impacted_hard_update",
        "n": float(row.get("n", 0.0)),
        "delta": float(row.get("delta", 0.0)),
        "ci_low": float(row.get("ci_low", 0.0)),
        "ci_high": float(row.get("ci_high", 0.0)),
        "ci_above_zero": _ci_above_zero(row),
    }


def _summarize_second_verifier(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("metrics", {}) if isinstance(payload.get("metrics", {}), dict) else {}
    gate_metrics = payload.get("gate_metrics", {}) if isinstance(payload.get("gate_metrics", {}), dict) else {}
    return {
        "metrics": metrics,
        "gate_metrics": gate_metrics,
        "safe_forget_vs_state": _extract_second_verifier_delta(payload, "executable_safe_forget - state_table_no_test"),
        "safe_forget_vs_fail_only": _extract_second_verifier_delta(payload, "executable_safe_forget - executable_fail_only"),
        "typed_route_vs_state": _extract_second_verifier_delta(payload, "exec_typed_route_trigger - state_table_no_test"),
    }


def _summarize_seed_robustness(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", {}) if isinstance(payload.get("summary", {}), dict) else {}
    return summary


def _summarize_raw_image(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", {}) if isinstance(payload.get("summary", {}), dict) else {}
    return summary


def _replay_policy_row(payload: dict[str, Any], branch: str, policy: str, split: str = "impacted_hard_update") -> dict[str, Any]:
    row = payload.get(branch, {}).get("split_metrics", {}).get(policy, {}).get(split, {})
    return row if isinstance(row, dict) else {}


def _replay_delta_row(payload: dict[str, Any], branch: str, comparison: str, split: str = "impacted_hard_update") -> dict[str, Any]:
    row = payload.get(branch, {}).get("paired_bootstrap", {}).get(split, {}).get(comparison, {})
    if not isinstance(row, dict):
        row = {}
    return {
        "comparison": comparison,
        "split": split,
        "n": float(row.get("n", 0.0)),
        "delta": float(row.get("delta", 0.0)),
        "ci_low": float(row.get("ci_low", 0.0)),
        "ci_high": float(row.get("ci_high", 0.0)),
        "ci_above_zero": _ci_above_zero(row),
    }


def _cross_replay_delta_row(payload: dict[str, Any], policy: str, split: str = "impacted_hard_update") -> dict[str, Any]:
    row = payload.get("image_vs_text", {}).get(policy, {}).get(split, {})
    if not isinstance(row, dict):
        row = {}
    return {
        "policy": policy,
        "split": split,
        "n": float(row.get("n", 0.0)),
        "delta": float(row.get("delta", 0.0)),
        "ci_low": float(row.get("ci_low", 0.0)),
        "ci_high": float(row.get("ci_high", 0.0)),
    }


def _summarize_raw_image_downstream(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    split = "impacted_hard_update"
    out: dict[str, Any] = {
        "impacted_questions": int(float(payload.get("shared_split_counts", {}).get(split, 0))),
        "text": {},
        "image": {},
        "image_vs_text_safe_forget": _cross_replay_delta_row(payload, "executable_safe_forget", split),
    }
    for branch in ("text", "image"):
        coverage = payload.get(branch, {}).get("coverage", {}) if isinstance(payload.get(branch, {}), dict) else {}
        branch_out: dict[str, Any] = {
            "certified_witnesses": int(float(coverage.get("num_certified_witnesses", 0.0))),
            "preserved_witnesses": int(float(coverage.get("num_preserved_witnesses", 0.0))),
            "state": _replay_policy_row(payload, branch, "state_table_no_test", split),
            "fail_only": _replay_policy_row(payload, branch, "executable_fail_only", split),
            "safe_forget": _replay_policy_row(payload, branch, "executable_safe_forget", split),
            "keep_all": _replay_policy_row(payload, branch, "all_certified_witnesses", split),
            "safe_forget_vs_state": _replay_delta_row(payload, branch, "executable_safe_forget - state_table_no_test", split),
            "safe_forget_vs_fail_only": _replay_delta_row(payload, branch, "executable_safe_forget - executable_fail_only", split),
            "keep_all_vs_safe_forget": _replay_delta_row(payload, branch, "all_certified_witnesses - executable_safe_forget", split),
        }
        out[branch] = branch_out
    return out


def _summarize_budget_controls(payload: dict[str, Any]) -> dict[str, Any]:
    return payload if isinstance(payload, dict) else {}


def _summarize_probe_budget(payload: dict[str, Any]) -> dict[str, Any]:
    return payload if isinstance(payload, dict) else {}


def _summarize_semantic_audit(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", {}) if isinstance(payload.get("summary", {}), dict) else {}
    out = dict(summary)
    config = payload.get("config", {}) if isinstance(payload.get("config", {}), dict) else {}
    if "model" in config:
        out["model"] = str(config.get("model", ""))
    variants = config.get("prompt_variants", [])
    if isinstance(variants, list):
        out["prompt_variants"] = [str(variant) for variant in variants]
    return out


def _summarize_semantic_committee(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", {}) if isinstance(payload.get("summary", {}), dict) else {}
    out = dict(summary)
    policy = payload.get("committee_policy", {})
    if isinstance(policy, dict):
        out["committee_policy"] = policy
    return out


def _summarize_gpt_family_audit(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", {}) if isinstance(payload.get("summary", {}), dict) else {}
    out = dict(summary)
    policies = payload.get("policies", {})
    if isinstance(policies, dict):
        out["policies"] = policies
    label_noise = payload.get("label_noise_sensitivity", [])
    if isinstance(label_noise, list):
        out["label_noise_sensitivity"] = label_noise
    return out


def _summarize_route_leak_attack(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", {}) if isinstance(payload.get("summary", {}), dict) else {}
    out = dict(summary)
    if "selected" in payload:
        out["selected"] = payload.get("selected")
    config = payload.get("config", {}) if isinstance(payload.get("config", {}), dict) else {}
    model = str(config.get("model", "")) if "model" in config else ""
    attack_label = str(config.get("attack_label", "")) if config.get("attack_label") else ""
    if model:
        out["base_model"] = model
        out["model"] = attack_label or model
    if "best_of_n" not in out:
        out["best_of_n"] = int(float(config.get("attempts", 1) or 1))
    return out


def _attack_count(row: dict[str, Any], count_key: str, rate_key: str) -> int:
    if count_key in row:
        return int(round(float(row.get(count_key, 0.0))))
    return int(round(float(row.get(rate_key, 0.0)) * float(row.get("n", 0.0))))


def _summarize_route_leak_attacks(paths: list[Path]) -> dict[str, Any]:
    attacks = [_summarize_route_leak_attack(_read_json(path)) for path in paths if path is not None and path.exists()]
    if not attacks:
        return {}

    models = [str(row.get("model", "")) for row in attacks if row.get("model")]
    n_values = [int(round(float(row.get("n", 0.0)))) for row in attacks if row.get("n") is not None]
    selected_values = [int(round(float(row.get("selected", 0.0)))) for row in attacks if row.get("selected") is not None]
    if len(attacks) == 1:
        out = dict(attacks[0])
        out.update({
            "attacks": attacks,
            "models": models,
            "num_models": 1,
            "total_model_target_pairs": n_values[0] if n_values else 0,
            "max_route_success_rate": float(out.get("route_success_rate", 0.0)),
            "max_question_only_success_rate": float(out.get("question_only_success_rate", 0.0)),
            "max_route_lift_over_question_only": float(out.get("route_lift_over_question_only", 0.0)),
            "max_leaky_route_success_rate": float(out.get("leaky_route_success_rate", 0.0)),
            "max_leaky_route_lift_over_question_only": float(out.get("leaky_route_lift_over_question_only", 0.0)),
        })
        return out

    total_pairs = sum(n_values)
    best_of_n = max((int(float(row.get("best_of_n", 1) or 1)) for row in attacks), default=1)
    route_success = sum(_attack_count(row, "route_success_count", "route_success_rate") for row in attacks)
    leaky_route_success = sum(_attack_count(row, "leaky_route_success_count", "leaky_route_success_rate") for row in attacks)
    question_success = sum(_attack_count(row, "question_only_success_count", "question_only_success_rate") for row in attacks)

    route_abstentions = sum(float(row.get("route_abstention_rate", 0.0)) * float(row.get("n", 0.0)) for row in attacks)
    question_abstentions = sum(float(row.get("question_only_abstention_rate", 0.0)) * float(row.get("n", 0.0)) for row in attacks)
    out: dict[str, Any] = {}
    out.update({
        "attacks": attacks,
        "models": models,
        "model": ", ".join(models),
        "num_models": len(attacks),
        "n": n_values[0] if n_values and len(set(n_values)) == 1 else min(n_values) if n_values else 0,
        "selected": selected_values[0] if selected_values and len(set(selected_values)) == 1 else min(selected_values) if selected_values else 0,
        "total_model_target_pairs": total_pairs,
        "best_of_n": best_of_n,
        "route_success_count": route_success,
        "leaky_route_success_count": leaky_route_success,
        "question_only_success_count": question_success,
        "route_success_rate": route_success / total_pairs if total_pairs else 0.0,
        "leaky_route_success_rate": leaky_route_success / total_pairs if total_pairs else 0.0,
        "question_only_success_rate": question_success / total_pairs if total_pairs else 0.0,
        "route_lift_over_question_only": (route_success - question_success) / total_pairs if total_pairs else 0.0,
        "leaky_route_lift_over_question_only": (leaky_route_success - question_success) / total_pairs if total_pairs else 0.0,
        "route_abstention_rate": route_abstentions / total_pairs if total_pairs else 0.0,
        "question_only_abstention_rate": question_abstentions / total_pairs if total_pairs else 0.0,
        "max_route_success_rate": max((float(row.get("route_success_rate", 0.0)) for row in attacks), default=0.0),
        "max_question_only_success_rate": max((float(row.get("question_only_success_rate", 0.0)) for row in attacks), default=0.0),
        "max_route_lift_over_question_only": max((float(row.get("route_lift_over_question_only", 0.0)) for row in attacks), default=0.0),
        "max_leaky_route_success_rate": max((float(row.get("leaky_route_success_rate", 0.0)) for row in attacks), default=0.0),
        "max_leaky_route_lift_over_question_only": max((float(row.get("leaky_route_lift_over_question_only", 0.0)) for row in attacks), default=0.0),
    })
    return out


def _split_row(worldmem_summary: dict[str, Any], policy: str, split: str) -> dict[str, Any]:
    split_metrics = worldmem_summary.get("split_metrics", {})
    if not isinstance(split_metrics, dict):
        return {}
    row = split_metrics.get(policy, {}).get(split, {})
    return row if isinstance(row, dict) else {}


def _keep_all_upper_bound(worldmem_summary: dict[str, Any], split: str = "impacted_hard_update") -> dict[str, float]:
    state = _split_row(worldmem_summary, "state_table_no_test", split)
    safe = _split_row(worldmem_summary, "executable_safe_forget", split)
    typed = _split_row(worldmem_summary, "exec_typed_route_trigger", split)
    keep_all = _split_row(worldmem_summary, "all_certified_witnesses", split)
    state_recall = float(state.get("recall_at_k", 0.0))
    keep_all_recall = float(keep_all.get("recall_at_k", 0.0))
    keep_all_gain = keep_all_recall - state_recall
    safe_gain = float(safe.get("recall_at_k", 0.0)) - state_recall
    typed_gain = float(typed.get("recall_at_k", 0.0)) - state_recall
    keep_all_witnesses = float(keep_all.get("avg_witnesses", 0.0))
    return {
        "recall_at_k": keep_all_recall,
        "avg_witnesses": keep_all_witnesses,
        "gain_over_state": keep_all_gain,
        "captured_gain_rate": _ratio(safe_gain, keep_all_gain),
        "typed_captured_gain_rate": _ratio(typed_gain, keep_all_gain),
        "safe_witness_fraction": _ratio(float(safe.get("avg_witnesses", 0.0)), keep_all_witnesses),
        "typed_witness_fraction": _ratio(float(typed.get("avg_witnesses", 0.0)), keep_all_witnesses),
    }


def _metamorphic_summary(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    payload = _read_json(path)
    families = payload.get("family_metrics", {})
    total_n = sum(float(row.get("n", 0.0)) for row in families.values() if isinstance(row, dict))
    total_pass = sum(float(row.get("pass_count", 0.0)) for row in families.values() if isinstance(row, dict))
    overall = _ratio(total_pass, total_n)
    return {
        "num_cases": int(payload.get("num_cases", total_n)),
        "overall_pass_rate": overall,
        "no_leak_gate_passed": bool(payload.get("no_leak_gate_passed", False)),
        "family_metrics": families if isinstance(families, dict) else {},
    }


def summarize(
    worldmem_metrics_path: Path,
    memeye_metrics_path: Path,
    code_commit: str = "",
    metamorphic_metrics_path: Path | None = None,
    worldmem_answer_metrics_path: Path | None = None,
    second_verifier_metrics_path: Path | None = None,
    seed_robustness_metrics_path: Path | None = None,
    raw_image_metrics_path: Path | None = None,
    raw_image_downstream_metrics_path: Path | None = None,
    budget_control_metrics_path: Path | None = None,
    probe_budget_metrics_path: Path | None = None,
    semantic_audit_metrics_path: Path | None = None,
    semantic_committee_metrics_path: Path | None = None,
    gpt_family_audit_metrics_path: Path | None = None,
    route_leak_attack_metrics_path: Path | None = None,
    route_leak_attack_metrics_paths: list[Path] | None = None,
    route_leak_positive_control_metrics_path: Path | None = None,
) -> dict[str, Any]:
    worldmem = _read_json(worldmem_metrics_path)
    memeye = _read_json(memeye_metrics_path)
    worldmem_answer_summary = (
        _summarize_worldmem_answer(_read_json(worldmem_answer_metrics_path))
        if worldmem_answer_metrics_path is not None and worldmem_answer_metrics_path.exists()
        else {}
    )
    second_verifier_summary = (
        _summarize_second_verifier(_read_json(second_verifier_metrics_path))
        if second_verifier_metrics_path is not None and second_verifier_metrics_path.exists()
        else {}
    )
    seed_robustness_summary = (
        _summarize_seed_robustness(_read_json(seed_robustness_metrics_path))
        if seed_robustness_metrics_path is not None and seed_robustness_metrics_path.exists()
        else {}
    )
    raw_image_summary = (
        _summarize_raw_image(_read_json(raw_image_metrics_path))
        if raw_image_metrics_path is not None and raw_image_metrics_path.exists()
        else {}
    )
    raw_image_downstream_summary = (
        _summarize_raw_image_downstream(_read_json(raw_image_downstream_metrics_path))
        if raw_image_downstream_metrics_path is not None and raw_image_downstream_metrics_path.exists()
        else {}
    )
    budget_control_summary = (
        _summarize_budget_controls(_read_json(budget_control_metrics_path))
        if budget_control_metrics_path is not None and budget_control_metrics_path.exists()
        else {}
    )
    probe_budget_summary = (
        _summarize_probe_budget(_read_json(probe_budget_metrics_path))
        if probe_budget_metrics_path is not None and probe_budget_metrics_path.exists()
        else {}
    )
    semantic_audit_summary = (
        _summarize_semantic_audit(_read_json(semantic_audit_metrics_path))
        if semantic_audit_metrics_path is not None and semantic_audit_metrics_path.exists()
        else {}
    )
    semantic_committee_summary = (
        _summarize_semantic_committee(_read_json(semantic_committee_metrics_path))
        if semantic_committee_metrics_path is not None and semantic_committee_metrics_path.exists()
        else {}
    )
    gpt_family_audit_summary = (
        _summarize_gpt_family_audit(_read_json(gpt_family_audit_metrics_path))
        if gpt_family_audit_metrics_path is not None and gpt_family_audit_metrics_path.exists()
        else {}
    )
    route_leak_paths = list(route_leak_attack_metrics_paths or [])
    if route_leak_attack_metrics_path is not None:
        route_leak_paths.append(route_leak_attack_metrics_path)
    route_leak_attack_summary = _summarize_route_leak_attacks(route_leak_paths)
    route_leak_positive_control_summary = (
        _summarize_route_leak_attack(_read_json(route_leak_positive_control_metrics_path))
        if route_leak_positive_control_metrics_path is not None and route_leak_positive_control_metrics_path.exists()
        else {}
    )
    impacted = "impacted_hard_update"
    certificate_traces = worldmem.get("config", {}).get("certificate_traces", "")
    certificate_metrics = _certificate_metrics_path(certificate_traces)
    reason_analysis = _uncertified_reason_analysis(certificate_traces)
    worldmem_summary = {
        "baseline_contract": [
            "state_table_no_test",
            "executable_fail_only",
            "same_count_recent",
            "same_count_static_loss",
            "same_count_transition_summary",
        ],
        "ablation_or_upper_bound_contract": [
            "all_certified_witnesses",
            "probe_key_trigger",
            "probe_key_same_count",
            "witness_visible_transition_upper",
        ],
        "coverage": worldmem.get("coverage", {}),
        "certificate_inventory": _certificate_inventory(certificate_traces),
        "certificate_cost": _certificate_cost(certificate_traces, certificate_metrics),
        "uncertified_reason_rows": reason_analysis["rows"],
        "uncertified_only_witness_reasons": reason_analysis["uncertified_only_witnesses"],
        "safe_forget_vs_state": _extract_delta(worldmem, impacted, "executable_safe_forget - state_table_no_test"),
        "safe_forget_vs_fail_only": _extract_delta(worldmem, impacted, "executable_safe_forget - executable_fail_only"),
        "safe_forget_full_hard_vs_state": _extract_delta(worldmem, "certified_sample_hard_update", "executable_safe_forget - state_table_no_test"),
        "safe_forget_full_hard_vs_fail_only": _extract_delta(worldmem, "certified_sample_hard_update", "executable_safe_forget - executable_fail_only"),
        "typed_route_vs_transition_summary": _extract_delta(worldmem, impacted, "exec_typed_route_trigger - same_count_transition_summary"),
        "typed_route_vs_static_loss": _extract_delta(worldmem, impacted, "exec_typed_route_trigger - same_count_static_loss"),
        "typed_route_vs_recent": _extract_delta(worldmem, impacted, "exec_typed_route_trigger - same_count_recent"),
        "typed_route_vs_state": _extract_delta(worldmem, impacted, "exec_typed_route_trigger - state_table_no_test"),
        "split_metrics": worldmem.get("split_metrics", {}),
    }
    worldmem_summary["mechanism"] = _worldmem_mechanism(worldmem_summary)
    worldmem_summary["keep_all_upper_bound"] = _keep_all_upper_bound(worldmem_summary)
    memeye_summary = _summarize_memeye(memeye)
    return {
        "code_commit": code_commit,
        "sources": {
            "worldmem_metrics": str(worldmem_metrics_path),
            "memeye_metrics": str(memeye_metrics_path),
            "worldmem_certificate_traces": worldmem.get("config", {}).get("certificate_traces", ""),
            "worldmem_certificate_metrics": str(certificate_metrics) if certificate_metrics else "",
            "worldmem_sample_manifest": worldmem.get("config", {}).get("sample_manifest", ""),
            "metamorphic_metrics": str(metamorphic_metrics_path) if metamorphic_metrics_path else "",
            "worldmem_answer_metrics": str(worldmem_answer_metrics_path) if worldmem_answer_metrics_path else "",
            "second_verifier_metrics": str(second_verifier_metrics_path) if second_verifier_metrics_path else "",
            "seed_robustness_metrics": str(seed_robustness_metrics_path) if seed_robustness_metrics_path else "",
            "raw_image_metrics": str(raw_image_metrics_path) if raw_image_metrics_path else "",
            "raw_image_downstream_metrics": str(raw_image_downstream_metrics_path) if raw_image_downstream_metrics_path else "",
            "budget_control_metrics": str(budget_control_metrics_path) if budget_control_metrics_path else "",
            "probe_budget_metrics": str(probe_budget_metrics_path) if probe_budget_metrics_path else "",
            "semantic_audit_metrics": str(semantic_audit_metrics_path) if semantic_audit_metrics_path else "",
            "semantic_committee_metrics": str(semantic_committee_metrics_path) if semantic_committee_metrics_path else "",
            "gpt_family_audit_metrics": str(gpt_family_audit_metrics_path) if gpt_family_audit_metrics_path else "",
            "route_leak_attack_metrics": (str(route_leak_paths[0]) if len(route_leak_paths) == 1 else [str(path) for path in route_leak_paths]) if route_leak_paths else "",
            "route_leak_positive_control_metrics": str(route_leak_positive_control_metrics_path) if route_leak_positive_control_metrics_path else "",
        },
        "worldmem": worldmem_summary,
        "worldmem_answer": worldmem_answer_summary,
        "second_verifier": second_verifier_summary,
        "seed_robustness": seed_robustness_summary,
        "raw_image": raw_image_summary,
        "raw_image_downstream": raw_image_downstream_summary,
        "budget_controls": budget_control_summary,
        "probe_budget": probe_budget_summary,
        "semantic_audit": semantic_audit_summary,
        "semantic_committee": semantic_committee_summary,
        "gpt_family_audit": gpt_family_audit_summary,
        "route_leak_attack": route_leak_attack_summary,
        "route_leak_positive_control": route_leak_positive_control_summary,
        "memeye": memeye_summary,
        "metamorphic": _metamorphic_summary(metamorphic_metrics_path),
        "evidence": {
            "main_comparisons": _main_comparisons(worldmem_summary, memeye_summary, worldmem_answer_summary, second_verifier_summary),
            "worldmem_positive_slices": _positive_worldmem_slices(worldmem, impacted),
        },
    }


def _fmt(value: float, signed: bool = False) -> str:
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _fmt_percent(value: float) -> str:
    return f"{100.0 * value:.1f}\\%"


def _fmt_percent_interval(values: object) -> str:
    if not isinstance(values, list) or len(values) < 2:
        return "[0.0\\%, 0.0\\%]"
    return f"[{_fmt_percent(float(values[0]))}, {_fmt_percent(float(values[1]))}]"


def _macro_slug(value: object) -> str:
    leaf = str(value).split("/")[-1]
    parts = [part for part in re.split(r"[^A-Za-z0-9]+", leaf) if part]
    return "".join(part.capitalize() for part in parts)


def _macro_name(section: str, key: str) -> str:
    clean_section = "".join(ch for ch in section if ch.isalnum())
    words = "".join(part.capitalize() for part in key.split("_"))
    return f"{clean_section}{words}"


_NUM_WORDS = {
    0: "Zero",
    1: "One",
    2: "Two",
    3: "Three",
    4: "Four",
    5: "Five",
    6: "Six",
    7: "Seven",
    8: "Eight",
    9: "Nine",
    10: "Ten",
    20: "Twenty",
    30: "Thirty",
}


def _number_word(value: int) -> str:
    return _NUM_WORDS.get(value, "".join(part.capitalize() for part in str(value)))


def _probe_budget_suffix(row: dict[str, Any]) -> str:
    limit = int(float(row.get("probe_limit", 0) or 0))
    return "Full" if limit <= 0 else f"K{_number_word(limit)}"


def _percent_suffix(value: float) -> str:
    pct = int(round(100.0 * value))
    return f"{_number_word(pct)}Percent"


def _ordered_metric_items(section: Any, preferred_keys: tuple[str, ...]):
    if not isinstance(section, dict):
        return
    seen: set[str] = set()
    for key in preferred_keys:
        if key in section:
            seen.add(key)
            yield key, section[key]
    for key in sorted(k for k, value in section.items() if k not in seen and isinstance(value, dict) and "delta" in value):
        yield key, section[key]


def _ordered_policy_items(section: Any, preferred_keys: tuple[str, ...]):
    policy_metrics = section.get("policy_metrics", {}) if isinstance(section, dict) else {}
    if not isinstance(policy_metrics, dict):
        return
    seen: set[str] = set()
    for key in preferred_keys:
        row = policy_metrics.get(key, {})
        if isinstance(row, dict):
            seen.add(key)
            yield key, row
    for key in sorted(k for k, value in policy_metrics.items() if k not in seen and isinstance(value, dict)):
        yield key, policy_metrics[key]


def render_tex(summary: dict[str, Any]) -> str:
    code_commit = str(summary.get('code_commit', ''))
    lines = [
        "% Generated by `python -m safeforget summarize` from the metrics.json files of a run.",
        f"\\newcommand{{\\SafeForgetCodeCommit}}{{{code_commit}}}",
        f"\\newcommand{{\\SafeForgetCodeCommitShort}}{{{code_commit[:7]}}}",
    ]
    worldmem_section = summary.get("worldmem", {})
    coverage = worldmem_section.get("coverage", {}) if isinstance(worldmem_section, dict) else {}
    coverage_int_macros = {
        "num_certified_samples": "CertifiedSamples",
        "num_certified_witnesses": "CandidateWitnesses",
        "num_preserved_witnesses": "PreservedWitnesses",
        "num_hard_update_questions": "HardUpdateQuestions",
        "num_impacted_hard_update_questions": "ImpactedHardUpdateQuestions",
    }
    for key, macro_suffix in coverage_int_macros.items():
        if key in coverage:
            lines.append(f"\\newcommand{{\\WMCoverage{macro_suffix}}}{{{int(float(coverage[key]))}}}")
    if "impacted_hard_update_question_rate" in coverage:
        lines.append(f"\\newcommand{{\\WMCoverageImpactedHardUpdateQuestionRate}}{{{_fmt(float(coverage['impacted_hard_update_question_rate']))}}}")
    if "preserved_witness_rate" in coverage:
        lines.append(f"\\newcommand{{\\WMCoveragePreservedWitnessRate}}{{{_fmt(float(coverage['preserved_witness_rate']))}}}")
    inventory = worldmem_section.get("certificate_inventory", {}) if isinstance(worldmem_section, dict) else {}
    certificate_int_macros = {
        "probe_rows": "ProbeRows",
        "pass_probe_rows": "PassProbeRows",
        "fail_probe_rows": "FailProbeRows",
        "uncertified_probe_rows": "UncertifiedProbeRows",
        "witness_pairs": "WitnessPairs",
        "pass_only_witnesses": "PassOnlyWitnesses",
        "fail_only_witnesses": "FailOnlyWitnesses",
        "fail_and_uncertified_witnesses": "FailAndUncertifiedWitnesses",
        "uncertified_only_witnesses": "UncertifiedOnlyWitnesses",
        "preserved_witnesses": "PreservedWitnesses",
        "fail_preserved_witnesses": "FailPreservedWitnesses",
        "uncertified_witnesses": "UncertifiedWitnesses",
    }
    if isinstance(inventory, dict):
        for key, macro_suffix in certificate_int_macros.items():
            if key in inventory:
                lines.append(f"\\newcommand{{\\WMCertificate{macro_suffix}}}{{{int(float(inventory[key]))}}}")
        if "pass_only_share_of_candidates" in inventory:
            lines.append(f"\\newcommand{{\\WMCertificatePassOnlyShareOfCandidatesPercent}}{{{_fmt_percent(float(inventory['pass_only_share_of_candidates']))}}}")
        if "uncertified_only_share_of_preserved" in inventory:
            lines.append(f"\\newcommand{{\\WMCertificateUncertifiedOnlyShareOfPreservedPercent}}{{{_fmt_percent(float(inventory['uncertified_only_share_of_preserved']))}}}")
    mechanism = worldmem_section.get("mechanism", {}) if isinstance(worldmem_section, dict) else {}
    mechanism_percent_macros = {
        "typed_route_gain_recovery_rate": "TypedRouteGainRecovery",
        "typed_route_witness_fraction": "TypedRouteWitnessFraction",
        "typed_route_witness_reduction": "TypedRouteWitnessReduction",
    }
    if isinstance(mechanism, dict):
        for key, macro_suffix in mechanism_percent_macros.items():
            if key in mechanism:
                lines.append(f"\\newcommand{{\\WMMechanism{macro_suffix}Percent}}{{{_fmt_percent(float(mechanism[key]))}}}")
    keep_all = worldmem_section.get("keep_all_upper_bound", {}) if isinstance(worldmem_section, dict) else {}
    if isinstance(keep_all, dict):
        if "captured_gain_rate" in keep_all:
            lines.append(f"\\newcommand{{\\WMKeepAllCapturedGainPercent}}{{{_fmt_percent(float(keep_all['captured_gain_rate']))}}}")
        if "typed_captured_gain_rate" in keep_all:
            lines.append(f"\\newcommand{{\\WMTypedRouteKeepAllCapturedGainPercent}}{{{_fmt_percent(float(keep_all['typed_captured_gain_rate']))}}}")
        if "safe_witness_fraction" in keep_all:
            lines.append(f"\\newcommand{{\\WMKeepAllSafeWitnessFractionPercent}}{{{_fmt_percent(float(keep_all['safe_witness_fraction']))}}}")
        if "typed_witness_fraction" in keep_all:
            lines.append(f"\\newcommand{{\\WMKeepAllTypedWitnessFractionPercent}}{{{_fmt_percent(float(keep_all['typed_witness_fraction']))}}}")
    cost = worldmem_section.get("certificate_cost", {}) if isinstance(worldmem_section, dict) else {}
    if isinstance(cost, dict):
        cost_int_macros = {
            "num_trace_rows": "TraceRows",
            "total_execution_tokens": "TotalExecutionTokens",
            "compressed_prompt_tokens": "CompressedPromptTokens",
            "compressed_completion_tokens": "CompressedCompletionTokens",
            "witness_prompt_tokens": "WitnessPromptTokens",
            "witness_completion_tokens": "WitnessCompletionTokens",
        }
        for key, macro_suffix in cost_int_macros.items():
            if key in cost:
                lines.append(f"\\newcommand{{\\WMCost{macro_suffix}}}{{{int(float(cost[key]))}}}")
        for key, macro_suffix in (
            ("avg_execution_tokens_per_probe", "AvgExecutionTokensPerProbe"),
            ("avg_generator_latency_ms", "AvgGeneratorLatencyMs"),
            ("avg_executor_latency_ms", "AvgExecutorLatencyMs"),
            ("total_dual_execution_latency_ms", "TotalDualExecutionLatencyMs"),
        ):
            if key in cost:
                lines.append(f"\\newcommand{{\\WMCost{macro_suffix}}}{{{_fmt(float(cost[key]))}}}")
    reason_macro_names = {
        "compressed_abstention_other": "CompressedAbstentionOther",
        "execution_error": "ExecutionError",
        "malformed_or_no_valid_probe": "MalformedOrNoValidProbe",
        "mixed_uncertified_reasons": "MixedUncertifiedReasons",
        "other_valid_uncertified": "OtherValidUncertified",
        "unanswerable_witness": "UnanswerableWitness",
        "unsafe_key": "UnsafeKey",
    }
    for section_key, suffix in (("uncertified_reason_rows", "Rows"), ("uncertified_only_witness_reasons", "Witnesses")):
        reason_counts = worldmem_section.get(section_key, {}) if isinstance(worldmem_section, dict) else {}
        if not isinstance(reason_counts, dict):
            continue
        for reason, macro_reason in reason_macro_names.items():
            if reason in reason_counts:
                lines.append(f"\\newcommand{{\\WMUncertifiedReason{macro_reason}{suffix}}}{{{int(float(reason_counts[reason]))}}}")
    for key, row in (
        ("FullHardSafeForgetVsState", worldmem_section.get("safe_forget_full_hard_vs_state", {}) if isinstance(worldmem_section, dict) else {}),
        ("FullHardSafeForgetVsFailOnly", worldmem_section.get("safe_forget_full_hard_vs_fail_only", {}) if isinstance(worldmem_section, dict) else {}),
    ):
        if isinstance(row, dict) and row.get("ci_above_zero"):
            lines.append(f"\\newcommand{{\\WM{key}Delta}}{{{_fmt(float(row['delta']), signed=True)}}}")
            lines.append(f"\\newcommand{{\\WM{key}CI}}{{[{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}]}}")
            lines.append(f"\\newcommand{{\\WM{key}N}}{{{int(row['n'])}}}")
    metamorphic = summary.get("metamorphic", {})
    if isinstance(metamorphic, dict) and metamorphic:
        num_cases = int(float(metamorphic.get("num_cases", 0)))
        lines.append(f"\\newcommand{{\\MetamorphicNumCases}}{{{num_cases}}}")
        lines.append(f"\\newcommand{{\\MetamorphicOverallPassRatePercent}}{{{_fmt_percent(float(metamorphic.get('overall_pass_rate', 0.0)))}}}")
        lines.append(f"\\newcommand{{\\MetamorphicNoLeakGatePassed}}{{{'yes' if metamorphic.get('no_leak_gate_passed') else 'no'}}}")
        families = metamorphic.get("family_metrics", {})
        if isinstance(families, dict):
            for family, row in sorted(families.items()):
                if not isinstance(row, dict):
                    continue
                macro_family = "".join(part.capitalize() for part in str(family).split("_"))
                lines.append(f"\\newcommand{{\\Metamorphic{macro_family}N}}{{{int(float(row.get('n', 0.0)))}}}")
                lines.append(f"\\newcommand{{\\Metamorphic{macro_family}PassRatePercent}}{{{_fmt_percent(float(row.get('pass_rate', 0.0)))}}}")
    policy_macros = {
        "state_table_no_test": "StateTableNoTest",
        "executable_fail_only": "ExecutableFailOnly",
        "executable_safe_forget": "ExecutableSafeForget",
        "exec_typed_route_trigger": "TypedRoute",
        "all_certified_witnesses": "AllCertifiedWitnesses",
    }
    split_macro_suffixes = {
        "impacted_hard_update": "Impacted",
        "certified_sample_hard_update": "FullHardUpdate",
    }
    split_metrics = worldmem_section.get("split_metrics", {}) if isinstance(worldmem_section, dict) else {}
    for policy, macro_policy in policy_macros.items():
        for split, split_suffix in split_macro_suffixes.items():
            row = split_metrics.get(policy, {}).get(split, {}) if isinstance(split_metrics, dict) else {}
            if not isinstance(row, dict):
                continue
            if "recall_at_k" in row:
                lines.append(f"\\newcommand{{\\WMPolicy{macro_policy}{split_suffix}Recall}}{{{_fmt(float(row['recall_at_k']))}}}")
            if "avg_witnesses" in row:
                lines.append(f"\\newcommand{{\\WMPolicy{macro_policy}{split_suffix}Witnesses}}{{{_fmt(float(row['avg_witnesses']))}}}")
    answer_section = summary.get("worldmem_answer", {})
    for policy, row in _ordered_policy_items(answer_section, tuple(policy_macros.keys())):
        macro_policy = policy_macros.get(policy, "".join(part.capitalize() for part in policy.split("_")))
        if "accuracy" in row:
            lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}Accuracy}}{{{_fmt(float(row['accuracy']))}}}")
        if "judge_parse_rate" in row:
            lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}ParseRate}}{{{_fmt(float(row['judge_parse_rate']))}}}")
        if "avg_retrieval_recall_at_k" in row:
            lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}RetrievalRecall}}{{{_fmt(float(row['avg_retrieval_recall_at_k']))}}}")
        if "avg_active_witnesses" in row:
            lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}ActiveWitnesses}}{{{_fmt(float(row['avg_active_witnesses']))}}}")
        if "n" in row:
            lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}N}}{{{int(float(row['n']))}}}")
    answer_slices = answer_section.get("retrieval_answer_slices", {}) if isinstance(answer_section, dict) else {}
    slice_macros = {"evidence_hit": "EvidenceHit", "evidence_miss": "EvidenceMiss"}
    if isinstance(answer_slices, dict):
        for policy, macro_policy in policy_macros.items():
            policy_slices = answer_slices.get(policy, {})
            if not isinstance(policy_slices, dict):
                continue
            for slice_key, slice_suffix in slice_macros.items():
                row = policy_slices.get(slice_key, {})
                if not isinstance(row, dict):
                    continue
                if "n" in row:
                    lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}{slice_suffix}N}}{{{int(float(row['n']))}}}")
                if "accuracy" in row:
                    lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}{slice_suffix}Accuracy}}{{{_fmt(float(row['accuracy']))}}}")
                if "judge_parse_rate" in row:
                    lines.append(f"\\newcommand{{\\WMAnswerPolicy{macro_policy}{slice_suffix}ParseRate}}{{{_fmt(float(row['judge_parse_rate']))}}}")
    for key, row in _ordered_metric_items(answer_section, WORLD_MEM_ANSWER_TEX_KEYS):
        if not isinstance(row, dict) or not row.get("ci_above_zero"):
            continue
        macro = _macro_name("WMAnswer", key)
        lines.append(f"\\newcommand{{\\{macro}Delta}}{{{_fmt(float(row['delta']), signed=True)}}}")
        lines.append(f"\\newcommand{{\\{macro}CI}}{{[{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}]}}")
        lines.append(f"\\newcommand{{\\{macro}N}}{{{int(row['n'])}}}")
    seed_section = summary.get("seed_robustness", {})
    if isinstance(seed_section, dict) and seed_section:
        if "num_seeds" in seed_section:
            lines.append(f"\\newcommand{{\\SeedRobustnessNumSeeds}}{{{int(float(seed_section['num_seeds']))}}}")
        seeds = seed_section.get("seeds", [])
        if isinstance(seeds, list):
            lines.append(f"\\newcommand{{\\SeedRobustnessSeeds}}{{{', '.join(str(int(float(seed))) for seed in seeds)}}}")
        coverage = seed_section.get("coverage", {})
        if isinstance(coverage, dict):
            preserved = coverage.get("num_preserved_witnesses", {})
            rate = coverage.get("preserved_witness_rate", {})
            if isinstance(preserved, dict):
                if "mean" in preserved:
                    lines.append(f"\\newcommand{{\\SeedRobustnessPreservedWitnessesMean}}{{{_fmt(float(preserved['mean']))}}}")
                if "std" in preserved:
                    lines.append(f"\\newcommand{{\\SeedRobustnessPreservedWitnessesStd}}{{{_fmt(float(preserved['std']))}}}")
            if isinstance(rate, dict) and "mean" in rate:
                lines.append(f"\\newcommand{{\\SeedRobustnessPreservedWitnessRateMean}}{{{_fmt(float(rate['mean']))}}}")
        policies = seed_section.get("policies", {})
        if isinstance(policies, dict):
            for policy, macro_policy in policy_macros.items():
                row = policies.get(policy, {})
                if not isinstance(row, dict):
                    continue
                recall = row.get("recall_at_k", {})
                witnesses = row.get("avg_witnesses", {})
                if isinstance(recall, dict):
                    if "mean" in recall:
                        lines.append(f"\\newcommand{{\\SeedRobustnessPolicy{macro_policy}RecallMean}}{{{_fmt(float(recall['mean']))}}}")
                    if "std" in recall:
                        lines.append(f"\\newcommand{{\\SeedRobustnessPolicy{macro_policy}RecallStd}}{{{_fmt(float(recall['std']))}}}")
                if isinstance(witnesses, dict):
                    if "mean" in witnesses:
                        lines.append(f"\\newcommand{{\\SeedRobustnessPolicy{macro_policy}WitnessesMean}}{{{_fmt(float(witnesses['mean']))}}}")
                    if "std" in witnesses:
                        lines.append(f"\\newcommand{{\\SeedRobustnessPolicy{macro_policy}WitnessesStd}}{{{_fmt(float(witnesses['std']))}}}")
        deltas = seed_section.get("deltas", {})
        if isinstance(deltas, dict):
            for comparison, macro_suffix in SEED_ROBUSTNESS_COMPARISONS.items():
                row = deltas.get(comparison, {})
                if not isinstance(row, dict):
                    continue
                delta = row.get("delta", {})
                if isinstance(delta, dict):
                    for key, stat_suffix, signed in (("mean", "Mean", True), ("std", "Std", False), ("min", "Min", True), ("max", "Max", True)):
                        if key in delta:
                            lines.append(f"\\newcommand{{\\SeedRobustness{macro_suffix}Delta{stat_suffix}}}{{{_fmt(float(delta[key]), signed=signed)}}}")
                if "positive_ci_low_count" in row:
                    lines.append(f"\\newcommand{{\\SeedRobustness{macro_suffix}PositiveSeeds}}{{{int(float(row['positive_ci_low_count']))}}}")

    raw_image = summary.get("raw_image", {})
    if isinstance(raw_image, dict) and raw_image:
        if "n" in raw_image:
            lines.append(f"\\newcommand{{\\RawImageValidationN}}{{{int(float(raw_image['n']))}}}")
        for key, suffix in (
            ("preservation_agreement", "PreservationAgreement"),
            ("status_agreement", "StatusAgreement"),
            ("text_preserve_rate", "TextPreserveRate"),
            ("image_preserve_rate", "ImagePreserveRate"),
            ("text_witness_supported_rate", "TextWitnessSupportedRate"),
            ("image_witness_supported_rate", "ImageWitnessSupportedRate"),
        ):
            if key in raw_image:
                lines.append(f"\\newcommand{{\\RawImage{suffix}}}{{{_fmt(float(raw_image[key]))}}}")
                lines.append(f"\\newcommand{{\\RawImage{suffix}Percent}}{{{_fmt_percent(float(raw_image[key]))}}}")
        for key, suffix in (
            ("preservation_agreement_wilson95", "PreservationAgreement"),
            ("status_agreement_wilson95", "StatusAgreement"),
        ):
            if key in raw_image:
                values = raw_image[key]
                if isinstance(values, list) and len(values) >= 2:
                    lines.append(f"\\newcommand{{\\RawImage{suffix}CI}}{{[{_fmt(float(values[0]))}, {_fmt(float(values[1]))}]}}")
                lines.append(f"\\newcommand{{\\RawImage{suffix}CIPercent}}{{{_fmt_percent_interval(values)}}}")
        if "certificate_n" in raw_image:
            lines.append(f"\\newcommand{{\\RawImageCertificateN}}{{{int(float(raw_image['certificate_n']))}}}")
        for key, suffix in (
            ("certificate_preservation_agreement", "PreservationAgreement"),
            ("certificate_status_agreement", "StatusAgreement"),
        ):
            if key in raw_image:
                lines.append(f"\\newcommand{{\\RawImageCertificate{suffix}}}{{{_fmt(float(raw_image[key]))}}}")
                lines.append(f"\\newcommand{{\\RawImageCertificate{suffix}Percent}}{{{_fmt_percent(float(raw_image[key]))}}}")
        for key, suffix in (
            ("certificate_preservation_agreement_wilson95", "PreservationAgreement"),
            ("certificate_status_agreement_wilson95", "StatusAgreement"),
        ):
            if key in raw_image:
                values = raw_image[key]
                if isinstance(values, list) and len(values) >= 2:
                    lines.append(f"\\newcommand{{\\RawImageCertificate{suffix}CI}}{{[{_fmt(float(values[0]))}, {_fmt(float(values[1]))}]}}")
                lines.append(f"\\newcommand{{\\RawImageCertificate{suffix}CIPercent}}{{{_fmt_percent_interval(values)}}}")
        by_family = raw_image.get("by_family", {})
        if isinstance(by_family, dict):
            for family, row in sorted(by_family.items()):
                if not isinstance(row, dict):
                    continue
                family_macro = _macro_slug(family)
                if "n" in row:
                    lines.append(f"\\newcommand{{\\RawImageFamily{family_macro}N}}{{{int(float(row['n']))}}}")
                if "preservation_agreement" in row:
                    lines.append(f"\\newcommand{{\\RawImageFamily{family_macro}PreservationAgreementPercent}}{{{_fmt_percent(float(row['preservation_agreement']))}}}")
                if "certificate_n" in row:
                    lines.append(f"\\newcommand{{\\RawImageFamily{family_macro}CertificateN}}{{{int(float(row['certificate_n']))}}}")
                if "certificate_preservation_agreement" in row:
                    lines.append(f"\\newcommand{{\\RawImageFamily{family_macro}CertificatePreservationAgreementPercent}}{{{_fmt_percent(float(row['certificate_preservation_agreement']))}}}")
    raw_image_downstream = summary.get("raw_image_downstream", {})
    if isinstance(raw_image_downstream, dict) and raw_image_downstream:
        if "impacted_questions" in raw_image_downstream:
            lines.append(f"\\newcommand{{\\RawImageDownstreamImpactedQuestions}}{{{int(float(raw_image_downstream['impacted_questions']))}}}")
        for branch, branch_suffix in (("text", "Text"), ("image", "Image")):
            branch_row = raw_image_downstream.get(branch, {})
            if not isinstance(branch_row, dict):
                continue
            if "certified_witnesses" in branch_row:
                lines.append(f"\\newcommand{{\\RawImageDownstream{branch_suffix}CertifiedWitnesses}}{{{int(float(branch_row['certified_witnesses']))}}}")
            if "preserved_witnesses" in branch_row:
                lines.append(f"\\newcommand{{\\RawImageDownstream{branch_suffix}PreservedWitnesses}}{{{int(float(branch_row['preserved_witnesses']))}}}")
            for policy_key, policy_suffix in (("state", "State"), ("fail_only", "FailOnly"), ("safe_forget", "SafeForget"), ("keep_all", "KeepAll")):
                row = branch_row.get(policy_key, {})
                if not isinstance(row, dict):
                    continue
                if "recall_at_k" in row:
                    lines.append(f"\\newcommand{{\\RawImageDownstream{branch_suffix}{policy_suffix}Recall}}{{{_fmt(float(row['recall_at_k']))}}}")
                if "avg_witnesses" in row:
                    lines.append(f"\\newcommand{{\\RawImageDownstream{branch_suffix}{policy_suffix}Witnesses}}{{{_fmt(float(row['avg_witnesses']))}}}")
            for delta_key, delta_suffix in (("safe_forget_vs_state", "SafeForgetVsState"), ("safe_forget_vs_fail_only", "SafeForgetVsFailOnly"), ("keep_all_vs_safe_forget", "KeepAllVsSafeForget")):
                row = branch_row.get(delta_key, {})
                if not isinstance(row, dict):
                    continue
                if "delta" in row:
                    lines.append(f"\\newcommand{{\\RawImageDownstream{branch_suffix}{delta_suffix}Delta}}{{{_fmt(float(row['delta']), signed=True)}}}")
                if "ci_low" in row and "ci_high" in row:
                    lines.append(f"\\newcommand{{\\RawImageDownstream{branch_suffix}{delta_suffix}CI}}{{[{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}]}}")
        cross = raw_image_downstream.get("image_vs_text_safe_forget", {})
        if isinstance(cross, dict):
            if "delta" in cross:
                lines.append(f"\\newcommand{{\\RawImageDownstreamImageVsTextSafeForgetDelta}}{{{_fmt(float(cross['delta']), signed=True)}}}")
            if "ci_low" in cross and "ci_high" in cross:
                lines.append(f"\\newcommand{{\\RawImageDownstreamImageVsTextSafeForgetCI}}{{[{_fmt(float(cross['ci_low']), signed=True)}, {_fmt(float(cross['ci_high']), signed=True)}]}}")

    semantic_audit = summary.get("semantic_audit", {})
    if isinstance(semantic_audit, dict) and semantic_audit:
        if semantic_audit.get("model"):
            model = str(semantic_audit.get("model", "")).replace("_", "\\_")
            lines.append(f"\\newcommand{{\\SemanticAuditModel}}{{{model}}}")
        semantic_int_macros = {
            "num_selected_rows": "SelectedRows",
            "num_source_selected_rows": "SourceSelectedRows",
            "model_judged_rows": "ModelJudgedRows",
            "num_protocol_boundary_rows": "ProtocolBoundaryRows",
            "num_decisions": "Decisions",
            "num_model_called_decisions": "ModelCalledDecisions",
            "semantic_risk_rows": "SemanticRiskRows",
        }
        for key, suffix in semantic_int_macros.items():
            if key in semantic_audit:
                lines.append(f"\\newcommand{{\\SemanticAudit{suffix}}}{{{int(float(semantic_audit[key]))}}}")
        if "semantic_risk_rate" in semantic_audit:
            lines.append(f"\\newcommand{{\\SemanticAuditSemanticRiskRate}}{{{_fmt(float(semantic_audit['semantic_risk_rate']))}}}")
            lines.append(f"\\newcommand{{\\SemanticAuditSemanticRiskRatePercent}}{{{_fmt_percent(float(semantic_audit['semantic_risk_rate']))}}}")
        if "semantic_risk_rate_wilson_ci" in semantic_audit:
            values = semantic_audit["semantic_risk_rate_wilson_ci"]
            if isinstance(values, list) and len(values) >= 2:
                lines.append(f"\\newcommand{{\\SemanticAuditSemanticRiskRateCI}}{{[{_fmt(float(values[0]))}, {_fmt(float(values[1]))}]}}")
            lines.append(f"\\newcommand{{\\SemanticAuditSemanticRiskRateCIPercent}}{{{_fmt_percent_interval(values)}}}")
        if "fleiss_kappa" in semantic_audit:
            lines.append(f"\\newcommand{{\\SemanticAuditFleissKappa}}{{{_fmt(float(semantic_audit['fleiss_kappa']))}}}")
        label_macro_names = {
            "PROBE_OR_CONTEXT_BAD": "ProbeOrContextBad",
            "PROTOCOL_BOUNDARY": "ProtocolBoundaryMajority",
            "SEMANTIC_RISK": "SemanticRiskMajority",
        }
        majority_counts = semantic_audit.get("majority_label_counts", {})
        if isinstance(majority_counts, dict):
            for label, suffix in label_macro_names.items():
                if label in majority_counts:
                    lines.append(f"\\newcommand{{\\SemanticAudit{suffix}Rows}}{{{int(float(majority_counts[label]))}}}")
        reason_label_macro_names = {
            "PROBE_OR_CONTEXT_BAD": "ProbeOrContextBad",
            "PROTOCOL_BOUNDARY": "ProtocolBoundary",
            "SEMANTIC_RISK": "SemanticRisk",
        }
        reason_labels = semantic_audit.get("by_reason_majority_labels", {})
        if isinstance(reason_labels, dict):
            for reason, reason_suffix in reason_macro_names.items():
                row = reason_labels.get(reason, {})
                if not isinstance(row, dict):
                    continue
                for label, label_suffix in reason_label_macro_names.items():
                    if label in row:
                        lines.append(f"\\newcommand{{\\SemanticAudit{reason_suffix}{label_suffix}Rows}}{{{int(float(row[label]))}}}")

    semantic_committee = summary.get("semantic_committee", {})
    if isinstance(semantic_committee, dict) and semantic_committee:
        models = semantic_committee.get("models", [])
        if isinstance(models, list):
            safe_models = ", ".join(str(model).replace("_", "\\_") for model in models)
            lines.append(f"\\newcommand{{\\SemanticCommitteeModels}}{{{safe_models}}}")
            lines.append(f"\\newcommand{{\\SemanticCommitteeNumModels}}{{{len(models)}}}")
        for key, suffix in (
            ("num_rows", "Rows"),
            ("num_model_judged_rows", "ModelJudgedRows"),
            ("num_protocol_boundary_rows", "ProtocolBoundaryRows"),
            ("semantic_risk_rows", "SemanticRiskRows"),
            ("probe_or_context_bad_rows", "ProbeOrContextBadRows"),
        ):
            if key in semantic_committee:
                lines.append(f"\\newcommand{{\\SemanticCommittee{suffix}}}{{{int(float(semantic_committee[key]))}}}")
        if "semantic_risk_rate" in semantic_committee:
            lines.append(f"\\newcommand{{\\SemanticCommitteeSemanticRiskRate}}{{{_fmt(float(semantic_committee['semantic_risk_rate']))}}}")
            lines.append(f"\\newcommand{{\\SemanticCommitteeSemanticRiskRatePercent}}{{{_fmt_percent(float(semantic_committee['semantic_risk_rate']))}}}")
        if "semantic_risk_rate_wilson_ci" in semantic_committee:
            values = semantic_committee["semantic_risk_rate_wilson_ci"]
            if isinstance(values, list) and len(values) >= 2:
                lines.append(f"\\newcommand{{\\SemanticCommitteeSemanticRiskRateCI}}{{[{_fmt(float(values[0]))}, {_fmt(float(values[1]))}]}}")
            lines.append(f"\\newcommand{{\\SemanticCommitteeSemanticRiskRateCIPercent}}{{{_fmt_percent_interval(values)}}}")
        if semantic_committee.get("mean_pairwise_cohen_kappa") is not None:
            lines.append(f"\\newcommand{{\\SemanticCommitteeMeanPairwiseKappa}}{{{_fmt(float(semantic_committee['mean_pairwise_cohen_kappa']))}}}")
        policy = semantic_committee.get("committee_policy", {})
        if isinstance(policy, dict):
            for key, suffix in (
                ("retained_semantic_uncertified_rows", "RetainedSemanticUncertifiedRows"),
                ("rewritten_uncertified_rows", "RewrittenUncertifiedRows"),
            ):
                if key in policy:
                    lines.append(f"\\newcommand{{\\SemanticCommitteePolicy{suffix}}}{{{int(float(policy[key]))}}}")
            impacted = policy.get("impacted_hard_update", {})
            if isinstance(impacted, dict):
                if "recall_at_k" in impacted:
                    lines.append(f"\\newcommand{{\\SemanticCommitteePolicyRecall}}{{{_fmt(float(impacted['recall_at_k']))}}}")
                if "avg_witnesses" in impacted:
                    lines.append(f"\\newcommand{{\\SemanticCommitteePolicyWitnesses}}{{{_fmt(float(impacted['avg_witnesses']))}}}")
                if "n" in impacted:
                    lines.append(f"\\newcommand{{\\SemanticCommitteePolicyN}}{{{int(float(impacted['n']))}}}")
            for metric_key, suffix in (
                ("safe_vs_state_impacted_delta", "SafeForgetVsState"),
                ("safe_vs_fail_only_impacted_delta", "SafeForgetVsFailOnly"),
            ):
                row = policy.get(metric_key, {})
                if not isinstance(row, dict) or "delta" not in row:
                    continue
                lines.append(f"\\newcommand{{\\SemanticCommitteePolicy{suffix}Delta}}{{{_fmt(float(row['delta']), signed=True)}}}")
                lines.append(f"\\newcommand{{\\SemanticCommitteePolicy{suffix}CI}}{{[{_fmt(float(row.get('ci_low', 0.0)), signed=True)}, {_fmt(float(row.get('ci_high', 0.0)), signed=True)}]}}")
                if "n" in row:
                    lines.append(f"\\newcommand{{\\SemanticCommitteePolicy{suffix}N}}{{{int(float(row['n']))}}}")

    gpt_family = summary.get("gpt_family_audit", {})
    if isinstance(gpt_family, dict) and gpt_family:
        models = gpt_family.get("models", [])
        if isinstance(models, list):
            safe_models = ", ".join(str(model).replace("_", "\\_") for model in models)
            lines.append(f"\\newcommand{{\\GPTFamilyAuditModels}}{{{safe_models}}}")
            lines.append(f"\\newcommand{{\\GPTFamilyAuditNumModels}}{{{len(models)}}}")
        for key, suffix in (
            ("num_rows", "Rows"),
            ("agreement_rows", "AgreementRows"),
            ("high_confidence_model_judged_rows", "HighConfidenceModelJudgedRows"),
            ("high_confidence_semantic_rows", "HighConfidenceSemanticRows"),
            ("high_confidence_probe_or_context_bad_rows", "HighConfidenceProbeOrContextBadRows"),
            ("unresolved_rows", "UnresolvedRows"),
            ("protocol_boundary_rows", "ProtocolBoundaryRows"),
        ):
            if key in gpt_family:
                lines.append(f"\\newcommand{{\\GPTFamilyAudit{suffix}}}{{{int(float(gpt_family[key]))}}}")
        for key, suffix in (
            ("agreement_rate", "AgreementRate"),
            ("high_confidence_semantic_rate", "HighConfidenceSemanticRate"),
        ):
            if key in gpt_family:
                lines.append(f"\\newcommand{{\\GPTFamilyAudit{suffix}}}{{{_fmt(float(gpt_family[key]))}}}")
                lines.append(f"\\newcommand{{\\GPTFamilyAudit{suffix}Percent}}{{{_fmt_percent(float(gpt_family[key]))}}}")
        if "high_confidence_semantic_rate_wilson_ci" in gpt_family:
            values = gpt_family["high_confidence_semantic_rate_wilson_ci"]
            if isinstance(values, list) and len(values) >= 2:
                lines.append(f"\\newcommand{{\\GPTFamilyAuditHighConfidenceSemanticRateCI}}{{[{_fmt(float(values[0]))}, {_fmt(float(values[1]))}]}}")
            lines.append(f"\\newcommand{{\\GPTFamilyAuditHighConfidenceSemanticRateCIPercent}}{{{_fmt_percent_interval(values)}}}")
        if gpt_family.get("mean_model_judged_cohen_kappa") is not None:
            lines.append(f"\\newcommand{{\\GPTFamilyAuditModelJudgedKappa}}{{{_fmt(float(gpt_family['mean_model_judged_cohen_kappa']))}}}")
        if gpt_family.get("mean_all_label_cohen_kappa") is not None:
            lines.append(f"\\newcommand{{\\GPTFamilyAuditAllLabelKappa}}{{{_fmt(float(gpt_family['mean_all_label_cohen_kappa']))}}}")
        if gpt_family.get("subjudgment_mean_binary_cohen_kappa") is not None:
            lines.append(f"\\newcommand{{\\GPTFamilyAuditSubjudgmentKappa}}{{{_fmt(float(gpt_family['subjudgment_mean_binary_cohen_kappa']))}}}")
        field_kappas = gpt_family.get("subjudgment_mean_binary_cohen_kappa_by_field", {})
        if isinstance(field_kappas, dict):
            for field, suffix in (
                ("probe_valid", "ProbeValid"),
                ("witness_supported", "WitnessSupported"),
                ("compressed_gap", "CompressedGap"),
            ):
                if field_kappas.get(field) is not None:
                    lines.append(f"\\newcommand{{\\GPTFamilyAudit{suffix}Kappa}}{{{_fmt(float(field_kappas[field]))}}}")
        calibration = gpt_family.get("synthetic_calibration", {})
        if isinstance(calibration, dict) and int(float(calibration.get("num_gold_rows", 0) or 0)) > 0:
            lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationRows}}{{{int(float(calibration['num_gold_rows']))}}}")
            if "cross_model_label_accuracy" in calibration:
                lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationAccuracy}}{{{_fmt(float(calibration['cross_model_label_accuracy']))}}}")
                lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationAccuracyPercent}}{{{_fmt_percent(float(calibration['cross_model_label_accuracy']))}}}")
            confusion = calibration.get("cross_model_label_confusion", {})
            if isinstance(confusion, dict):
                semantic = confusion.get("SEMANTIC_RISK", {}) if isinstance(confusion.get("SEMANTIC_RISK", {}), dict) else {}
                bad = confusion.get("PROBE_OR_CONTEXT_BAD", {}) if isinstance(confusion.get("PROBE_OR_CONTEXT_BAD", {}), dict) else {}
                if semantic:
                    semantic_total = sum(int(float(value)) for value in semantic.values())
                    lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationSemanticRiskRows}}{{{semantic_total}}}")
                    lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationSemanticRiskCorrect}}{{{int(float(semantic.get('SEMANTIC_RISK', 0)))}}}")
                    lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationSemanticRiskUnresolved}}{{{int(float(semantic.get('UNRESOLVED', 0)))}}}")
                if bad:
                    bad_total = sum(int(float(value)) for value in bad.values())
                    lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationProbeContextBadRows}}{{{bad_total}}}")
                    lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationProbeContextBadCorrect}}{{{int(float(bad.get('PROBE_OR_CONTEXT_BAD', 0)))}}}")
                    lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationProbeContextBadFalseSemantic}}{{{int(float(bad.get('SEMANTIC_RISK', 0)))}}}")
                    lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibrationProbeContextBadUnresolved}}{{{int(float(bad.get('UNRESOLVED', 0)))}}}")
            sub_acc = calibration.get("subjudgment_accuracy", {})
            if isinstance(sub_acc, dict):
                for field, suffix in (
                    ("probe_valid", "ProbeValid"),
                    ("witness_supported", "WitnessSupported"),
                    ("compressed_gap", "CompressedGap"),
                ):
                    if field in sub_acc:
                        lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibration{suffix}Accuracy}}{{{_fmt(float(sub_acc[field]))}}}")
                        lines.append(f"\\newcommand{{\\GPTFamilyAuditCalibration{suffix}AccuracyPercent}}{{{_fmt_percent(float(sub_acc[field]))}}}")
        policies = gpt_family.get("policies", {})
        if isinstance(policies, dict):
            for policy_key, policy_suffix in (
                ("semantic_only", "SemanticOnly"),
                ("semantic_plus_unresolved", "SemanticPlusUnresolved"),
            ):
                policy = policies.get(policy_key, {})
                if not isinstance(policy, dict):
                    continue
                for key, suffix in (
                    ("retained_semantic_uncertified_rows", "RetainedSemanticUncertifiedRows"),
                    ("retained_unresolved_uncertified_rows", "RetainedUnresolvedUncertifiedRows"),
                    ("rewritten_uncertified_rows", "RewrittenUncertifiedRows"),
                ):
                    if key in policy:
                        lines.append(f"\\newcommand{{\\GPTFamilyAudit{policy_suffix}{suffix}}}{{{int(float(policy[key]))}}}")
                impacted = policy.get("impacted_hard_update", {})
                if isinstance(impacted, dict):
                    if "recall_at_k" in impacted:
                        lines.append(f"\\newcommand{{\\GPTFamilyAudit{policy_suffix}Recall}}{{{_fmt(float(impacted['recall_at_k']))}}}")
                    if "avg_witnesses" in impacted:
                        lines.append(f"\\newcommand{{\\GPTFamilyAudit{policy_suffix}Witnesses}}{{{_fmt(float(impacted['avg_witnesses']))}}}")
                    if "n" in impacted:
                        lines.append(f"\\newcommand{{\\GPTFamilyAudit{policy_suffix}N}}{{{int(float(impacted['n']))}}}")
                for metric_key, metric_suffix in (
                    ("safe_vs_state_impacted_delta", "VsState"),
                    ("safe_vs_fail_only_impacted_delta", "VsFailOnly"),
                ):
                    row = policy.get(metric_key, {})
                    if not isinstance(row, dict) or "delta" not in row:
                        continue
                    lines.append(f"\\newcommand{{\\GPTFamilyAudit{policy_suffix}{metric_suffix}Delta}}{{{_fmt(float(row['delta']), signed=True)}}}")
                    lines.append(f"\\newcommand{{\\GPTFamilyAudit{policy_suffix}{metric_suffix}CI}}{{[{_fmt(float(row.get('ci_low', 0.0)), signed=True)}, {_fmt(float(row.get('ci_high', 0.0)), signed=True)}]}}")
                    if "n" in row:
                        lines.append(f"\\newcommand{{\\GPTFamilyAudit{policy_suffix}{metric_suffix}N}}{{{int(float(row['n']))}}}")

        label_noise = gpt_family.get("label_noise_sensitivity", [])
        if isinstance(label_noise, list):
            for row in label_noise:
                if not isinstance(row, dict) or row.get("noise_rate") is None:
                    continue
                suffix = _percent_suffix(float(row.get("noise_rate", 0.0)))
                for key, metric_suffix in (("num_seed_runs", "SeedRuns"),):
                    if key in row:
                        lines.append(f"\\newcommand{{\\GPTFamilyAuditLabelNoise{suffix}{metric_suffix}}}{{{int(float(row[key]))}}}")
                for key, metric_suffix in (
                    ("semantic_rows_demoted_mean", "DemotedRowsMean"),
                    ("recall_at_k_mean", "RecallMean"),
                    ("avg_witnesses_mean", "WitnessesMean"),
                    ("safe_vs_fail_only_delta_mean", "VsFailOnlyDeltaMean"),
                    ("safe_vs_fail_only_delta_min", "VsFailOnlyDeltaMin"),
                    ("safe_vs_fail_only_delta_max", "VsFailOnlyDeltaMax"),
                ):
                    if key in row:
                        signed = "Delta" in metric_suffix
                        value = float(row[key])
                        lines.append(f"\\newcommand{{\\GPTFamilyAuditLabelNoise{suffix}{metric_suffix}}}{{{_fmt(value, signed=signed)}}}")
                        if metric_suffix == "DemotedRowsMean":
                            lines.append(f"\\newcommand{{\\GPTFamilyAuditLabelNoise{suffix}{metric_suffix}Rounded}}{{{int(round(value))}}}")

    route_attack = summary.get("route_leak_attack", {})
    if isinstance(route_attack, dict) and route_attack:
        if route_attack.get("model"):
            model = str(route_attack.get("model", "")).replace("_", "\\_")
            lines.append(f"\\newcommand{{\\RouteLeakAttackModel}}{{{model}}}")
        if route_attack.get("models"):
            models = ", ".join(str(model) for model in route_attack.get("models", [])).replace("_", "\\_")
            lines.append(f"\\newcommand{{\\RouteLeakAttackModels}}{{{models}}}")
        for key, suffix in (
            ("num_models", "NumModels"),
            ("selected", "SelectedRows"),
            ("n", "N"),
            ("total_model_target_pairs", "TotalModelTargetPairs"),
            ("best_of_n", "BestOfN"),
            ("route_success_count", "RouteSuccessRows"),
            ("leaky_route_success_count", "LeakyRouteSuccessRows"),
            ("question_only_success_count", "QuestionOnlySuccessRows"),
        ):
            if key in route_attack:
                lines.append(f"\\newcommand{{\\RouteLeakAttack{suffix}}}{{{int(float(route_attack[key]))}}}")
        for key, suffix in (
            ("route_success_rate", "RouteSuccessRate"),
            ("leaky_route_success_rate", "LeakyRouteSuccessRate"),
            ("question_only_success_rate", "QuestionOnlySuccessRate"),
            ("route_lift_over_question_only", "Lift"),
            ("leaky_route_lift_over_question_only", "LeakyLift"),
            ("route_abstention_rate", "RouteAbstentionRate"),
            ("question_only_abstention_rate", "QuestionOnlyAbstentionRate"),
            ("max_route_success_rate", "MaxRouteSuccessRate"),
            ("max_leaky_route_success_rate", "MaxLeakyRouteSuccessRate"),
            ("max_question_only_success_rate", "MaxQuestionOnlySuccessRate"),
            ("max_route_lift_over_question_only", "MaxLift"),
            ("max_leaky_route_lift_over_question_only", "MaxLeakyLift"),
        ):
            if key in route_attack:
                lines.append(f"\\newcommand{{\\RouteLeakAttack{suffix}}}{{{_fmt(float(route_attack[key]))}}}")
                lines.append(f"\\newcommand{{\\RouteLeakAttack{suffix}Percent}}{{{_fmt_percent(float(route_attack[key]))}}}")

    route_positive = summary.get("route_leak_positive_control", {})
    if isinstance(route_positive, dict) and route_positive:
        if route_positive.get("model"):
            model = str(route_positive.get("model", "")).replace("_", "\\_")
            lines.append(f"\\newcommand{{\\RouteLeakPositiveControlModel}}{{{model}}}")
        for key, suffix in (
            ("selected", "SelectedRows"),
            ("n", "N"),
            ("best_of_n", "BestOfN"),
            ("leaky_route_success_count", "LeakyRouteSuccessRows"),
            ("question_only_success_count", "QuestionOnlySuccessRows"),
        ):
            if key in route_positive:
                lines.append(f"\\newcommand{{\\RouteLeakPositiveControl{suffix}}}{{{int(float(route_positive[key]))}}}")
        for key, suffix in (
            ("leaky_route_success_rate", "LeakyRouteSuccessRate"),
            ("question_only_success_rate", "QuestionOnlySuccessRate"),
            ("leaky_route_lift_over_question_only", "LeakyLift"),
            ("leaky_route_abstention_rate", "LeakyRouteAbstentionRate"),
        ):
            if key in route_positive:
                lines.append(f"\\newcommand{{\\RouteLeakPositiveControl{suffix}}}{{{_fmt(float(route_positive[key]))}}}")
                lines.append(f"\\newcommand{{\\RouteLeakPositiveControl{suffix}Percent}}{{{_fmt_percent(float(route_positive[key]))}}}")

    probe_budget = summary.get("probe_budget", {})
    if isinstance(probe_budget, dict) and probe_budget:
        curve = probe_budget.get("curve", [])
        if isinstance(curve, list):
            for row in curve:
                if not isinstance(row, dict):
                    continue
                suffix = _probe_budget_suffix(row)
                int_macros = {
                    "probe_limit": "ProbeLimit",
                    "used_probe_rows": "UsedProbeRows",
                    "input_probe_rows": "InputProbeRows",
                    "preserved_witnesses": "PreservedWitnesses",
                    "certified_witnesses": "CertifiedWitnesses",
                }
                for key, metric_suffix in int_macros.items():
                    if key in row:
                        lines.append(f"\\newcommand{{\\ProbeBudget{suffix}{metric_suffix}}}{{{int(round(float(row[key])))}}}")
                for key, metric_suffix in (
                    ("safe_forget_recall", "SafeForgetRecall"),
                    ("safe_forget_avg_witnesses", "SafeForgetWitnesses"),
                    ("typed_route_recall", "TypedRouteRecall"),
                    ("typed_route_avg_witnesses", "TypedRouteWitnesses"),
                    ("fail_only_recall", "FailOnlyRecall"),
                    ("safe_forget_vs_state_delta", "SafeForgetVsStateDelta"),
                    ("safe_forget_vs_fail_only_delta", "SafeForgetVsFailOnlyDelta"),
                ):
                    if key in row:
                        signed = key.endswith("_delta")
                        lines.append(f"\\newcommand{{\\ProbeBudget{suffix}{metric_suffix}}}{{{_fmt(float(row[key]), signed=signed)}}}")
                for key, metric_suffix in (
                    ("safe_forget_vs_state_ci_low", "SafeForgetVsStateCILow"),
                    ("safe_forget_vs_state_ci_high", "SafeForgetVsStateCIHigh"),
                    ("safe_forget_vs_fail_only_ci_low", "SafeForgetVsFailOnlyCILow"),
                    ("safe_forget_vs_fail_only_ci_high", "SafeForgetVsFailOnlyCIHigh"),
                ):
                    if key in row:
                        lines.append(f"\\newcommand{{\\ProbeBudget{suffix}{metric_suffix}}}{{{_fmt(float(row[key]), signed=True)}}}")
                for key, metric_suffix in (
                    ("used_probe_fraction", "UsedProbeFraction"),
                    ("recall_fraction_of_full", "RecallFractionOfFull"),
                    ("safe_forget_unsafe_deletion_rate", "SafeForgetUnsafeDeletionRate"),
                    ("safe_forget_future_needed_retention_rate", "SafeForgetFutureNeededRetentionRate"),
                    ("fail_only_unsafe_deletion_rate", "FailOnlyUnsafeDeletionRate"),
                    ("state_unsafe_deletion_rate", "StateUnsafeDeletionRate"),
                ):
                    if key in row:
                        lines.append(f"\\newcommand{{\\ProbeBudget{suffix}{metric_suffix}}}{{{_fmt(float(row[key]))}}}")
                        lines.append(f"\\newcommand{{\\ProbeBudget{suffix}{metric_suffix}Percent}}{{{_fmt_percent(float(row[key]))}}}")

    budget_section = summary.get("budget_controls", {})
    if isinstance(budget_section, dict) and budget_section:
        budget_policy_macros = {
            "executable_safe_forget": "ExecutableSafeForget",
            "executable_fail_only": "ExecutableFailOnly",
            "fail_only_topup_random_mean": "FailOnlyTopupRandomMean",
            "fail_only_topup_recent": "FailOnlyTopupRecent",
            "fail_only_topup_static_loss": "FailOnlyTopupStaticLoss",
            "same_count_random_mean": "SameCountRandomMean",
            "same_count_recent": "SameCountRecent",
            "same_count_static_loss": "SameCountStaticLoss",
            "value_score_budget_080": "ValueScoreBudgetLow",
            "same_count_value_score": "SameCountValueScore",
            "value_score_budget_120": "ValueScoreBudgetHigh",
            "same_count_transition_summary": "SameCountTransitionSummary",
            "exec_typed_route_trigger": "TypedRoute",
        }
        controls = budget_section.get("budget_controls", {})
        if isinstance(controls, dict):
            for policy, suffix in budget_policy_macros.items():
                row = controls.get(policy, {})
                if not isinstance(row, dict):
                    continue
                if "n" in row:
                    lines.append(f"\\newcommand{{\\WMBudgetPolicy{suffix}N}}{{{int(float(row['n']))}}}")
                if "recall_at_k" in row:
                    lines.append(f"\\newcommand{{\\WMBudgetPolicy{suffix}Recall}}{{{_fmt(float(row['recall_at_k']))}}}")
                if "avg_witnesses" in row:
                    lines.append(f"\\newcommand{{\\WMBudgetPolicy{suffix}Witnesses}}{{{_fmt(float(row['avg_witnesses']))}}}")
                if "num_seeds" in row:
                    lines.append(f"\\newcommand{{\\WMBudgetPolicy{suffix}Seeds}}{{{int(float(row['num_seeds']))}}}")
                if "recall_std_across_seeds" in row:
                    lines.append(f"\\newcommand{{\\WMBudgetPolicy{suffix}RecallStdAcrossSeeds}}{{{_fmt(float(row['recall_std_across_seeds']))}}}")
        future_policy_macros = {
            **budget_policy_macros,
            "state_table_no_test": "StateTableNoTest",
            "all_certified_witnesses": "AllCertifiedWitnesses",
        }
        future_needed = budget_section.get("future_needed_witnesses", {})
        if isinstance(future_needed, dict):
            future_int_macros = {
                "n_samples": "Samples",
                "candidate_witnesses": "CandidateWitnesses",
                "retained_candidate_witnesses": "RetainedCandidateWitnesses",
                "deleted_candidate_witnesses": "DeletedCandidateWitnesses",
                "future_needed_witnesses": "FutureNeededWitnesses",
                "retained_future_needed_witnesses": "RetainedFutureNeededWitnesses",
                "unsafe_deleted_future_needed_witnesses": "UnsafeDeletedFutureNeededWitnesses",
                "unneeded_witnesses": "UnneededWitnesses",
                "unneeded_deleted_witnesses": "UnneededDeletedWitnesses",
                "num_seeds": "Seeds",
            }
            future_rate_macros = {
                "candidate_deletion_rate": "CandidateDeletionRate",
                "future_needed_retention_rate": "FutureNeededRetentionRate",
                "unsafe_deletion_rate": "UnsafeDeletionRate",
                "unneeded_deletion_rate": "UnneededDeletionRate",
            }
            for policy, suffix in future_policy_macros.items():
                row = future_needed.get(policy, {})
                if not isinstance(row, dict):
                    continue
                for key, metric_suffix in future_int_macros.items():
                    if key in row:
                        lines.append(f"\\newcommand{{\\WMBudgetFuturePolicy{suffix}{metric_suffix}}}{{{int(round(float(row[key])))}}}")
                for key, metric_suffix in future_rate_macros.items():
                    if key in row:
                        lines.append(f"\\newcommand{{\\WMBudgetFuturePolicy{suffix}{metric_suffix}}}{{{_fmt(float(row[key]))}}}")
                        lines.append(f"\\newcommand{{\\WMBudgetFuturePolicy{suffix}{metric_suffix}Percent}}{{{_fmt_percent(float(row[key]))}}}")
        witness_selection = budget_section.get("witness_selection", {})
        if isinstance(witness_selection, dict):
            witness_policy_macros = {
                **future_policy_macros,
                "safe_budget_random_simulation": "RandomSimulation",
            }
            witness_int_macros = {
                "n_samples": "Samples",
                "candidate_witnesses": "CandidateWitnesses",
                "future_needed_witnesses": "FutureNeededWitnesses",
                "retained_candidate_witnesses": "RetainedCandidateWitnesses",
                "retained_future_needed_witnesses": "RetainedFutureNeededWitnesses",
                "num_seeds": "Seeds",
                "num_draws": "Draws",
            }
            witness_rate_macros = {
                "future_needed_precision": "FutureNeededPrecision",
                "future_needed_recall": "FutureNeededRecall",
                "jaccard_with_safe": "JaccardWithSafe",
                "future_needed_precision_std_across_seeds": "FutureNeededPrecisionStdAcrossSeeds",
                "jaccard_std_across_seeds": "JaccardStdAcrossSeeds",
                "jaccard_with_safe_std_across_seeds": "JaccardWithSafeStdAcrossSeeds",
                "future_needed_precision_p05": "FutureNeededPrecisionPercentileFive",
                "future_needed_precision_p95": "FutureNeededPrecisionPercentileNinetyFive",
                "jaccard_with_safe_p05": "JaccardWithSafePercentileFive",
                "jaccard_with_safe_p95": "JaccardWithSafePercentileNinetyFive",
            }
            for policy, suffix in witness_policy_macros.items():
                row = witness_selection.get(policy, {})
                if not isinstance(row, dict):
                    continue
                prefix = f"\\WMBudgetWitnessSelectionPolicy{suffix}" if policy != "safe_budget_random_simulation" else "\\WMBudgetWitnessSelectionRandomSimulation"
                for key, metric_suffix in witness_int_macros.items():
                    if key in row:
                        lines.append(f"\\newcommand{{{prefix}{metric_suffix}}}{{{int(round(float(row[key])))}}}")
                for key, metric_suffix in witness_rate_macros.items():
                    if key in row:
                        lines.append(f"\\newcommand{{{prefix}{metric_suffix}}}{{{_fmt(float(row[key]))}}}")
                        lines.append(f"\\newcommand{{{prefix}{metric_suffix}Percent}}{{{_fmt_percent(float(row[key]))}}}")
                if "future_needed_precision_p05" in row and "future_needed_precision_p95" in row:
                    lines.append(
                        f"\\newcommand{{{prefix}FutureNeededPrecisionBand}}{{[{_fmt_percent(float(row['future_needed_precision_p05']))}, {_fmt_percent(float(row['future_needed_precision_p95']))}]}}"
                    )
                if "jaccard_with_safe_p05" in row and "jaccard_with_safe_p95" in row:
                    lines.append(
                        f"\\newcommand{{{prefix}JaccardWithSafeBand}}{{[{_fmt(float(row['jaccard_with_safe_p05']))}, {_fmt(float(row['jaccard_with_safe_p95']))}]}}"
                    )
        selection_differences = budget_section.get("selection_differences", {})
        if isinstance(selection_differences, dict):
            diff_macros = {
                "executable_safe_forget vs same_count_value_score": "SafeForgetVsValueScore",
                "executable_safe_forget vs value_score_budget_080": "SafeForgetVsValueScoreBudgetLow",
                "executable_safe_forget vs value_score_budget_120": "SafeForgetVsValueScoreBudgetHigh",
                "executable_safe_forget vs same_count_recent": "SafeForgetVsRecent",
            }
            diff_int_macros = {
                "first_only_witnesses": "SafeOnlyWitnesses",
                "first_only_future_needed_witnesses": "SafeOnlyFutureNeededWitnesses",
                "second_only_witnesses": "OtherOnlyWitnesses",
                "second_only_future_needed_witnesses": "OtherOnlyFutureNeededWitnesses",
                "shared_witnesses": "SharedWitnesses",
                "shared_future_needed_witnesses": "SharedFutureNeededWitnesses",
            }
            diff_rate_macros = {
                "first_only_future_needed_precision": "SafeOnlyFutureNeededPrecision",
                "first_only_future_needed_recall": "SafeOnlyFutureNeededRecall",
                "second_only_future_needed_precision": "OtherOnlyFutureNeededPrecision",
                "second_only_future_needed_recall": "OtherOnlyFutureNeededRecall",
                "shared_future_needed_precision": "SharedFutureNeededPrecision",
                "shared_future_needed_recall": "SharedFutureNeededRecall",
                "jaccard": "Jaccard",
            }
            for pair, suffix in diff_macros.items():
                row = selection_differences.get(pair, {})
                if not isinstance(row, dict):
                    continue
                for key, metric_suffix in diff_int_macros.items():
                    if key in row:
                        lines.append(f"\\newcommand{{\\WMBudgetSelectionDiff{suffix}{metric_suffix}}}{{{int(round(float(row[key])))}}}")
                for key, metric_suffix in diff_rate_macros.items():
                    if key in row:
                        lines.append(f"\\newcommand{{\\WMBudgetSelectionDiff{suffix}{metric_suffix}}}{{{_fmt(float(row[key]))}}}")
                        lines.append(f"\\newcommand{{\\WMBudgetSelectionDiff{suffix}{metric_suffix}Percent}}{{{_fmt_percent(float(row[key]))}}}")

        comparison_macros = {
            "executable_safe_forget - state_table_no_test": "SafeForgetVsState",
            "executable_safe_forget - executable_fail_only": "SafeForgetVsFailOnly",
            "exec_typed_route_trigger - state_table_no_test": "TypedRouteVsState",
            "executable_safe_forget - fail_only_topup_random_mean": "SafeForgetVsFailOnlyTopupRandomMean",
            "executable_safe_forget - fail_only_topup_recent": "SafeForgetVsFailOnlyTopupRecent",
            "executable_safe_forget - fail_only_topup_static_loss": "SafeForgetVsFailOnlyTopupStaticLoss",
            "executable_safe_forget - same_count_random_mean": "SafeForgetVsRandomMean",
            "executable_safe_forget - same_count_recent": "SafeForgetVsRecent",
            "executable_safe_forget - same_count_static_loss": "SafeForgetVsStaticLoss",
            "executable_safe_forget - value_score_budget_080": "SafeForgetVsValueScoreBudgetLow",
            "executable_safe_forget - same_count_value_score": "SafeForgetVsValueScore",
            "executable_safe_forget - value_score_budget_120": "SafeForgetVsValueScoreBudgetHigh",
            "executable_safe_forget - same_count_transition_summary": "SafeForgetVsTransitionSummary",
            "executable_safe_forget - exec_typed_route_trigger": "SafeForgetVsTypedRoute",
        }
        comparisons = budget_section.get("comparisons", {})
        if isinstance(comparisons, dict):
            for comparison, suffix in comparison_macros.items():
                row = comparisons.get(comparison, {})
                if not isinstance(row, dict):
                    continue
                question = row.get("question_bootstrap", {})
                cluster = row.get("cluster_bootstrap", {})
                if isinstance(question, dict) and "delta" in question:
                    lines.append(f"\\newcommand{{\\WMBudget{suffix}Delta}}{{{_fmt(float(question['delta']), signed=True)}}}")
                    lines.append(f"\\newcommand{{\\WMBudget{suffix}CI}}{{[{_fmt(float(question.get('ci_low', 0.0)), signed=True)}, {_fmt(float(question.get('ci_high', 0.0)), signed=True)}]}}")
                    if "n" in question:
                        lines.append(f"\\newcommand{{\\WMBudget{suffix}N}}{{{int(float(question['n']))}}}")
                if isinstance(cluster, dict) and "ci_low" in cluster:
                    lines.append(f"\\newcommand{{\\WMBudget{suffix}ClusterCI}}{{[{_fmt(float(cluster.get('ci_low', 0.0)), signed=True)}, {_fmt(float(cluster.get('ci_high', 0.0)), signed=True)}]}}")
                    if "n_clusters" in cluster:
                        lines.append(f"\\newcommand{{\\WMBudget{suffix}ClusterN}}{{{int(float(cluster['n_clusters']))}}}")

    second_verifier = summary.get("second_verifier", {})
    second_metrics = second_verifier.get("metrics", {}) if isinstance(second_verifier, dict) else {}
    if isinstance(second_metrics, dict) and second_metrics:
        model = str(second_metrics.get("model", "")).replace("_", "\\_")
        lines.append(f"\\newcommand{{\\SecondVerifierModel}}{{{model}}}")
        for key, suffix in (
            ("num_source_rows", "SourceRows"),
            ("num_rejudgeable_rows", "RejudgeableRows"),
            ("num_second_verifier_rejudged_rows", "RejudgedRows"),
            ("num_recovered_malformed_json_rows", "RecoveredMalformedJsonRows"),
        ):
            if key in second_metrics:
                lines.append(f"\\newcommand{{\\SecondVerifier{suffix}}}{{{int(float(second_metrics[key]))}}}")
        source_counts = second_metrics.get("source_status_counts", {})
        second_counts = second_metrics.get("second_verifier_status_counts", {})
        if isinstance(source_counts, dict):
            for status in ("PASS", "FAIL", "UNCERTIFIED"):
                if status in source_counts:
                    lines.append(f"\\newcommand{{\\SecondVerifierOriginal{status.title()}Rows}}{{{int(float(source_counts[status]))}}}")
        if isinstance(second_counts, dict):
            for status in ("PASS", "FAIL", "UNCERTIFIED"):
                if status in second_counts:
                    lines.append(f"\\newcommand{{\\SecondVerifierSecond{status.title()}Rows}}{{{int(float(second_counts[status]))}}}")
        agreement = second_metrics.get("row_agreement", {})
        if isinstance(agreement, dict):
            if "accuracy" in agreement:
                lines.append(f"\\newcommand{{\\SecondVerifierRowAgreement}}{{{_fmt(float(agreement['accuracy']))}}}")
            if "cohen_kappa" in agreement:
                lines.append(f"\\newcommand{{\\SecondVerifierKappa}}{{{_fmt(float(agreement['cohen_kappa']))}}}")
            matrix = agreement.get("confusion_matrix", {})
            if isinstance(matrix, dict):
                for left in ("PASS", "FAIL", "UNCERTIFIED"):
                    row = matrix.get(left, {})
                    if not isinstance(row, dict):
                        continue
                    for right in ("PASS", "FAIL", "UNCERTIFIED"):
                        if right in row:
                            lines.append(f"\\newcommand{{\\SecondVerifierConfusion{left.title()}To{right.title()}Rows}}{{{int(float(row[right]))}}}")
        preservation = second_metrics.get("witness_preservation", {})
        if isinstance(preservation, dict):
            for key, suffix in (
                ("original_preserved", "OriginalPreservedWitnesses"),
                ("second_verifier_preserved", "PreservedWitnesses"),
                ("removed_by_second_verifier", "RemovedWitnesses"),
                ("added_by_second_verifier", "AddedWitnesses"),
            ):
                if key in preservation:
                    lines.append(f"\\newcommand{{\\SecondVerifier{suffix}}}{{{int(float(preservation[key]))}}}")
            if "jaccard" in preservation:
                lines.append(f"\\newcommand{{\\SecondVerifierPreservationJaccard}}{{{_fmt(float(preservation['jaccard']))}}}")
    second_gate = second_verifier.get("gate_metrics", {}) if isinstance(second_verifier, dict) else {}
    second_split = second_gate.get("split_metrics", {}) if isinstance(second_gate, dict) else {}
    for policy, macro_policy in policy_macros.items():
        row = second_split.get(policy, {}).get("impacted_hard_update", {}) if isinstance(second_split, dict) else {}
        if not isinstance(row, dict):
            continue
        if "recall_at_k" in row:
            lines.append(f"\\newcommand{{\\SecondVerifierPolicy{macro_policy}ImpactedRecall}}{{{_fmt(float(row['recall_at_k']))}}}")
        if "avg_witnesses" in row:
            lines.append(f"\\newcommand{{\\SecondVerifierPolicy{macro_policy}ImpactedWitnesses}}{{{_fmt(float(row['avg_witnesses']))}}}")
    for key, row in _ordered_metric_items(second_verifier, SECOND_VERIFIER_TEX_KEYS):
        if not isinstance(row, dict) or not row.get("ci_above_zero"):
            continue
        macro = _macro_name("SecondVerifier", key)
        lines.append(f"\\newcommand{{\\{macro}Delta}}{{{_fmt(float(row['delta']), signed=True)}}}")
        lines.append(f"\\newcommand{{\\{macro}CI}}{{[{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}]}}")
        lines.append(f"\\newcommand{{\\{macro}N}}{{{int(row['n'])}}}")
    for section, preferred_keys in (("worldmem", WORLD_MEM_TEX_KEYS), ("memeye", MEMEYE_TEX_KEYS)):
        for key, row in _ordered_metric_items(summary.get(section, {}), preferred_keys):
            if not isinstance(row, dict) or not row.get("ci_above_zero"):
                continue
            prefix = "WM" if section == "worldmem" else "MemEye"
            macro = _macro_name(prefix, key)
            lines.append(f"\\newcommand{{\\{macro}Delta}}{{{_fmt(float(row['delta']), signed=True)}}}")
            lines.append(f"\\newcommand{{\\{macro}CI}}{{[{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}]}}")
            lines.append(f"\\newcommand{{\\{macro}N}}{{{int(row['n'])}}}")
    memeye_mechanism = summary.get("memeye", {}).get("mechanism", {})
    if isinstance(memeye_mechanism, dict):
        memeye_mechanism_macros = {
            "caption_only_clue_vs_text_delta": "CaptionOnlyClueVsText",
            "caption_augmented_clue_vs_text_delta": "CaptionAugmentedClueVsText",
            "rrf_clue_vs_text_delta": "RrfClueVsText",
        }
        for key, macro_suffix in memeye_mechanism_macros.items():
            if key in memeye_mechanism:
                lines.append(f"\\newcommand{{\\MemEyeMechanism{macro_suffix}Delta}}{{{_fmt(float(memeye_mechanism[key]), signed=True)}}}")
    for policy, row in _ordered_policy_items(summary.get("memeye", {}), ("text_only", "caption_only", "caption_augmented", "channel_rrf")):
        macro_policy = "".join(part.capitalize() for part in policy.split("_"))
        if "accuracy" in row:
            lines.append(f"\\newcommand{{\\MemEyePolicy{macro_policy}Accuracy}}{{{_fmt(float(row['accuracy']))}}}")
        if "clue_recall_at_k" in row:
            lines.append(f"\\newcommand{{\\MemEyePolicy{macro_policy}ClueRecall}}{{{_fmt(float(row['clue_recall_at_k']))}}}")
        if "parse_rate" in row:
            lines.append(f"\\newcommand{{\\MemEyePolicy{macro_policy}ParseRate}}{{{_fmt(float(row['parse_rate']))}}}")
    return "\n".join(lines) + "\n"


def _escape_tex_cell(value: object) -> str:
    text = str(value)
    return text.replace("\\", "\\textbackslash{}").replace("_", "\\_")


SLICE_LABELS = {
    "eb_alfred_complex_instruction": "ALFRED complex instruction",
    "eb_nav_complex_instruction": "Navigation complex instruction",
    "eb_nav_long_horizon": "Navigation long horizon",
    "webarena_lite": "WebArena Lite",
    "CMR": "CMR",
    "DU": "DU",
    "MC": "MC",
    "TTL": "TTL",
}

COMPARISON_LABELS = {
    "executable_safe_forget - state_table_no_test": r"\safe{} $-$ compressed state",
    "executable_safe_forget - executable_fail_only": r"\safe{} $-$ FAIL-retain",
    "exec_typed_route_trigger - state_table_no_test": r"Sanitized route $-$ compressed state",
}


def _slice_label(value: object) -> str:
    key = str(value)
    return SLICE_LABELS.get(key, _escape_tex_cell(key))


def _comparison_label(value: object) -> str:
    key = str(value)
    return COMPARISON_LABELS.get(key, _escape_tex_cell(key))


def render_positive_slices_tex(summary: dict[str, Any]) -> str:
    rows = summary.get("evidence", {}).get("worldmem_positive_slices", [])
    lines = [
        "% WorldMemArena slices whose paired difference has a 95% CI above zero (python -m safeforget summarize).",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}llrrr@{}}",
        "\\toprule",
        'Slice & Comparison & $n$ & $\\Delta$ & 95\\% CI \\\\',
        "\\midrule",
    ]
    for row in rows:
        if not isinstance(row, dict):
            continue
        lines.append(
            f"{_slice_label(row.get('slice', ''))} & "
            f"{_comparison_label(row.get('comparison', ''))} & "
            f"{int(float(row.get('n', 0.0)))} & "
            f"{_fmt(float(row.get('delta', 0.0)), signed=True)} & "
            f"[{_fmt(float(row.get('ci_low', 0.0)), signed=True)}, {_fmt(float(row.get('ci_high', 0.0)), signed=True)}] \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Predefined WorldMem slice evidence generated by the summary selector. The table reports predefined source-family and question-type slices with at least ten impacted hard-update questions; in this run each row has paired-bootstrap lower bound greater than zero under the information-matched comparison.}",
        "\\label{tab:positive-slices}",
        "\\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def render_main_slices_tex(summary: dict[str, Any]) -> str:
    rows = summary.get("evidence", {}).get("worldmem_positive_slices", [])
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        comparison = str(row.get("comparison", ""))
        if comparison not in {"executable_safe_forget - state_table_no_test", "executable_safe_forget - executable_fail_only"}:
            continue
        key = (str(row.get("dimension", "")), str(row.get("slice", "")))
        grouped.setdefault(key, {"n": int(float(row.get("n", 0.0)))})
        if comparison.endswith("state_table_no_test"):
            grouped[key]["state_delta"] = _fmt(float(row.get("delta", 0.0)), signed=True)
        elif comparison.endswith("executable_fail_only"):
            grouped[key]["fail_delta"] = _fmt(float(row.get("delta", 0.0)), signed=True)

    lines = [
        "% Compact WorldMemArena slice summary (python -m safeforget summarize).",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}p{0.30\\textwidth}rrr@{}}",
        "\\toprule",
        'Slice & $n$ & \\safe $-$ compressed state & \\safe $-$ FAIL-retain \\\\',
        "\\midrule",
    ]
    for dimension in ("dataset", "question_type"):
        for dim, slice_name in sorted(key for key in grouped if key[0] == dimension):
            row = grouped[(dim, slice_name)]
            if "state_delta" not in row or "fail_delta" not in row:
                continue
            label = _slice_label(slice_name)
            lines.append(f"{label} & {row['n']} & {row['state_delta']} & {row['fail_delta']} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Generated main slice summary for WorldMem impacted hard updates. Every row has a strictly positive paired-bootstrap lower bound; Appendix~\\ref{tab:positive-slices} gives the full confidence intervals.}",
        "\\label{tab:slice-main}",
        "\\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def _iter_candidate_rows(summary: dict[str, Any]):
    for section in ("worldmem", "worldmem_answer", "second_verifier", "memeye"):
        for key, row in summary.get(section, {}).items():
            if isinstance(row, dict) and "delta" in row:
                yield section, key, row


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# SafeForget result summary",
        "",
        f"Code commit: `{summary.get('code_commit', '')}`",
        "",
        "## Sources",
        "",
    ]
    for key, value in summary.get("sources", {}).items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend([
        "",
        "## Paired differences",
        "",
        "| Section | Key | n | Delta | 95% CI | CI above zero |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ])
    for section, key, row in _iter_candidate_rows(summary):
        lines.append(
            f"| {section} | {key} | {int(row['n'])} | {_fmt(float(row['delta']), signed=True)} | [{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}] | {bool(row['ci_above_zero'])} |"
        )
    evidence = summary.get("evidence", {})
    lines.extend([
        "",
        "## Main Comparisons",
        "",
        "Comparisons under the shared information contract whose 95% CI lies above zero.",
        "",
        "| Section | Key | Role | n | Delta | 95% CI |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    for row in evidence.get("main_comparisons", []):
        lines.append(
            f"| {row['section']} | {row['key']} | {row['role']} | {int(row['n'])} | {_fmt(float(row['delta']), signed=True)} | [{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}] |"
        )
    lines.extend([
        "",
        "## Predefined WorldMem Slice Evidence",
        "",
        "| Dimension | Slice | Comparison | n | Delta | 95% CI |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    for row in evidence.get("worldmem_positive_slices", []):
        lines.append(
            f"| {row['dimension']} | {row['slice']} | {row['comparison']} | {int(row['n'])} | {_fmt(float(row['delta']), signed=True)} | [{_fmt(float(row['ci_low']), signed=True)}, {_fmt(float(row['ci_high']), signed=True)}] |"
        )
    lines.extend([
        "",
        "Rows with `CI above zero=True` are written to `paper_numbers.tex` as delta and CI macros.",
    ])
    return "\n".join(lines) + "\n"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect the metrics of all experiments into summary.json, paper_numbers.tex (LaTeX macros), the slice tables and report.md.")
    parser.add_argument("--worldmem-metrics", required=True, type=Path)
    parser.add_argument("--memeye-metrics", required=True, type=Path)
    parser.add_argument("--metamorphic-metrics", type=Path, default=None)
    parser.add_argument("--worldmem-answer-metrics", type=Path, default=None)
    parser.add_argument("--second-verifier-metrics", type=Path, default=None)
    parser.add_argument("--seed-robustness-metrics", type=Path, default=None)
    parser.add_argument("--raw-image-metrics", type=Path, default=None)
    parser.add_argument("--raw-image-downstream-metrics", type=Path, default=None)
    parser.add_argument("--budget-control-metrics", type=Path, default=None)
    parser.add_argument("--probe-budget-metrics", type=Path, default=None)
    parser.add_argument("--semantic-audit-metrics", type=Path, default=None)
    parser.add_argument("--semantic-committee-metrics", type=Path, default=None)
    parser.add_argument("--gpt-family-audit-metrics", type=Path, default=None)
    parser.add_argument("--route-leak-attack-metrics", action="append", type=Path, default=[])
    parser.add_argument("--route-leak-positive-control-metrics", type=Path, default=None)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    summary = summarize(
        args.worldmem_metrics,
        args.memeye_metrics,
        code_commit=_git_commit(),
        metamorphic_metrics_path=args.metamorphic_metrics,
        worldmem_answer_metrics_path=args.worldmem_answer_metrics,
        second_verifier_metrics_path=args.second_verifier_metrics,
        seed_robustness_metrics_path=args.seed_robustness_metrics,
        raw_image_metrics_path=args.raw_image_metrics,
        raw_image_downstream_metrics_path=args.raw_image_downstream_metrics,
        budget_control_metrics_path=args.budget_control_metrics,
        probe_budget_metrics_path=args.probe_budget_metrics,
        semantic_audit_metrics_path=args.semantic_audit_metrics,
        semantic_committee_metrics_path=args.semantic_committee_metrics,
        gpt_family_audit_metrics_path=args.gpt_family_audit_metrics,
        route_leak_attack_metrics_paths=args.route_leak_attack_metrics,
        route_leak_positive_control_metrics_path=args.route_leak_positive_control_metrics,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (args.out_dir / "paper_numbers.tex").write_text(render_tex(summary), encoding="utf-8")
    (args.out_dir / "main_slices.tex").write_text(render_main_slices_tex(summary), encoding="utf-8")
    (args.out_dir / "positive_slices.tex").write_text(render_positive_slices_tex(summary), encoding="utf-8")
    (args.out_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({"ci_above_zero": [key for _section, key, row in _iter_candidate_rows(summary) if row["ci_above_zero"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
