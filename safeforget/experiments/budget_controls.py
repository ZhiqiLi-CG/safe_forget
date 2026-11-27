from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


from safeforget.stats import paired_bootstrap_delta

BOOTSTRAP_SEED = 13
DEFAULT_SPLIT = "impacted_hard_update"
SAFEFORGET_POLICY = "executable_safe_forget"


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


def _question_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("sample_id", "")), str(row.get("checkpoint_id", "")), str(row.get("question", "")))


def _policy_rows(traces: list[dict[str, Any]], split: str) -> dict[str, dict[tuple[str, str, str], dict[str, Any]]]:
    rows: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = defaultdict(dict)
    for row in traces:
        if split not in row.get("splits", []):
            continue
        policy = str(row.get("policy", ""))
        if not policy:
            continue
        rows[policy][_question_key(row)] = row
    return dict(rows)


def _recall(row: dict[str, Any]) -> float:
    return float((row.get("metrics") or {}).get("recall_at_k", 0.0))


def _witnesses(row: dict[str, Any]) -> float:
    return float(row.get("active_witness_count", 0.0))


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def cluster_bootstrap_delta(
    method_by_key: dict[tuple[str, str, str], float],
    baseline_by_key: dict[tuple[str, str, str], float],
    n_resamples: int = 2000,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    keys = sorted(set(method_by_key) & set(baseline_by_key))
    if not keys:
        return {"n": 0.0, "n_clusters": 0.0, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    by_sample: dict[str, list[float]] = defaultdict(list)
    for key in keys:
        by_sample[key[0]].append(method_by_key[key] - baseline_by_key[key])
    samples = sorted(by_sample)
    diffs = [diff for sample in samples for diff in by_sample[sample]]
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(n_resamples):
        sampled_diffs: list[float] = []
        for _sample in samples:
            sampled = samples[rng.randrange(len(samples))]
            sampled_diffs.extend(by_sample[sampled])
        estimates.append(mean(sampled_diffs))
    estimates.sort()
    return {
        "n": float(len(diffs)),
        "n_clusters": float(len(samples)),
        "delta": mean(diffs),
        "ci_low": _percentile(estimates, 0.025),
        "ci_high": _percentile(estimates, 0.975),
    }


def _summary_for_policy(rows: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"n": 0.0, "recall_at_k": 0.0, "avg_witnesses": 0.0}
    values = list(rows.values())
    return {
        "n": float(len(values)),
        "recall_at_k": mean(_recall(row) for row in values),
        "avg_witnesses": mean(_witnesses(row) for row in values),
    }


def _random_mean_summary(
    policy_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    random_policies: list[str],
) -> tuple[dict[str, float], dict[tuple[str, str, str], float]]:
    if not random_policies:
        return {"n": 0.0, "num_seeds": 0.0, "recall_at_k": 0.0, "recall_std_across_seeds": 0.0, "avg_witnesses": 0.0}, {}
    common_keys = set(policy_maps[random_policies[0]])
    for policy in random_policies[1:]:
        common_keys &= set(policy_maps[policy])
    scores_by_key: dict[tuple[str, str, str], float] = {}
    witnesses_by_key: dict[tuple[str, str, str], float] = {}
    seed_recalls: list[float] = []
    for policy in random_policies:
        seed_rows = {key: policy_maps[policy][key] for key in common_keys}
        seed_recalls.append(_summary_for_policy(seed_rows)["recall_at_k"])
    for key in common_keys:
        rows = [policy_maps[policy][key] for policy in random_policies]
        scores_by_key[key] = mean(_recall(row) for row in rows)
        witnesses_by_key[key] = mean(_witnesses(row) for row in rows)
    return (
        {
            "n": float(len(common_keys)),
            "num_seeds": float(len(random_policies)),
            "recall_at_k": mean(scores_by_key.values()) if scores_by_key else 0.0,
            "recall_std_across_seeds": pstdev(seed_recalls) if len(seed_recalls) > 1 else 0.0,
            "avg_witnesses": mean(witnesses_by_key.values()) if witnesses_by_key else 0.0,
        },
        scores_by_key,
    )


def _sample_id_from_key(key: tuple[str, str, str]) -> str:
    return key[0]


def _future_needed_by_sample(
    policy_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    eligible: dict[str, set[str]] = defaultdict(set)
    gold: dict[str, set[str]] = defaultdict(set)
    for key, row in policy_maps.get("all_certified_witnesses", {}).items():
        sample_id = _sample_id_from_key(key)
        eligible[sample_id].update(str(wid) for wid in row.get("selected_witness_ids", []) if str(wid))
        gold[sample_id].update(str(wid) for wid in row.get("gold_memory_ids", []) if str(wid))
    future_needed = {sample_id: gold_ids & eligible.get(sample_id, set()) for sample_id, gold_ids in gold.items()}
    return dict(eligible), future_needed


def _selected_by_sample(policy_rows: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, set[str]]:
    selected: dict[str, set[str]] = defaultdict(set)
    for key, row in policy_rows.items():
        selected[_sample_id_from_key(key)].update(str(wid) for wid in row.get("selected_witness_ids", []) if str(wid))
    return dict(selected)


def _future_needed_summary_for_policy(
    policy_rows: dict[tuple[str, str, str], dict[str, Any]],
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
) -> dict[str, float]:
    selected_by_sample = _selected_by_sample(policy_rows)
    samples = sorted(eligible_by_sample)
    candidate_total = 0
    future_total = 0
    future_retained = 0
    retained_total = 0
    deleted_total = 0
    unneeded_total = 0
    unneeded_deleted = 0
    for sample_id in samples:
        eligible = set(eligible_by_sample.get(sample_id, set()))
        future_needed = set(future_needed_by_sample.get(sample_id, set()))
        selected = set(selected_by_sample.get(sample_id, set())) & eligible
        unneeded = eligible - future_needed
        candidate_total += len(eligible)
        future_total += len(future_needed)
        future_retained += len(future_needed & selected)
        retained_total += len(selected)
        deleted = eligible - selected
        deleted_total += len(deleted)
        unneeded_total += len(unneeded)
        unneeded_deleted += len(unneeded & deleted)
    unsafe_deleted = future_total - future_retained
    return {
        "n_samples": float(len(samples)),
        "candidate_witnesses": float(candidate_total),
        "retained_candidate_witnesses": float(retained_total),
        "deleted_candidate_witnesses": float(deleted_total),
        "candidate_deletion_rate": deleted_total / max(1, candidate_total),
        "future_needed_witnesses": float(future_total),
        "retained_future_needed_witnesses": float(future_retained),
        "unsafe_deleted_future_needed_witnesses": float(unsafe_deleted),
        "future_needed_retention_rate": future_retained / max(1, future_total),
        "unsafe_deletion_rate": unsafe_deleted / max(1, future_total),
        "unneeded_witnesses": float(unneeded_total),
        "unneeded_deleted_witnesses": float(unneeded_deleted),
        "unneeded_deletion_rate": unneeded_deleted / max(1, unneeded_total),
    }


def _random_mean_future_needed_summary(
    policy_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    random_policies: list[str],
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
) -> dict[str, float]:
    if not random_policies:
        return {
            "n_samples": 0.0,
            "num_seeds": 0.0,
            "candidate_witnesses": 0.0,
            "retained_candidate_witnesses": 0.0,
            "deleted_candidate_witnesses": 0.0,
            "candidate_deletion_rate": 0.0,
            "future_needed_witnesses": 0.0,
            "retained_future_needed_witnesses": 0.0,
            "unsafe_deleted_future_needed_witnesses": 0.0,
            "future_needed_retention_rate": 0.0,
            "unsafe_deletion_rate": 0.0,
            "unneeded_witnesses": 0.0,
            "unneeded_deleted_witnesses": 0.0,
            "unneeded_deletion_rate": 0.0,
        }
    seed_rows = [
        _future_needed_summary_for_policy(policy_maps[policy], eligible_by_sample, future_needed_by_sample)
        for policy in random_policies
    ]
    keys = [key for key in seed_rows[0] if key != "num_seeds"]
    summary = {key: mean(float(row.get(key, 0.0)) for row in seed_rows) for key in keys}
    summary["num_seeds"] = float(len(random_policies))
    return summary


def _selection_summary_from_selected(
    selected_by_sample: dict[str, set[str]],
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
    reference_by_sample: dict[str, set[str]] | None = None,
) -> dict[str, float]:
    samples = sorted(eligible_by_sample)
    candidate_total = 0
    future_total = 0
    retained_total = 0
    retained_future_total = 0
    intersection_total = 0
    union_total = 0
    for sample_id in samples:
        eligible = set(eligible_by_sample.get(sample_id, set()))
        future_needed = set(future_needed_by_sample.get(sample_id, set()))
        selected = set(selected_by_sample.get(sample_id, set())) & eligible
        candidate_total += len(eligible)
        future_total += len(future_needed)
        retained_total += len(selected)
        retained_future_total += len(selected & future_needed)
        if reference_by_sample is not None:
            reference = set(reference_by_sample.get(sample_id, set())) & eligible
            intersection_total += len(selected & reference)
            union_total += len(selected | reference)
    summary = {
        "n_samples": float(len(samples)),
        "candidate_witnesses": float(candidate_total),
        "future_needed_witnesses": float(future_total),
        "retained_candidate_witnesses": float(retained_total),
        "retained_future_needed_witnesses": float(retained_future_total),
        "future_needed_precision": retained_future_total / max(1, retained_total),
        "future_needed_recall": retained_future_total / max(1, future_total),
    }
    if reference_by_sample is not None:
        summary["jaccard_with_safe"] = intersection_total / max(1, union_total)
    return summary


def _selection_summary_for_policy(
    policy_rows: dict[tuple[str, str, str], dict[str, Any]],
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
    reference_by_sample: dict[str, set[str]] | None = None,
) -> dict[str, float]:
    return _selection_summary_from_selected(_selected_by_sample(policy_rows), eligible_by_sample, future_needed_by_sample, reference_by_sample)


def _distribution_summary(values: list[float], prefix: str) -> dict[str, float]:
    sorted_values = sorted(values)
    return {
        prefix: mean(values) if values else 0.0,
        f"{prefix}_std_across_seeds": pstdev(values) if len(values) > 1 else 0.0,
        f"{prefix}_p05": _percentile(sorted_values, 0.05),
        f"{prefix}_p95": _percentile(sorted_values, 0.95),
    }


def _random_mean_selection_summary(
    policy_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    random_policies: list[str],
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
    reference_by_sample: dict[str, set[str]],
) -> dict[str, float]:
    if not random_policies:
        return {"n_samples": 0.0, "num_seeds": 0.0, "candidate_witnesses": 0.0, "future_needed_witnesses": 0.0, "retained_candidate_witnesses": 0.0, "retained_future_needed_witnesses": 0.0, "future_needed_precision": 0.0, "future_needed_recall": 0.0, "jaccard_with_safe": 0.0, "future_needed_precision_std_across_seeds": 0.0, "jaccard_std_across_seeds": 0.0}
    seed_rows = [
        _selection_summary_for_policy(policy_maps[policy], eligible_by_sample, future_needed_by_sample, reference_by_sample)
        for policy in random_policies
    ]
    summary: dict[str, float] = {}
    for key in ["n_samples", "candidate_witnesses", "future_needed_witnesses", "retained_candidate_witnesses", "retained_future_needed_witnesses", "future_needed_recall"]:
        summary[key] = mean(float(row.get(key, 0.0)) for row in seed_rows)
    precision_values = [float(row.get("future_needed_precision", 0.0)) for row in seed_rows]
    jaccard_values = [float(row.get("jaccard_with_safe", 0.0)) for row in seed_rows]
    summary.update(_distribution_summary(precision_values, "future_needed_precision"))
    summary.update(_distribution_summary(jaccard_values, "jaccard_with_safe"))
    summary["jaccard_std_across_seeds"] = summary.get("jaccard_with_safe_std_across_seeds", 0.0)
    summary["num_seeds"] = float(len(random_policies))
    return summary


def _safe_budget_random_simulation(
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
    safe_selected_by_sample: dict[str, set[str]],
    n_draws: int,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    if n_draws <= 0:
        return {"num_draws": 0.0}
    rng = random.Random(seed)
    rows: list[dict[str, float]] = []
    samples = sorted(eligible_by_sample)
    for _ in range(n_draws):
        selected: dict[str, set[str]] = {}
        for sample_id in samples:
            eligible = sorted(eligible_by_sample.get(sample_id, set()))
            budget = min(len(eligible), len(set(safe_selected_by_sample.get(sample_id, set())) & set(eligible)))
            selected[sample_id] = set(rng.sample(eligible, budget)) if budget else set()
        rows.append(_selection_summary_from_selected(selected, eligible_by_sample, future_needed_by_sample, safe_selected_by_sample))
    summary: dict[str, float] = {"num_draws": float(n_draws)}
    for key in ["n_samples", "candidate_witnesses", "future_needed_witnesses", "retained_candidate_witnesses", "retained_future_needed_witnesses", "future_needed_recall"]:
        summary[key] = mean(float(row.get(key, 0.0)) for row in rows)
    summary.update(_distribution_summary([float(row.get("future_needed_precision", 0.0)) for row in rows], "future_needed_precision"))
    summary.update(_distribution_summary([float(row.get("jaccard_with_safe", 0.0)) for row in rows], "jaccard_with_safe"))
    summary["jaccard_std_across_seeds"] = summary.get("jaccard_with_safe_std_across_seeds", 0.0)
    return summary


def _set_stats_by_sample(
    selected_by_sample: dict[str, set[str]],
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
) -> dict[str, float]:
    samples = sorted(eligible_by_sample)
    selected_total = 0
    future_selected_total = 0
    future_total = 0
    for sample_id in samples:
        eligible = set(eligible_by_sample.get(sample_id, set()))
        future_needed = set(future_needed_by_sample.get(sample_id, set()))
        selected = set(selected_by_sample.get(sample_id, set())) & eligible
        selected_total += len(selected)
        future_selected_total += len(selected & future_needed)
        future_total += len(future_needed)
    return {
        "witnesses": float(selected_total),
        "future_needed_witnesses": float(future_selected_total),
        "future_needed_precision": future_selected_total / max(1, selected_total),
        "future_needed_recall": future_selected_total / max(1, future_total),
    }


def _pairwise_selection_difference(
    first_selected_by_sample: dict[str, set[str]],
    second_selected_by_sample: dict[str, set[str]],
    eligible_by_sample: dict[str, set[str]],
    future_needed_by_sample: dict[str, set[str]],
) -> dict[str, float]:
    first_only: dict[str, set[str]] = {}
    second_only: dict[str, set[str]] = {}
    shared: dict[str, set[str]] = {}
    intersection_total = 0
    union_total = 0
    for sample_id, eligible_raw in eligible_by_sample.items():
        eligible = set(eligible_raw)
        first = set(first_selected_by_sample.get(sample_id, set())) & eligible
        second = set(second_selected_by_sample.get(sample_id, set())) & eligible
        first_only[sample_id] = first - second
        second_only[sample_id] = second - first
        shared[sample_id] = first & second
        intersection_total += len(first & second)
        union_total += len(first | second)
    out = {"jaccard": intersection_total / max(1, union_total)}
    for prefix, selected in (("first_only", first_only), ("second_only", second_only), ("shared", shared)):
        stats = _set_stats_by_sample(selected, eligible_by_sample, future_needed_by_sample)
        for key, value in stats.items():
            out[f"{prefix}_{key}"] = value
    return out


def _score_map(policy_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]], policy: str) -> dict[tuple[str, str, str], float]:
    return {key: _recall(row) for key, row in policy_maps.get(policy, {}).items()}


def _paired(
    method_by_key: dict[tuple[str, str, str], float],
    baseline_by_key: dict[tuple[str, str, str], float],
    n_resamples: int,
) -> dict[str, dict[str, float]]:
    keys = sorted(set(method_by_key) & set(baseline_by_key))
    question = paired_bootstrap_delta(
        [method_by_key[key] for key in keys],
        [baseline_by_key[key] for key in keys],
        n_resamples=n_resamples,
        seed=BOOTSTRAP_SEED,
    )
    cluster = cluster_bootstrap_delta(method_by_key, baseline_by_key, n_resamples=n_resamples, seed=BOOTSTRAP_SEED)
    return {"question_bootstrap": question, "cluster_bootstrap": cluster}


def analyze_budget_controls(
    traces: list[dict[str, Any]],
    split: str = DEFAULT_SPLIT,
    n_resamples: int = 5000,
    random_draws: int = 1000,
) -> dict[str, Any]:
    policy_maps = _policy_rows(traces, split)
    random_policies = sorted(policy for policy in policy_maps if policy.startswith("same_count_random_seed"))
    fail_topup_random_policies = sorted(policy for policy in policy_maps if policy.startswith("fail_only_topup_random_seed"))
    random_summary, random_scores = _random_mean_summary(policy_maps, random_policies)
    fail_topup_random_summary, fail_topup_random_scores = _random_mean_summary(policy_maps, fail_topup_random_policies)

    budget_policy_names = [
        "state_table_no_test",
        SAFEFORGET_POLICY,
        "executable_fail_only",
        "fail_only_topup_random_mean",
        "fail_only_topup_recent",
        "fail_only_topup_static_loss",
        "same_count_random_mean",
        "same_count_recent",
        "same_count_static_loss",
        "value_score_budget_080",
        "same_count_value_score",
        "value_score_budget_120",
        "same_count_transition_summary",
        "exec_typed_route_trigger",
    ]
    controls: dict[str, dict[str, float]] = {}
    for policy in budget_policy_names:
        if policy == "same_count_random_mean":
            controls[policy] = random_summary
        elif policy == "fail_only_topup_random_mean":
            controls[policy] = fail_topup_random_summary
        elif policy in policy_maps:
            controls[policy] = _summary_for_policy(policy_maps[policy])

    eligible_by_sample, future_needed_by_sample = _future_needed_by_sample(policy_maps)
    future_policy_names = [
        "state_table_no_test",
        "executable_fail_only",
        SAFEFORGET_POLICY,
        "fail_only_topup_random_mean",
        "fail_only_topup_recent",
        "fail_only_topup_static_loss",
        "same_count_random_mean",
        "same_count_recent",
        "same_count_static_loss",
        "value_score_budget_080",
        "same_count_value_score",
        "value_score_budget_120",
        "all_certified_witnesses",
    ]
    future_needed: dict[str, dict[str, float]] = {}
    for policy in future_policy_names:
        if policy == "same_count_random_mean":
            future_needed[policy] = _random_mean_future_needed_summary(policy_maps, random_policies, eligible_by_sample, future_needed_by_sample)
        elif policy == "fail_only_topup_random_mean":
            future_needed[policy] = _random_mean_future_needed_summary(policy_maps, fail_topup_random_policies, eligible_by_sample, future_needed_by_sample)
        elif policy in policy_maps:
            future_needed[policy] = _future_needed_summary_for_policy(policy_maps[policy], eligible_by_sample, future_needed_by_sample)

    safe_selected_by_sample = _selected_by_sample(policy_maps.get(SAFEFORGET_POLICY, {}))
    witness_selection_policy_names = [
        "executable_fail_only",
        SAFEFORGET_POLICY,
        "fail_only_topup_random_mean",
        "fail_only_topup_recent",
        "fail_only_topup_static_loss",
        "same_count_random_mean",
        "same_count_recent",
        "same_count_static_loss",
        "value_score_budget_080",
        "same_count_value_score",
        "value_score_budget_120",
        "all_certified_witnesses",
    ]
    witness_selection: dict[str, dict[str, float]] = {}
    for policy in witness_selection_policy_names:
        if policy == "same_count_random_mean":
            witness_selection[policy] = _random_mean_selection_summary(policy_maps, random_policies, eligible_by_sample, future_needed_by_sample, safe_selected_by_sample)
        elif policy == "fail_only_topup_random_mean":
            witness_selection[policy] = _random_mean_selection_summary(policy_maps, fail_topup_random_policies, eligible_by_sample, future_needed_by_sample, safe_selected_by_sample)
        elif policy in policy_maps:
            witness_selection[policy] = _selection_summary_for_policy(policy_maps[policy], eligible_by_sample, future_needed_by_sample, safe_selected_by_sample)
    if safe_selected_by_sample:
        witness_selection["safe_budget_random_simulation"] = _safe_budget_random_simulation(eligible_by_sample, future_needed_by_sample, safe_selected_by_sample, random_draws)

    selection_differences: dict[str, dict[str, float]] = {}
    for baseline_policy in ("same_count_value_score", "value_score_budget_080", "value_score_budget_120", "same_count_recent"):
        if baseline_policy in policy_maps:
            baseline_selected_by_sample = _selected_by_sample(policy_maps[baseline_policy])
            selection_differences[f"{SAFEFORGET_POLICY} vs {baseline_policy}"] = _pairwise_selection_difference(
                safe_selected_by_sample,
                baseline_selected_by_sample,
                eligible_by_sample,
                future_needed_by_sample,
            )

    safe_scores = _score_map(policy_maps, SAFEFORGET_POLICY)
    comparisons: dict[str, dict[str, dict[str, float]]] = {}
    comparison_inputs = [
        (SAFEFORGET_POLICY, "state_table_no_test", safe_scores, _score_map(policy_maps, "state_table_no_test")),
        (SAFEFORGET_POLICY, "executable_fail_only", safe_scores, _score_map(policy_maps, "executable_fail_only")),
        (SAFEFORGET_POLICY, "fail_only_topup_random_mean", safe_scores, fail_topup_random_scores),
        (SAFEFORGET_POLICY, "fail_only_topup_recent", safe_scores, _score_map(policy_maps, "fail_only_topup_recent")),
        (SAFEFORGET_POLICY, "fail_only_topup_static_loss", safe_scores, _score_map(policy_maps, "fail_only_topup_static_loss")),
        (SAFEFORGET_POLICY, "same_count_random_mean", safe_scores, random_scores),
        (SAFEFORGET_POLICY, "same_count_recent", safe_scores, _score_map(policy_maps, "same_count_recent")),
        (SAFEFORGET_POLICY, "same_count_static_loss", safe_scores, _score_map(policy_maps, "same_count_static_loss")),
        (SAFEFORGET_POLICY, "value_score_budget_080", safe_scores, _score_map(policy_maps, "value_score_budget_080")),
        (SAFEFORGET_POLICY, "same_count_value_score", safe_scores, _score_map(policy_maps, "same_count_value_score")),
        (SAFEFORGET_POLICY, "value_score_budget_120", safe_scores, _score_map(policy_maps, "value_score_budget_120")),
        (SAFEFORGET_POLICY, "same_count_transition_summary", safe_scores, _score_map(policy_maps, "same_count_transition_summary")),
        (SAFEFORGET_POLICY, "exec_typed_route_trigger", safe_scores, _score_map(policy_maps, "exec_typed_route_trigger")),
        ("exec_typed_route_trigger", "state_table_no_test", _score_map(policy_maps, "exec_typed_route_trigger"), _score_map(policy_maps, "state_table_no_test")),
    ]
    for method, baseline, method_scores, baseline_scores in comparison_inputs:
        if method_scores and baseline_scores:
            comparisons[f"{method} - {baseline}"] = _paired(method_scores, baseline_scores, n_resamples)

    return {
        "config": {
            "split": split,
            "bootstrap": {"question_unit": "question", "cluster_unit": "sample", "resamples": n_resamples, "seed": BOOTSTRAP_SEED},
            "random_policies": random_policies,
            "fail_only_topup_random_policies": fail_topup_random_policies,
            "random_draws": random_draws,
        },
        "budget_controls": controls,
        "future_needed_witnesses": future_needed,
        "witness_selection": witness_selection,
        "selection_differences": selection_differences,
        "comparisons": comparisons,
    }


def _fmt(value: float, signed: bool = False) -> str:
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# SafeForget Budget-Matched Controls",
        "",
        "This offline analysis reuses executable-gate retrieval traces. Random controls are averaged per question across the cached same-count random seeds; cluster intervals resample WorldMem samples.",
        "",
        "| Policy | n | Recall@5 | Avg witnesses |",
        "| --- | ---: | ---: | ---: |",
    ]
    for policy, row in payload.get("budget_controls", {}).items():
        lines.append(f"| {policy} | {int(row.get('n', 0.0))} | {_fmt(float(row.get('recall_at_k', 0.0)))} | {_fmt(float(row.get('avg_witnesses', 0.0)))} |")
    lines.extend([
        "",
        "## Future-Needed Witness Deletion",
        "",
        "This witness-level analysis uses downstream gold evidence only after policy construction. Unsafe deletion means a policy failed to retain a certified witness that later appears in at least one impacted question's gold evidence.",
        "",
        "| Policy | Samples | Candidate witnesses | Future-needed witnesses | Unsafe deletion rate | Future-needed retention | Candidate deletion rate | Unneeded deletion rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for policy, row in payload.get("future_needed_witnesses", {}).items():
        lines.append(
            f"| {policy} | {int(row.get('n_samples', 0.0))} | {row.get('candidate_witnesses', 0.0):.1f} | "
            f"{row.get('future_needed_witnesses', 0.0):.1f} | {row.get('unsafe_deletion_rate', 0.0):.3f} | "
            f"{row.get('future_needed_retention_rate', 0.0):.3f} | {row.get('candidate_deletion_rate', 0.0):.3f} | "
            f"{row.get('unneeded_deletion_rate', 0.0):.3f} |"
        )
    lines.extend([
        "",
        "",
        "## Witness-Level Selection Precision",
        "",
        "Precision is the fraction of retained candidate witnesses that later appear in impacted-question gold evidence. Jaccard is computed against the SafeForget retained set at the same sample level.",
        "",
        "| Policy | Retained | Future-needed retained | Precision | Future-needed recall | Jaccard vs SafeForget |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for policy, row in payload.get("witness_selection", {}).items():
        if policy == "safe_budget_random_simulation":
            lines.append(
                f"| {policy} ({int(row.get('num_draws', 0.0))} draws) | {row.get('retained_candidate_witnesses', 0.0):.1f} | "
                f"{row.get('retained_future_needed_witnesses', 0.0):.1f} | {row.get('future_needed_precision', 0.0):.3f} "
                f"[{row.get('future_needed_precision_p05', 0.0):.3f}, {row.get('future_needed_precision_p95', 0.0):.3f}] | "
                f"{row.get('future_needed_recall', 0.0):.3f} | {row.get('jaccard_with_safe', 0.0):.3f} "
                f"[{row.get('jaccard_with_safe_p05', 0.0):.3f}, {row.get('jaccard_with_safe_p95', 0.0):.3f}] |"
            )
        else:
            lines.append(
                f"| {policy} | {row.get('retained_candidate_witnesses', 0.0):.1f} | "
                f"{row.get('retained_future_needed_witnesses', 0.0):.1f} | {row.get('future_needed_precision', 0.0):.3f} | "
                f"{row.get('future_needed_recall', 0.0):.3f} | {row.get('jaccard_with_safe', 0.0):.3f} |"
            )
    lines.extend([
        "",
        "## SafeForget vs. Score-Only Difference Sets",
        "",
        "Each row compares witnesses kept only by SafeForget against witnesses kept only by the score-only policy. Precision is the fraction of that difference set that later appears in impacted-question gold evidence.",
        "",
        "| Pair | Safe-only | Safe-only precision | Score-only | Score-only precision | Shared | Jaccard |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair, row in payload.get("selection_differences", {}).items():
        lines.append(
            f"| {pair} | {row.get('first_only_witnesses', 0.0):.1f} | {row.get('first_only_future_needed_precision', 0.0):.3f} | "
            f"{row.get('second_only_witnesses', 0.0):.1f} | {row.get('second_only_future_needed_precision', 0.0):.3f} | "
            f"{row.get('shared_witnesses', 0.0):.1f} | {row.get('jaccard', 0.0):.3f} |"
        )
    lines.extend([
        "",
        "| Comparison | Question delta | Question 95% CI | Sample-cluster 95% CI |",
        "| --- | ---: | ---: | ---: |",
    ])
    for comparison, row in payload.get("comparisons", {}).items():
        question = row.get("question_bootstrap", {})
        cluster = row.get("cluster_bootstrap", {})
        lines.append(
            f"| {comparison} | {_fmt(float(question.get('delta', 0.0)), signed=True)} | "
            f"[{_fmt(float(question.get('ci_low', 0.0)), signed=True)}, {_fmt(float(question.get('ci_high', 0.0)), signed=True)}] | "
            f"[{_fmt(float(cluster.get('ci_low', 0.0)), signed=True)}, {_fmt(float(cluster.get('ci_high', 0.0)), signed=True)}] |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze budget-matched WorldMem controls from cached executable-gate traces.")
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--random-draws", type=int, default=1000, help="Number of same-safe-budget random witness-selection simulations for witness-level precision bands.")
    args = parser.parse_args(argv)

    payload = analyze_budget_controls(read_jsonl(args.traces), split=args.split, n_resamples=args.resamples, random_draws=args.random_draws)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "metrics.json", payload)
    (args.out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps({"split": args.split, "budget_controls": payload["budget_controls"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
