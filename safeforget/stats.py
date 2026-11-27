"""Paired bootstrap confidence intervals."""
from __future__ import annotations

import random
from statistics import mean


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


def paired_bootstrap_delta(
    method_scores: list[float],
    baseline_scores: list[float],
    n_resamples: int = 2000,
    seed: int = 13,
) -> dict[str, float]:
    if len(method_scores) != len(baseline_scores):
        raise ValueError("method_scores and baseline_scores must have the same length")
    if not method_scores:
        return {"n": 0.0, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    diffs = [method - baseline for method, baseline in zip(method_scores, baseline_scores)]
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        estimates.append(mean(sample))
    estimates.sort()
    return {
        "n": float(len(diffs)),
        "delta": mean(diffs),
        "ci_low": _percentile(estimates, 0.025),
        "ci_high": _percentile(estimates, 0.975),
    }
