from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from safeforget.memeye import evaluate_memeye_clue_retrieval, evaluate_memeye_scenes, flatten_memeye_scenes, load_memeye_scenes
from safeforget.stats import paired_bootstrap_delta


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _scene_stats(scenes) -> dict[str, object]:
    tag_counts: Counter[str] = Counter()
    for scene in scenes:
        for question in scene.questions:
            tag_counts.update(question.tags)
    return {
        "num_scenes": len(scenes),
        "num_rounds": sum(len(scene.rounds) for scene in scenes),
        "num_questions": sum(len(scene.questions) for scene in scenes),
        "tag_counts": dict(sorted(tag_counts.items())),
    }


def _score_by_question(traces: list[dict], policy: str, metric: str) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    for row in traces:
        if row["policy"] == policy:
            scores[(row["scene_id"], row["question_id"])] = float(row["metrics"][metric])
    return scores


def _paired_delta(traces: list[dict], method: str, baseline: str, metric: str) -> dict[str, float]:
    method_scores = _score_by_question(traces, method, metric)
    baseline_scores = _score_by_question(traces, baseline, metric)
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=2000,
        seed=13,
    )


def _render_tag_rows(tag_metrics: dict, policy: str, tags: list[str]) -> list[str]:
    lines: list[str] = []
    for tag in tags:
        row = tag_metrics.get(policy, {}).get(tag)
        if row is None:
            continue
        lines.append(
            f"| {policy} | {tag} | {int(row['n'])} | {row['hit_at_k']:.4f} | {row['recall_at_k']:.4f} | {row['mrr']:.4f} |"
        )
    return lines


def _render_report(metrics: dict) -> str:
    policy_metrics = metrics["policy_metrics"]
    tag_metrics = metrics["tag_metrics"]
    stats = metrics["scene_stats"]
    paired = metrics["paired_deltas"]
    key_tags = ["X1", "X2", "X3", "X4", "Y1", "Y2", "Y3"]

    lines = [
        "# MemEye Clue-Retrieval Diagnostic",
        "",
        f"Scenes: {stats['num_scenes']}; rounds: {stats['num_rounds']}; human-annotated MCQ questions with clues: {stats['num_questions']}.",
        "",
        "## Policy Metrics",
        "",
        "| Policy | n | hit@k | recall@k | precision@k | mrr | avg candidates |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy, row in policy_metrics.items():
        lines.append(
            f"| {policy} | {int(row['n'])} | {row['hit_at_k']:.4f} | {row['recall_at_k']:.4f} | {row['precision_at_k']:.4f} | {row['mrr']:.4f} | {row['avg_candidates']:.1f} |"
        )

    lines.extend([
        "",
        "## Paired Recall Deltas",
        "",
        "| Comparison | Delta | 95% CI |",
        "| --- | ---: | ---: |",
    ])
    for name, row in paired.items():
        lines.append(f"| {name} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |")

    lines.extend([
        "",
        "## Tag Slices",
        "",
        "| Policy | Tag | n | hit@k | recall@k | mrr |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for policy in ("text_only", "caption_only", "caption_augmented", "channel_rrf"):
        lines.extend(_render_tag_rows(tag_metrics, policy, key_tags))

    lines.extend([
        "",
        "## Scope",
        "",
        "This diagnostic tests clue retrieval from MemEye annotations. It does not run a VLM, solve MCQs, or evaluate final answer accuracy.",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="MemEye clue retrieval of the five retrieval policies (no model call).")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--include-open", action="store_true")
    parser.add_argument("--include-concat", action="store_true")
    parser.add_argument("--scope", choices=("per-scene", "global"), default="per-scene")
    args = parser.parse_args()

    scenes = load_memeye_scenes(args.data_root, include_open=args.include_open, include_concat=args.include_concat)
    rounds, questions = flatten_memeye_scenes(scenes)
    if args.scope == "per-scene":
        result = evaluate_memeye_scenes(scenes, k=args.k)
    else:
        result = evaluate_memeye_clue_retrieval(rounds, questions, k=args.k)
    metrics = {
        "config": {
            "data_root": str(args.data_root),
            "k": args.k,
            "include_open": bool(args.include_open),
            "include_concat": bool(args.include_concat),
            "scope": args.scope,
        },
        "scene_stats": _scene_stats(scenes),
        "policy_metrics": result.policy_metrics,
        "tag_metrics": result.tag_metrics,
        "paired_deltas": {
            "caption_augmented - text_only recall@k": _paired_delta(result.traces, "caption_augmented", "text_only", "recall_at_k"),
            "caption_augmented - caption_only recall@k": _paired_delta(result.traces, "caption_augmented", "caption_only", "recall_at_k"),
            "caption_augmented - recent_rounds recall@k": _paired_delta(result.traces, "caption_augmented", "recent_rounds", "recall_at_k"),
            "caption_only - text_only recall@k": _paired_delta(result.traces, "caption_only", "text_only", "recall_at_k"),
            "channel_rrf - caption_only recall@k": _paired_delta(result.traces, "channel_rrf", "caption_only", "recall_at_k"),
            "channel_rrf - caption_augmented recall@k": _paired_delta(result.traces, "channel_rrf", "caption_augmented", "recall_at_k"),
            "channel_rrf - text_only recall@k": _paired_delta(result.traces, "channel_rrf", "text_only", "recall_at_k"),
            "channel_rrf - recent_rounds recall@k": _paired_delta(result.traces, "channel_rrf", "recent_rounds", "recall_at_k"),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.out_dir / "metrics.json", metrics)
    _write_jsonl(args.out_dir / "traces.jsonl", result.traces)
    (args.out_dir / "report.md").write_text(_render_report(metrics), encoding="utf-8")
    print(json.dumps(metrics["policy_metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
