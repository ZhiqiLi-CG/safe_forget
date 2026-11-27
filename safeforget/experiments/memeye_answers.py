from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib import request


from safeforget.memeye import MemEyeOptionSet, load_memeye_scenes, memeye_retrieval_context
from safeforget.retrieval import evidence_metrics
from safeforget.stats import paired_bootstrap_delta

POLICIES = ("text_only", "caption_only", "caption_augmented", "channel_rrf")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 13


def _parse_answer_letter(text: str) -> str:
    stripped = str(text).strip()
    upper = stripped.upper()
    if upper in {"A", "B", "C", "D"}:
        return upper

    explicit_patterns = (
        r"\b(?:FINAL\s+ANSWER|FINAL\s+CHOICE|ANSWER|ANS)\b\s*(?:IS|=|:|：|-)?\s*(?:OPTION|CHOICE)?\s*[\(\[]?\s*([ABCD])\b",
        r"(?:最终答案|答案|正确答案)\s*(?:是|为|=|:|：|-)?\s*[\(\[]?\s*([ABCD])\b",
        r"\b(?:CHOOSE|SELECT|PICK)\s*(?:OPTION|CHOICE)?\s*[\(\[]?\s*([ABCD])\b",
        r"\b(?:OPTION|CHOICE)\s*[\(\[]?\s*([ABCD])\s*[\)\]]?\s*(?:IS|=|:|：|-)?\s*(?:THE\s+)?(?:FINAL\s+)?(?:ANSWER|CORRECT|BEST)\b",
    )
    for pattern in explicit_patterns:
        matches = list(re.finditer(pattern, upper))
        if matches:
            return matches[-1].group(1)

    short_match = re.fullmatch(r"[\(\[]?\s*([ABCD])\s*[\)\]\.]?", upper)
    if short_match:
        return short_match.group(1)

    lines = [line.strip().upper() for line in stripped.splitlines() if line.strip()]
    if lines:
        last_line_match = re.fullmatch(r"(?:FINAL\s+ANSWER\s*(?:IS|=|:|：|-)?\s*)?[\(\[]?\s*([ABCD])\s*[\)\]\.]?", lines[-1])
        if last_line_match:
            return last_line_match.group(1)
        option_at_end = re.search(r"\b(?:OPTION|CHOICE)\s*[\(\[]?\s*([ABCD])\s*[\)\]\.]?\s*$", lines[-1])
        if option_at_end:
            return option_at_end.group(1)
    return ""


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MemEye answer-level MCQ evaluation with local LLMs.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--model", default="gemma-4-31b-it")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--include-scene-id", action="append", default=[])
    parser.add_argument("--include-question-id", action="append", default=[])
    parser.add_argument("--max-questions", type=int, default=-1)
    parser.add_argument("--option-variant", type=int, default=0)
    parser.add_argument("--all-option-variants", action="store_true")
    parser.add_argument("--include-open", action="store_true")
    parser.add_argument("--include-concat", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=50)
    return parser


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _trace_key(row: dict[str, Any]) -> tuple[str, str, str, int]:
    return (str(row.get("scene_id", "")), str(row.get("question_id", "")), str(row.get("policy", "")), int(row.get("option_variant", 0)))


def _chat_payload(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _chat(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout: float,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    payload = _chat_payload(model, messages, max_tokens, disable_thinking=disable_thinking)
    req = request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    with request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {
        "content": data["choices"][0]["message"]["content"],
        "usage": data.get("usage", {}),
        "latency_ms": (time.monotonic() - start) * 1000.0,
    }


def _build_prompt(question: str, option_set: MemEyeOptionSet, context: str) -> str:
    options = "\n".join(f"{letter}. {option_set.options[letter]}" for letter in ("A", "B", "C", "D"))
    return f"""Use only the retrieved memory context, but you must make a forced multiple-choice selection.
If the context is incomplete or none of the options is directly supported, choose the best plausible option anyway.
Your entire response must be exactly one character: A, B, C, or D.

Retrieved memory context:
{context if context.strip() else '[empty]'}

Question: {question}

Options:
{options}

Answer letter:"""


def _build_messages(question: str, option_set: MemEyeOptionSet, context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Return exactly one character from A, B, C, D. No words, no punctuation, no explanation."},
        {"role": "user", "content": _build_prompt(question, option_set, context)},
    ]


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "n": 0.0,
            "n_questions": 0.0,
            "accuracy": 0.0,
            "parse_rate": 0.0,
            "clue_recall_at_k": 0.0,
            "avg_latency_ms": 0.0,
            "avg_context_chars": 0.0,
        }
    return {
        "n": float(len(rows)),
        "n_questions": float(len({(row["scene_id"], row["question_id"]) for row in rows})),
        "accuracy": sum(1.0 for row in rows if row.get("is_correct")) / len(rows),
        "parse_rate": sum(1.0 for row in rows if row.get("parse_ok")) / len(rows),
        "clue_recall_at_k": sum(float(row["clue_metrics"]["recall_at_k"]) for row in rows) / len(rows),
        "avg_latency_ms": sum(float(row.get("latency_ms", 0.0)) for row in rows) / len(rows),
        "avg_context_chars": sum(float(row.get("context_chars", 0.0)) for row in rows) / len(rows),
    }


def _score_by_question(traces: list[dict[str, Any]], policy: str) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in traces:
        if row.get("policy") != policy:
            continue
        key = (row["scene_id"], row["question_id"])
        grouped.setdefault(key, []).append(1.0 if row.get("is_correct") else 0.0)
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def _paired_accuracy_delta(traces: list[dict[str, Any]], method: str, baseline: str) -> dict[str, float]:
    method_scores = _score_by_question(traces, method)
    baseline_scores = _score_by_question(traces, baseline)
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )


def _render_report(metrics: dict[str, Any]) -> str:
    lines = [
        "# MemEye MCQ Answer-Level Evaluation",
        "",
        f"Scenes: {metrics['scene_stats']['num_scenes']}; questions: {metrics['scene_stats']['num_questions']}; model: `{metrics['config']['model']}`.",
        "",
        "## Policy Metrics",
        "",
        "| Policy | Predictions | Questions | Accuracy | Parse Rate | Clue Recall@5 | Avg Latency ms | Avg Context Chars |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy, row in metrics["policy_metrics"].items():
        lines.append(
            f"| {policy} | {int(row['n'])} | {int(row['n_questions'])} | {row['accuracy']:.4f} | {row['parse_rate']:.4f} | {row['clue_recall_at_k']:.4f} | {row['avg_latency_ms']:.1f} | {row['avg_context_chars']:.1f} |"
        )
    lines.extend([
        "",
        "## Paired Accuracy Deltas",
        "",
        "| Comparison | n | Delta Accuracy | 95% CI |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name, row in metrics["paired_bootstrap"].items():
        lines.append(f"| {name} | {int(row['n'])} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |")
    return "\n".join(lines) + "\n"


def _scene_stats(scenes) -> dict[str, int]:
    return {
        "num_scenes": len(scenes),
        "num_rounds": sum(len(scene.rounds) for scene in scenes),
        "num_questions": sum(1 for scene in scenes for question in scene.questions if question.option_sets),
    }


def _filter_question_rows(question_rows, scene_ids: list[str], question_ids: list[str]):
    scene_filter = set(scene_ids)
    question_filter = set(question_ids)
    return [
        (scene, question)
        for scene, question in question_rows
        if (not scene_filter or scene.scene_id in scene_filter)
        and (not question_filter or question.question_id in question_filter)
    ]


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()

    scenes = load_memeye_scenes(args.data_root, include_open=args.include_open, include_concat=args.include_concat)
    question_rows = [(scene, question) for scene in scenes for question in scene.questions if question.option_sets]
    question_rows = _filter_question_rows(question_rows, args.include_scene_id, args.include_question_id)
    if args.max_questions >= 0:
        question_rows = question_rows[: args.max_questions]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.out_dir / "traces.jsonl"
    traces: list[dict[str, Any]] = _read_jsonl(trace_path) if args.resume else []
    if not args.resume and trace_path.exists():
        trace_path.unlink()
        traces = []
    completed = {_trace_key(row) for row in traces}
    emitted = len(traces)

    for scene, question in question_rows:
        option_indices = range(len(question.option_sets)) if args.all_option_variants else [args.option_variant % len(question.option_sets)]
        for option_index in option_indices:
            option_set = question.option_sets[option_index]
            for policy in POLICIES:
                key = (question.scene_id, question.question_id, policy, option_index)
                if key in completed:
                    continue
                retrieved, context = memeye_retrieval_context(scene.rounds, question, policy, k=args.k)
                messages = _build_messages(question.question, option_set, context)
                raw_answer = ""
                latency_ms = 0.0
                usage: dict[str, Any] = {}
                error = ""
                try:
                    response = _chat(
                        args.endpoint,
                        args.model,
                        messages,
                        max_tokens=args.max_tokens,
                        timeout=args.timeout,
                        disable_thinking=args.disable_thinking,
                    )
                    raw_answer = str(response["content"])
                    latency_ms = float(response.get("latency_ms", 0.0))
                    usage = dict(response.get("usage", {}))
                except Exception as exc:  # noqa: BLE001
                    error = repr(exc)
                parsed = _parse_answer_letter(raw_answer)
                clue_metrics = evidence_metrics(retrieved, list(question.clue_round_ids), k=args.k)
                trace_row = {
                    "scene_id": question.scene_id,
                    "question_id": question.question_id,
                    "tags": list(question.tags),
                    "policy": policy,
                    "question": question.question,
                    "option_variant": option_index,
                    "options": option_set.options,
                    "gold_answer": option_set.answer,
                    "raw_answer": raw_answer,
                    "predicted_answer": parsed,
                    "is_correct": parsed == option_set.answer,
                    "parse_ok": bool(parsed),
                    "retrieved_round_ids": retrieved,
                    "gold_round_ids": list(question.clue_round_ids),
                    "clue_metrics": clue_metrics,
                    "context_chars": len(context),
                    "latency_ms": latency_ms,
                    "usage": usage,
                    "error": error,
                }
                traces.append(trace_row)
                completed.add(key)
                emitted += 1
                _append_jsonl(trace_path, trace_row)
                if args.progress_interval > 0 and emitted % args.progress_interval == 0:
                    print(json.dumps({"emitted": emitted, "last_policy": policy, "last_question_id": question.question_id}, sort_keys=True), flush=True)

    policy_rows = {policy: [row for row in traces if row["policy"] == policy] for policy in POLICIES}
    paired = {
        "channel_rrf - caption_only accuracy": _paired_accuracy_delta(traces, "channel_rrf", "caption_only"),
        "channel_rrf - text_only accuracy": _paired_accuracy_delta(traces, "channel_rrf", "text_only"),
        "channel_rrf - caption_augmented accuracy": _paired_accuracy_delta(traces, "channel_rrf", "caption_augmented"),
        "caption_augmented - caption_only accuracy": _paired_accuracy_delta(traces, "caption_augmented", "caption_only"),
        "caption_only - text_only accuracy": _paired_accuracy_delta(traces, "caption_only", "text_only"),
    }
    metrics = {
        "config": {
            "data_root": str(args.data_root),
            "k": args.k,
            "endpoint": args.endpoint,
            "model": args.model,
            "timeout": args.timeout,
            "max_tokens": args.max_tokens,
            "disable_thinking": bool(args.disable_thinking),
            "include_scene_id": list(args.include_scene_id),
            "include_question_id": list(args.include_question_id),
            "max_questions": args.max_questions,
            "option_variant": args.option_variant,
            "all_option_variants": bool(args.all_option_variants),
            "include_open": bool(args.include_open),
            "include_concat": bool(args.include_concat),
            "resume": bool(args.resume),
            "progress_interval": args.progress_interval,
            "policies": list(POLICIES),
            "bootstrap": {"unit": "question", "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        },
        "scene_stats": _scene_stats(scenes),
        "policy_metrics": {policy: _aggregate(rows) for policy, rows in policy_rows.items()},
        "paired_bootstrap": paired,
    }

    _write_json(args.out_dir / "metrics.json", metrics)
    (args.out_dir / "report.md").write_text(_render_report(metrics), encoding="utf-8")
    print(json.dumps(metrics["policy_metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
