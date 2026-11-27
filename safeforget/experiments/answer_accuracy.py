from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib import request


from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import WorldMemSample, load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest

DEFAULT_POLICIES = (
    "state_table_no_test",
    "executable_fail_only",
    "executable_safe_forget",
    "exec_typed_route_trigger",
)
BOOTSTRAP_SEED = 13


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


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _trace_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("sample_id", "")),
        str(row.get("checkpoint_id", "")),
        str(row.get("question", "")),
        str(row.get("policy", "")),
    )


def _question_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("sample_id", "")), str(row.get("checkpoint_id", "")), str(row.get("question", "")))


def _sample_lookup(samples: list[WorldMemSample]) -> dict[str, WorldMemSample]:
    return {sample.sample_id: sample for sample in samples}


def _question_lookup(samples: list[WorldMemSample]) -> dict[tuple[str, str, str], Any]:
    lookup: dict[tuple[str, str, str], Any] = {}
    for sample in samples:
        for question in sample.questions:
            exact_key = (sample.sample_id, question.checkpoint_id, question.question)
            fallback_key = (sample.sample_id, "", question.question)
            lookup[exact_key] = question
            lookup.setdefault(fallback_key, question)
    return lookup


def question_record_for_gate_row(questions_by_key: dict[tuple[str, str, str], Any], gate_row: dict[str, Any]) -> Any | None:
    exact = questions_by_key.get(_question_key(gate_row))
    if exact is not None:
        return exact
    return questions_by_key.get((str(gate_row.get("sample_id", "")), "", str(gate_row.get("question", ""))))


def retrieved_context(trace: dict[str, Any], samples_by_id: dict[str, WorldMemSample], max_chars: int = 12000) -> str:
    sample = samples_by_id.get(str(trace.get("sample_id", "")))
    if sample is None:
        return ""
    memories = {memory.memory_id: memory for memory in sample.memories}
    lines: list[str] = []
    for memory_id in trace.get("predicted_memory_ids", []) or []:
        memory = memories.get(str(memory_id))
        if memory is None:
            continue
        text = " ".join(memory.content.split())
        lines.append(f"[{len(lines) + 1}] {memory.memory_id}: {text}")
    context = "\n".join(lines)
    return context[:max_chars]


def _chat_payload(model: str, messages: list[dict[str, str]], max_tokens: int, disable_thinking: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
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


def build_answer_messages(question: str, context: str) -> list[dict[str, str]]:
    prompt = f"""Use only the retrieved memory context to answer the question.
If the answer is not supported by the context, reply exactly UNKNOWN.
Keep the answer concise, but include the key state change or visual fact when it is supported.

Retrieved memory context:
{context if context.strip() else '[empty]'}

Question: {question}

Answer:"""
    return [
        {"role": "system", "content": "Answer from retrieved memory only. If unsupported, reply exactly UNKNOWN."},
        {"role": "user", "content": prompt},
    ]


def build_judge_messages(question: str, gold_answer: str, predicted_answer: str) -> list[dict[str, str]]:
    prompt = f"""Judge whether the predicted answer correctly answers the question under the gold answer.
Mark correct=true when the prediction entails the central gold fact, even if it is shorter.
Mark correct=false when it says UNKNOWN, is unsupported, misses the central state change, or contradicts the gold answer.
Return strict JSON only with keys correct and reason.

Question: {question}
Gold answer: {gold_answer}
Predicted answer: {predicted_answer}

JSON:"""
    return [
        {"role": "system", "content": "Return strict JSON only, with boolean key correct and short string key reason."},
        {"role": "user", "content": prompt},
    ]


def parse_judge_json(text: str) -> dict[str, Any]:
    raw = str(text).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    brace = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if brace:
        candidates.append(brace.group(0))
    candidates.append(raw)
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except Exception:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("correct"), bool):
            return {"correct": bool(payload["correct"]), "reason": str(payload.get("reason", ""))}
    return {"correct": False, "reason": "parse_error"}


def aggregate_policy_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("policy", ""))].append(row)
    metrics: dict[str, dict[str, float]] = {}
    for policy, policy_rows in sorted(grouped.items()):
        n = len(policy_rows)
        if n == 0:
            continue
        metrics[policy] = {
            "n": float(n),
            "n_questions": float(len({_question_key(row) for row in policy_rows})),
            "accuracy": sum(1.0 for row in policy_rows if row.get("is_correct")) / n,
            "judge_parse_rate": sum(1.0 for row in policy_rows if row.get("judge_parse_ok")) / n,
            "avg_retrieval_recall_at_k": sum(float(row.get("retrieval_recall_at_k", 0.0)) for row in policy_rows) / n,
            "avg_active_witnesses": sum(float(row.get("active_witness_count", 0.0)) for row in policy_rows) / n,
            "avg_context_chars": sum(float(row.get("context_chars", 0.0)) for row in policy_rows) / n,
            "avg_answer_latency_ms": sum(float(row.get("answer_latency_ms", 0.0)) for row in policy_rows) / n,
            "avg_judge_latency_ms": sum(float(row.get("judge_latency_ms", 0.0)) for row in policy_rows) / n,
        }
    return metrics


def aggregate_retrieval_answer_slices(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        bucket = "evidence_hit" if float(row.get("retrieval_recall_at_k", 0.0)) > 0.0 else "evidence_miss"
        grouped[str(row.get("policy", ""))][bucket].append(row)
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for policy, buckets in sorted(grouped.items()):
        metrics[policy] = {}
        for bucket, bucket_rows in sorted(buckets.items()):
            n = len(bucket_rows)
            if n == 0:
                continue
            metrics[policy][bucket] = {
                "n": float(n),
                "accuracy": sum(1.0 for row in bucket_rows if row.get("is_correct")) / n,
                "judge_parse_rate": sum(1.0 for row in bucket_rows if row.get("judge_parse_ok")) / n,
            }
    return metrics


def _score_by_question(rows: list[dict[str, Any]], policy: str) -> dict[tuple[str, str, str], float]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("policy") != policy:
            continue
        grouped[_question_key(row)].append(1.0 if row.get("is_correct") else 0.0)
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def paired_accuracy_delta(rows: list[dict[str, Any]], method: str, baseline: str, n_resamples: int = 2000) -> dict[str, float]:
    method_scores = _score_by_question(rows, method)
    baseline_scores = _score_by_question(rows, baseline)
    keys = sorted(set(method_scores) & set(baseline_scores))
    return paired_bootstrap_delta(
        [method_scores[key] for key in keys],
        [baseline_scores[key] for key in keys],
        n_resamples=n_resamples,
        seed=BOOTSTRAP_SEED,
    )


def _select_gate_rows(gate_rows: list[dict[str, Any]], policies: tuple[str, ...], split: str, max_questions: int) -> list[dict[str, Any]]:
    selected = [row for row in gate_rows if str(row.get("policy", "")) in policies and split in row.get("splits", [])]
    if max_questions < 0:
        return selected
    ordered_questions: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in selected:
        key = _question_key(row)
        if key not in seen:
            seen.add(key)
            ordered_questions.append(key)
        if len(ordered_questions) >= max_questions:
            break
    allowed = set(ordered_questions)
    return [row for row in selected if _question_key(row) in allowed]


def _render_report(metrics: dict[str, Any]) -> str:
    lines = [
        "# WorldMem Answer E2E Evaluation",
        "",
        f"Split: `{metrics['config']['split']}`; answerer: `{metrics['config']['answer_model']}`; judge: `{metrics['config']['judge_model']}`.",
        "",
        "## Policy Metrics",
        "",
        "| Policy | n | Accuracy | Judge parse | Retrieval R@5 | Active witnesses |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy, row in metrics["policy_metrics"].items():
        lines.append(
            f"| {policy} | {int(row['n'])} | {row['accuracy']:.4f} | {row['judge_parse_rate']:.4f} | {row['avg_retrieval_recall_at_k']:.4f} | {row['avg_active_witnesses']:.2f} |"
        )
    lines.extend(["", "## Paired Accuracy Deltas", "", "| Comparison | n | Delta Accuracy | 95% CI |", "| --- | ---: | ---: | ---: |"])
    for comparison, row in metrics["paired_bootstrap"].items():
        lines.append(f"| {comparison} | {int(row['n'])} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] |")
    return "\n".join(lines) + "\n"


def evaluate_gate_row(
    gate_row: dict[str, Any],
    question_record: Any,
    samples_by_id: dict[str, WorldMemSample],
    *,
    answer_endpoint: str,
    answer_model: str,
    judge_endpoint: str,
    judge_model: str,
    timeout: float,
    answer_max_tokens: int,
    judge_max_tokens: int,
    answer_disable_thinking: bool,
    judge_disable_thinking: bool,
) -> dict[str, Any]:
    context = retrieved_context(gate_row, samples_by_id)
    base_row = {
        "sample_id": gate_row.get("sample_id", ""),
        "checkpoint_id": gate_row.get("checkpoint_id", ""),
        "question": gate_row.get("question", ""),
        "question_type": gate_row.get("question_type", ""),
        "dataset": gate_row.get("dataset", ""),
        "family": gate_row.get("family", ""),
        "policy": gate_row.get("policy", ""),
        "gold_answer": question_record.answer,
        "retrieval_recall_at_k": float(gate_row.get("metrics", {}).get("recall_at_k", 0.0)),
        "active_witness_count": float(gate_row.get("active_witness_count", 0.0)),
        "predicted_memory_ids": gate_row.get("predicted_memory_ids", []),
        "context_chars": len(context),
    }
    try:
        answer_response = _chat(
            answer_endpoint,
            answer_model,
            build_answer_messages(str(gate_row.get("question", "")), context),
            answer_max_tokens,
            timeout,
            disable_thinking=answer_disable_thinking,
        )
        predicted_answer = str(answer_response["content"]).strip()
        judge_response = _chat(
            judge_endpoint,
            judge_model,
            build_judge_messages(str(gate_row.get("question", "")), question_record.answer, predicted_answer),
            judge_max_tokens,
            timeout,
            disable_thinking=judge_disable_thinking,
        )
        judge = parse_judge_json(str(judge_response["content"]))
        return {
            **base_row,
            "predicted_answer": predicted_answer,
            "judge_raw": judge_response["content"],
            "judge_reason": judge["reason"],
            "judge_parse_ok": judge["reason"] != "parse_error",
            "is_correct": bool(judge["correct"]),
            "answer_usage": answer_response.get("usage", {}),
            "judge_usage": judge_response.get("usage", {}),
            "answer_latency_ms": answer_response.get("latency_ms", 0.0),
            "judge_latency_ms": judge_response.get("latency_ms", 0.0),
        }
    except Exception as exc:
        return {
            **base_row,
            "predicted_answer": "",
            "judge_raw": "",
            "judge_reason": repr(exc),
            "judge_parse_ok": False,
            "is_correct": False,
            "answer_usage": {},
            "judge_usage": {},
            "answer_latency_ms": 0.0,
            "judge_latency_ms": 0.0,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run WorldMem answer-level evaluation from executable-gate retrieval traces.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--gate-traces", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--split", default="impacted_hard_update")
    parser.add_argument("--policy", action="append", default=[])
    parser.add_argument("--max-questions", type=int, default=-1)
    parser.add_argument("--answer-endpoint", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--answer-model", default="gemma-4-31b-it")
    parser.add_argument("--judge-endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--judge-model", default="qwen36-27b")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--answer-max-tokens", type=int, default=160)
    parser.add_argument("--judge-max-tokens", type=int, default=96)
    parser.add_argument("--answer-disable-thinking", action="store_true")
    parser.add_argument("--judge-disable-thinking", action="store_true")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--progress-interval", type=int, default=50)
    args = parser.parse_args()

    policies = tuple(args.policy) if args.policy else DEFAULT_POLICIES
    samples = load_worldmem_samples(args.data_root, small_only=False)
    samples = filter_worldmem_samples(samples, manifest_ids=load_sample_manifest(args.sample_manifest))
    samples_by_id = _sample_lookup(samples)
    questions_by_key = _question_lookup(samples)
    gate_rows = _select_gate_rows(_read_jsonl(args.gate_traces), policies, args.split, args.max_questions)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.out_dir / "traces.jsonl"
    traces = _read_jsonl(trace_path) if args.resume else []
    done = {_trace_key(row) for row in traces}

    pending: list[tuple[dict[str, Any], Any]] = []
    for gate_row in gate_rows:
        key = _trace_key(gate_row)
        if key in done:
            continue
        question_record = question_record_for_gate_row(questions_by_key, gate_row)
        if question_record is None:
            continue
        pending.append((gate_row, question_record))

    def run_one(item: tuple[dict[str, Any], Any]) -> dict[str, Any]:
        gate_row, question_record = item
        return evaluate_gate_row(
            gate_row,
            question_record,
            samples_by_id,
            answer_endpoint=args.answer_endpoint,
            answer_model=args.answer_model,
            judge_endpoint=args.judge_endpoint,
            judge_model=args.judge_model,
            timeout=args.timeout,
            answer_max_tokens=args.answer_max_tokens,
            judge_max_tokens=args.judge_max_tokens,
            answer_disable_thinking=args.answer_disable_thinking,
            judge_disable_thinking=args.judge_disable_thinking,
        )

    if args.workers <= 1:
        for item in pending:
            row = run_one(item)
            traces.append(row)
            done.add(_trace_key(row))
            _append_jsonl(trace_path, row)
            if args.progress_interval > 0 and len(traces) % args.progress_interval == 0:
                print(json.dumps({"completed": len(traces), "total": len(gate_rows)}, sort_keys=True), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_one, item) for item in pending]
            for future in as_completed(futures):
                row = future.result()
                traces.append(row)
                done.add(_trace_key(row))
                _append_jsonl(trace_path, row)
                if args.progress_interval > 0 and len(traces) % args.progress_interval == 0:
                    print(json.dumps({"completed": len(traces), "total": len(gate_rows)}, sort_keys=True), flush=True)

    metrics = {
        "config": {
            "data_root": str(args.data_root),
            "gate_traces": str(args.gate_traces),
            "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
            "split": args.split,
            "policies": policies,
            "max_questions": args.max_questions,
            "answer_endpoint": args.answer_endpoint,
            "answer_model": args.answer_model,
            "judge_endpoint": args.judge_endpoint,
            "judge_model": args.judge_model,
            "judge_disable_thinking": bool(args.judge_disable_thinking),
            "workers": args.workers,
            "resamples": args.resamples,
        },
        "policy_metrics": aggregate_policy_rows(traces),
        "retrieval_answer_slices": aggregate_retrieval_answer_slices(traces),
        "paired_bootstrap": {},
    }
    comparisons = [
        ("executable_safe_forget", "state_table_no_test"),
        ("executable_safe_forget", "executable_fail_only"),
        ("exec_typed_route_trigger", "state_table_no_test"),
        ("exec_typed_route_trigger", "executable_fail_only"),
    ]
    metrics["paired_bootstrap"] = {
        f"{method} - {baseline}": paired_accuracy_delta(traces, method, baseline, n_resamples=args.resamples)
        for method, baseline in comparisons
        if method in policies and baseline in policies
    }
    _write_json(args.out_dir / "metrics.json", metrics)
    (args.out_dir / "report.md").write_text(_render_report(metrics), encoding="utf-8")
    print(json.dumps({"policy_metrics": metrics["policy_metrics"], "paired_bootstrap": metrics["paired_bootstrap"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
