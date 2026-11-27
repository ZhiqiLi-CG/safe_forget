from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib import error, request


from safeforget.certificate import build_certificate_index
from safeforget.gate import evaluate_worldmem_executable_gate
from safeforget.stats import paired_bootstrap_delta
from safeforget.worldmem import load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest


STATUSES = ("PASS", "FAIL", "UNCERTIFIED")
PRESERVE_STATUSES = {"FAIL", "UNCERTIFIED"}
BOOTSTRAP_SEED = 13
DEFAULT_PROMPT_VERSION = "safeforget_independent_second_verifier_v1"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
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


def _append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if lock is None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _extract_json_text(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        last_fence = stripped.rfind("```")
        if first_newline != -1 and last_fence > first_newline:
            return stripped[first_newline + 1:last_fence].strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start:end + 1]
    return stripped


def parse_verifier_response(text: str) -> dict[str, str]:
    json_text = _extract_json_text(text)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError:
        match = re.search(r'"status"\s*:\s*"(PASS|FAIL|UNCERTIFIED)"', json_text, flags=re.IGNORECASE)
        if not match:
            raise
        return {"status": match.group(1).upper(), "rationale": "status recovered from malformed verifier JSON"}
    if not isinstance(payload, dict):
        raise ValueError("verifier response must be a JSON object")
    status = str(payload.get("status", "")).strip().upper()
    if status not in STATUSES:
        raise ValueError(f"unsupported verifier status: {status!r}")
    rationale = str(payload.get("rationale", "")).strip()
    return {"status": status, "rationale": rationale[:240]}


def is_rejudgeable(row: dict[str, Any]) -> bool:
    quality = row.get("probe_quality")
    audit = row.get("no_leak_audit")
    return (
        isinstance(quality, dict)
        and quality.get("is_valid") is True
        and isinstance(audit, dict)
        and audit.get("is_safe") is True
        and row.get("compressed_answer") is not None
        and row.get("witness_answer") is not None
        and not str(row.get("failure_stage") or "").strip()
    )


def trace_key(row: dict[str, Any], model: str, prompt_version: str = DEFAULT_PROMPT_VERSION) -> str:
    payload = {
        "sample_id": str(row.get("sample_id", "")),
        "update_memory_id": str(row.get("update_memory_id", "")),
        "witness_memory_id": str(row.get("witness_memory_id", "")),
        "probe_id": str(row.get("probe_id", "")),
        "sanitized_question": str(row.get("sanitized_question", "")),
        "compressed_answer": str(row.get("compressed_answer", "")),
        "witness_answer": str(row.get("witness_answer", "")),
        "model": model,
        "prompt_version": prompt_version,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def verifier_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    user = {
        "probe_question": str(row.get("sanitized_question", "")),
        "compressed_branch_answer": str(row.get("compressed_answer", "")),
        "witness_branch_answer": str(row.get("witness_answer", "")),
        "decision_labels": {
            "PASS": "The compressed answer conveys the same answer as the witness branch for the probe.",
            "FAIL": "The witness branch gives a concrete answer, but the compressed answer abstains, contradicts it, or omits the tested slot.",
            "UNCERTIFIED": "The witness branch abstains or either answer is too malformed/ambiguous to compare.",
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "You are an independent SafeForget verifier. Compare only the two branch answers for the given sanitized probe. "
                "Do not infer facts outside the answers. Treat UNKNOWN, not provided, cannot determine, and empty answers as abstentions. "
                "Return only a JSON object with keys status and rationale."
            ),
        },
        {"role": "user", "content": json.dumps(user, ensure_ascii=False, sort_keys=True)},
    ]


def _openai_chat(
    endpoint: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout: float,
    use_response_format: bool = True,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if use_response_format:
        payload["response_format"] = {"type": "json_object"}
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    start = time.monotonic()
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    latency_ms = 1000.0 * (time.monotonic() - start)
    content = response["choices"][0]["message"]["content"]
    return {"content": content, "usage": response.get("usage", {}), "latency_ms": latency_ms}


def _verify_row(
    row: dict[str, Any],
    endpoint: str,
    api_key: str,
    model: str,
    prompt_version: str,
    max_tokens: int,
    timeout: float,
    retries: int,
    use_response_format: bool,
    disable_thinking: bool,
) -> dict[str, Any]:
    key = trace_key(row, model, prompt_version)
    messages = verifier_messages(row)
    last_error = ""
    for attempt in range(retries + 1):
        try:
            response = _openai_chat(endpoint, api_key, model, messages, max_tokens, timeout, use_response_format, disable_thinking)
            parsed = parse_verifier_response(response["content"])
            return {
                "trace_key": key,
                "sample_id": row.get("sample_id", ""),
                "update_memory_id": row.get("update_memory_id", ""),
                "witness_memory_id": row.get("witness_memory_id", ""),
                "probe_id": row.get("probe_id", ""),
                "original_status": str(row.get("status", "PENDING")).upper(),
                "status": parsed["status"],
                "rationale": parsed["rationale"],
                "model": model,
                "prompt_version": prompt_version,
                "usage": response.get("usage", {}),
                "latency_ms": response.get("latency_ms", 0.0),
                "raw_response": response.get("content", ""),
            }
        except error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")[:800]
            except Exception:  # noqa: BLE001
                body = ""
            last_error = f"{repr(exc)} body={body}"
            if exc.code == 429 and attempt < retries:
                time.sleep(min(30.0, 2.0 * (2 ** attempt)))
                continue
            if attempt < retries:
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                continue
        except (ValueError, KeyError, json.JSONDecodeError, TimeoutError, error.URLError) as exc:
            last_error = repr(exc)
            if attempt < retries:
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    raise RuntimeError(f"OpenAI verifier failed for {key}: {last_error}")


def _load_decisions(path: Path) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        key = str(row.get("trace_key", ""))
        status = str(row.get("status", "")).upper()
        if key and status in STATUSES:
            decisions[key] = row
    return decisions


def rewrite_certificate_rows(
    rows: list[dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
    model: str = "gpt-test",
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> list[dict[str, Any]]:
    rewritten: list[dict[str, Any]] = []
    for row in rows:
        next_row = dict(row)
        original_status = str(row.get("status", "PENDING")).upper()
        next_row["original_status"] = original_status
        next_row["second_verifier_model"] = model
        next_row["second_verifier_prompt_version"] = prompt_version
        if is_rejudgeable(row):
            key = trace_key(row, model, prompt_version)
            decision = decisions.get(key)
            if decision is None:
                next_row["status"] = original_status
                next_row["second_verifier_status"] = ""
                next_row["second_verifier_decision_source"] = "original_status_pending_second_verifier"
                next_row["second_verifier_trace_key"] = key
            else:
                second_status = str(decision.get("status", "UNCERTIFIED")).upper()
                next_row["status"] = second_status if second_status in STATUSES else "UNCERTIFIED"
                next_row["second_verifier_status"] = next_row["status"]
                next_row["second_verifier_rationale"] = str(decision.get("rationale", ""))
                next_row["second_verifier_decision_source"] = "independent_second_verifier"
                next_row["second_verifier_trace_key"] = key
        else:
            next_row["status"] = "UNCERTIFIED" if original_status == "UNCERTIFIED" else original_status
            next_row["second_verifier_status"] = next_row["status"]
            next_row["second_verifier_decision_source"] = "protocol_safety_boundary"
            next_row["second_verifier_trace_key"] = ""
        rewritten.append(next_row)
    return rewritten


def _cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    if not pairs:
        return 0.0
    n = float(len(pairs))
    observed = sum(1 for left, right in pairs if left == right) / n
    left_counts = Counter(left for left, _right in pairs)
    right_counts = Counter(right for _left, right in pairs)
    expected = sum((left_counts[label] / n) * (right_counts[label] / n) for label in STATUSES)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def _preserved_witnesses(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {
        (str(row.get("sample_id", "")), str(row.get("witness_memory_id", "")))
        for row in rows
        if str(row.get("sample_id", "")) and str(row.get("witness_memory_id", "")) and str(row.get("status", "")).upper() in PRESERVE_STATUSES
    }


def summarize_verifier_run(
    original_rows: list[dict[str, Any]],
    rewritten_rows: list[dict[str, Any]],
    model: str,
    prompt_version: str,
) -> dict[str, Any]:
    rejudged = [row for row in rewritten_rows if row.get("second_verifier_decision_source") == "independent_second_verifier"]
    agreement_pairs = [
        (str(row.get("original_status", "")).upper(), str(row.get("status", "")).upper())
        for row in rejudged
        if str(row.get("original_status", "")).upper() in STATUSES and str(row.get("status", "")).upper() in STATUSES
    ]
    agreement_count = sum(1 for original, second in agreement_pairs if original == second)
    original_preserved = _preserved_witnesses(original_rows)
    second_preserved = _preserved_witnesses(rewritten_rows)
    union = original_preserved | second_preserved
    intersection = original_preserved & second_preserved
    decision_sources = Counter(str(row.get("second_verifier_decision_source", "")) for row in rewritten_rows)
    confusion: dict[str, dict[str, int]] = {label: {inner: 0 for inner in STATUSES} for label in STATUSES}
    for original, second in agreement_pairs:
        confusion[original][second] += 1
    return {
        "model": model,
        "prompt_version": prompt_version,
        "num_source_rows": len(original_rows),
        "num_rejudgeable_rows": sum(1 for row in original_rows if is_rejudgeable(row)),
        "num_second_verifier_rejudged_rows": len(rejudged),
        "num_openai_rejudged_rows": len(rejudged),
        "decision_completion_rate": len(rejudged) / max(1, sum(1 for row in original_rows if is_rejudgeable(row))),
        "source_status_counts": dict(Counter(str(row.get("status", "PENDING")).upper() for row in original_rows)),
        "second_verifier_status_counts": dict(Counter(str(row.get("status", "PENDING")).upper() for row in rewritten_rows)),
        "decision_source_counts": dict(decision_sources),
        "num_recovered_malformed_json_rows": sum(1 for row in rejudged if "recovered" in str(row.get("second_verifier_rationale", ""))),
        "row_agreement": {
            "n": len(agreement_pairs),
            "matches": agreement_count,
            "accuracy": agreement_count / max(1, len(agreement_pairs)),
            "cohen_kappa": _cohen_kappa(agreement_pairs),
            "confusion_matrix": confusion,
        },
        "witness_preservation": {
            "original_preserved": len(original_preserved),
            "second_verifier_preserved": len(second_preserved),
            "intersection": len(intersection),
            "union": len(union),
            "jaccard": len(intersection) / max(1, len(union)),
            "added_by_second_verifier": len(second_preserved - original_preserved),
            "removed_by_second_verifier": len(original_preserved - second_preserved),
        },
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


def evaluate_second_verifier_gate(
    rows: list[dict[str, Any]],
    data_root: Path,
    sample_manifest: Path | None,
    k: int,
    random_seeds: list[int],
    probe_key_budget: int,
    resamples: int,
    small_only: bool = False,
    include_domains: set[str] | None = None,
    include_families: set[str] | None = None,
    include_datasets: set[str] | None = None,
) -> dict[str, Any]:
    samples = load_worldmem_samples(data_root, small_only=small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(sample_manifest),
        include_domains=include_domains or set(),
        include_families=include_families or set(),
        include_datasets=include_datasets or set(),
    )
    result = evaluate_worldmem_executable_gate(
        samples,
        build_certificate_index(rows),
        k=k,
        random_seeds=random_seeds,
        probe_key_budget=probe_key_budget,
    )
    comparisons = [
        ("executable_safe_forget", "state_table_no_test"),
        ("executable_safe_forget", "executable_fail_only"),
        ("exec_typed_route_trigger", "state_table_no_test"),
        ("exec_typed_route_trigger", "same_count_transition_summary"),
        ("exec_typed_route_trigger", "same_count_transition_verifier"),
        ("all_certified_witnesses", "executable_safe_forget"),
    ]
    paired = {
        split: {
            f"{method} - {baseline}": _paired_delta(result["traces"], method, baseline, split, resamples)
            for method, baseline in comparisons
        }
        for split in ("impacted_hard_update", "certified_sample_hard_update")
    }
    return {
        "config": {
            "data_root": str(data_root),
            "sample_manifest": str(sample_manifest) if sample_manifest else "",
            "k": k,
            "random_seeds": random_seeds,
            "probe_key_budget": probe_key_budget,
            "bootstrap": {"unit": "question", "resamples": resamples, "seed": BOOTSTRAP_SEED},
            "small_only": bool(small_only),
        },
        "coverage": result["coverage"],
        "policies": result["policies"],
        "split_metrics": result["split_metrics"],
        "paired_bootstrap": paired,
        "traces": result["traces"],
    }


def render_report(payload: dict[str, Any]) -> str:
    metrics = payload["metrics"]
    agreement = metrics["row_agreement"]
    preservation = metrics["witness_preservation"]
    lines = [
        "# WorldMem Independent Second-Verifier Run",
        "",
        f"Model: `{metrics['model']}`.",
        f"Rows: {metrics['num_source_rows']} source, {metrics['num_rejudgeable_rows']} rejudgeable, {metrics['num_second_verifier_rejudged_rows']} rejudged.",
        f"Tri-state agreement: {agreement['accuracy']:.4f}; Cohen's kappa: {agreement['cohen_kappa']:.4f}.",
        f"Witness preservation Jaccard: {preservation['jaccard']:.4f} ({preservation['second_verifier_preserved']} preserved by second verifier).",
        "",
        "## Status Counts",
        "",
        "| Source | PASS | FAIL | UNCERTIFIED |",
        "| --- | ---: | ---: | ---: |",
    ]
    source_counts = metrics["source_status_counts"]
    second_counts = metrics["second_verifier_status_counts"]
    lines.append(f"| Original verifier | {source_counts.get('PASS', 0)} | {source_counts.get('FAIL', 0)} | {source_counts.get('UNCERTIFIED', 0)} |")
    lines.append(f"| Independent second verifier | {second_counts.get('PASS', 0)} | {second_counts.get('FAIL', 0)} | {second_counts.get('UNCERTIFIED', 0)} |")
    if "gate_metrics" in payload:
        impacted = payload["gate_metrics"]["split_metrics"]["executable_safe_forget"]["impacted_hard_update"]
        delta = payload["gate_metrics"]["paired_bootstrap"]["impacted_hard_update"]["executable_safe_forget - state_table_no_test"]
        lines.extend([
            "",
            "## Retrieval With Second-Verifier Certificates",
            "",
            f"SafeForget impacted Recall@5: {float(impacted['recall_at_k']):.4f}.",
            f"Delta vs. state table: {float(delta['delta']):+.4f} [{float(delta['ci_low']):+.4f}, {float(delta['ci_high']):+.4f}].",
        ])
    return "\n".join(lines) + "\n"


def write_outputs(
    rows: list[dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
    out_dir: Path,
    model: str,
    prompt_version: str,
    gate_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rewritten = rewrite_certificate_rows(rows, decisions, model=model, prompt_version=prompt_version)
    metrics = summarize_verifier_run(rows, rewritten, model=model, prompt_version=prompt_version)
    payload: dict[str, Any] = {"metrics": metrics}
    if gate_metrics is not None:
        payload["gate_metrics"] = {key: value for key, value in gate_metrics.items() if key != "traces"}
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "gpt_certificate_traces.jsonl", rewritten)
    _write_json(out_dir / "metrics.json", payload)
    if gate_metrics is not None:
        _write_json(out_dir / "gate_metrics.json", {key: value for key, value in gate_metrics.items() if key != "traces"})
        _write_jsonl(out_dir / "gate_traces.jsonl", gate_metrics.get("traces", []))
    (out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    return {"rewritten_rows": rewritten, "metrics": metrics, "payload": payload}


def _api_key_from_args(path: Path | None) -> str:
    if path is None:
        return ""
    return path.read_text(encoding="utf-8").strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Rejudge WorldMem SafeForget certificate traces with an independent OpenAI verifier.")
    parser.add_argument("--certificate-traces", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--api-key-path", type=Path, default=None)
    parser.add_argument("--endpoint", default="https://api.openai.com/v1")
    parser.add_argument("--model", default="gpt-4o-mini-2024-07-18")
    parser.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional cap on new OpenAI calls for smoke tests; 0 rejudges all missing rows.")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-response-format", action="store_true")
    parser.add_argument("--allow-empty-api-key", action="store_true", help="Use an OpenAI-compatible local endpoint that does not require Authorization.")
    parser.add_argument("--disable-thinking", action="store_true", help="Pass chat_template_kwargs={enable_thinking:false} for Qwen-style local servers.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--probe-key-budget", type=int, default=0)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[20260730, 20260731, 20260732, 20260733, 20260734])
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--progress-interval", type=int, default=100)
    args = parser.parse_args()

    rows = _read_jsonl(args.certificate_traces)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = args.out_dir / "verifier_decisions.jsonl"
    errors_path = args.out_dir / "verifier_errors.jsonl"
    if not args.resume:
        for path in (decisions_path, errors_path):
            if path.exists():
                path.unlink()
    decisions = _load_decisions(decisions_path)
    api_key = _api_key_from_args(args.api_key_path)
    rejudgeable = [row for row in rows if is_rejudgeable(row)]
    missing = [row for row in rejudgeable if trace_key(row, args.model, args.prompt_version) not in decisions]
    if args.max_rows > 0:
        missing = missing[: args.max_rows]
    if missing and not api_key and not args.allow_empty_api_key:
        raise SystemExit("missing --api-key-path for OpenAI rejudging; use --allow-empty-api-key for trusted local OpenAI-compatible servers")

    config = {
        "certificate_traces": str(args.certificate_traces),
        "model": args.model,
        "endpoint": args.endpoint,
        "prompt_version": args.prompt_version,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "retries": args.retries,
        "workers": args.workers,
        "max_rows": args.max_rows,
        "disable_thinking": bool(args.disable_thinking),
        "allow_empty_api_key": bool(args.allow_empty_api_key),
    }
    _write_json(args.out_dir / "config.json", config)

    lock = threading.Lock()
    completed = 0
    failed = 0
    if missing:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(
                    _verify_row,
                    row,
                    args.endpoint,
                    api_key,
                    args.model,
                    args.prompt_version,
                    args.max_tokens,
                    args.timeout,
                    args.retries,
                    not args.no_response_format,
                    args.disable_thinking,
                ): row
                for row in missing
            }
            for future in as_completed(futures):
                row = futures[future]
                try:
                    decision = future.result()
                    decisions[decision["trace_key"]] = decision
                    _append_jsonl(decisions_path, decision, lock)
                    completed += 1
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    _append_jsonl(
                        errors_path,
                        {
                            "sample_id": row.get("sample_id", ""),
                            "update_memory_id": row.get("update_memory_id", ""),
                            "witness_memory_id": row.get("witness_memory_id", ""),
                            "probe_id": row.get("probe_id", ""),
                            "error": repr(exc),
                        },
                        lock,
                    )
                if args.progress_interval > 0 and (completed + failed) % args.progress_interval == 0:
                    print(json.dumps({"completed": completed, "failed": failed, "remaining": len(missing) - completed - failed}), flush=True)

    rewritten = rewrite_certificate_rows(rows, decisions, model=args.model, prompt_version=args.prompt_version)
    second_count = sum(1 for row in rewritten if row.get("second_verifier_decision_source") == "independent_second_verifier")
    incomplete = second_count < len(rejudgeable)
    gate_metrics = None
    if args.data_root is not None and (not incomplete or args.allow_partial):
        gate_metrics = evaluate_second_verifier_gate(
            rewritten,
            args.data_root,
            args.sample_manifest,
            args.k,
            args.random_seeds,
            args.probe_key_budget,
            args.resamples,
            small_only=bool(args.small_only),
            include_domains=set(args.include_domain),
            include_families=set(args.include_family),
            include_datasets=set(args.include_dataset),
        )
    result = write_outputs(rows, decisions, args.out_dir, model=args.model, prompt_version=args.prompt_version, gate_metrics=gate_metrics)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2, sort_keys=True))
    if incomplete and not args.allow_partial:
        print(json.dumps({"error": "second verifier decisions incomplete", "rejudgeable": len(rejudgeable), "second_verifier_rejudged": second_count}), file=sys.stderr)
        return 2
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
