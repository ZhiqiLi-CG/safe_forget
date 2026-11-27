from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any
from urllib import error, request


from safeforget.worldmem import MemoryRecord, WorldMemSample, load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest
from safeforget.uncertified import classify_uncertified_reason as _classify_uncertified_reason


LABELS = ("SEMANTIC_RISK", "PROBE_OR_CONTEXT_BAD", "PROTOCOL_BOUNDARY")
MODEL_LABELS = ("SEMANTIC_RISK", "PROBE_OR_CONTEXT_BAD")
PROBE_QUALITIES = ("VALID", "BAD", "AMBIGUOUS")
WITNESS_GROUNDINGS = ("SUPPORTED", "UNSUPPORTED", "AMBIGUOUS")
COMPRESSED_GAPS = ("GAP", "NO_GAP", "AMBIGUOUS")
PROTOCOL_REASONS = {"unsafe_key", "malformed_or_no_valid_probe"}
DEFAULT_PROMPT_VARIANTS = ("strict", "skeptical", "grounding_first")
DEFAULT_PROMPT_VERSION = "safeforget_uncertified_semantic_audit_v1"


def resolve_api_key(api_key: str = "", api_key_file: Path | None = None, api_key_env: str = "OPENAI_API_KEY") -> str:
    if api_key:
        return api_key.strip()
    if api_key_file:
        return api_key_file.read_text(encoding="utf-8").strip()
    return os.environ.get(api_key_env, "").strip()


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


def _append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def classify_uncertified_reason(row: dict[str, Any]) -> str:
    return _classify_uncertified_reason(row)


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


def _stable_row_sort_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(row.get("sample_id", "")),
        str(row.get("update_memory_id", "")),
        str(row.get("witness_memory_id", "")),
        str(row.get("sanitized_question", "")),
        str(row.get("probe_id", "")),
    )


def _shuffle_for_reason(reason: str, rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    shuffled = list(sorted(rows, key=_stable_row_sort_key))
    reason_seed = int(hashlib.sha1(f"{seed}:{reason}".encode("utf-8")).hexdigest()[:12], 16)
    random.Random(reason_seed).shuffle(shuffled)
    return shuffled


def select_audit_rows(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    seen: set[str] = set()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=_stable_row_sort_key):
        if str(row.get("status", "")).upper() != "UNCERTIFIED":
            continue
        key = dedupe_key(row)
        if key in seen:
            continue
        seen.add(key)
        grouped[classify_uncertified_reason(row)].append(row)

    queues = {reason: _shuffle_for_reason(reason, group_rows, seed) for reason, group_rows in grouped.items()}
    selected: list[dict[str, Any]] = []
    while len(selected) < limit and any(queues.values()):
        for reason in sorted(queues):
            if not queues[reason]:
                continue
            selected.append(queues[reason].pop(0))
            if len(selected) >= limit:
                break
    return selected


def protocol_boundary_decision(row: dict[str, Any], model: str, prompt_variant: str) -> dict[str, Any] | None:
    reason = classify_uncertified_reason(row)
    if reason not in PROTOCOL_REASONS:
        return None
    return {
        "row_id": row_id(row),
        "trace_key": trace_key(row, model, prompt_variant),
        "sample_id": row.get("sample_id", ""),
        "update_memory_id": row.get("update_memory_id", ""),
        "witness_memory_id": row.get("witness_memory_id", ""),
        "probe_id": row.get("probe_id", ""),
        "reason": reason,
        "model": model,
        "prompt_version": DEFAULT_PROMPT_VERSION,
        "prompt_variant": prompt_variant,
        "model_called": False,
        "probe_quality": "BAD",
        "witness_grounding": "AMBIGUOUS",
        "compressed_gap": "AMBIGUOUS",
        "retention_label": "PROTOCOL_BOUNDARY",
        "rationale": "Protocol-boundary UNCERTIFIED row; no semantic model call was needed.",
        "latency_ms": 0.0,
        "usage": {},
    }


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


def _norm_label(value: Any, allowed: tuple[str, ...], field: str) -> str:
    normalized = str(value or "").strip().replace("-", "_").upper()
    if normalized not in allowed:
        raise ValueError(f"unsupported {field}: {value!r}")
    return normalized


def _recover_enum_payload(json_text: str) -> dict[str, str]:
    recovered: dict[str, str] = {}
    for field in ("probe_quality", "witness_grounding", "compressed_gap", "retention_label"):
        match = re.search(rf'"{field}"\s*:\s*"([^"\n]+)"', json_text, flags=re.IGNORECASE)
        if match:
            recovered[field] = match.group(1)
    if len(recovered) != 4:
        raise ValueError("could not recover required enum fields from malformed audit JSON")
    recovered["rationale"] = "recovered from malformed audit JSON"
    return recovered


def parse_audit_response(text: str) -> dict[str, str]:
    json_text = _extract_json_text(text)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError:
        payload = _recover_enum_payload(json_text)
    if not isinstance(payload, dict):
        raise ValueError("audit response must be a JSON object")
    probe_quality = _norm_label(payload.get("probe_quality"), PROBE_QUALITIES, "probe_quality")
    witness_grounding = _norm_label(payload.get("witness_grounding"), WITNESS_GROUNDINGS, "witness_grounding")
    compressed_gap = _norm_label(payload.get("compressed_gap"), COMPRESSED_GAPS, "compressed_gap")
    label = _norm_label(payload.get("retention_label"), LABELS, "retention_label")
    if label == "PROTOCOL_BOUNDARY":
        raise ValueError("model audit rows may not use PROTOCOL_BOUNDARY")
    rationale = str(payload.get("rationale", "")).strip()[:320]
    return {
        "probe_quality": probe_quality,
        "witness_grounding": witness_grounding,
        "compressed_gap": compressed_gap,
        "retention_label": label,
        "rationale": rationale,
    }


def trace_key(row: dict[str, Any], model: str, prompt_variant: str, prompt_version: str = DEFAULT_PROMPT_VERSION) -> str:
    payload = {
        "row_id": row_id(row),
        "probe_id": str(row.get("probe_id", "")),
        "sanitized_question": str(row.get("sanitized_question", "")),
        "compressed_answer": str(row.get("compressed_answer", "")),
        "witness_answer": str(row.get("witness_answer", "")),
        "model": model,
        "prompt_variant": prompt_variant,
        "prompt_version": prompt_version,
    }
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _truncate(text: str, limit: int = 1400) -> str:
    compact = re.sub(r"\s+", " ", text or "").strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _variant_instruction(prompt_variant: str) -> str:
    if prompt_variant == "skeptical":
        return "Be skeptical: mark PROBE_OR_CONTEXT_BAD when the probe is underspecified, the witness text cannot answer it, or both branches lack evidence."
    if prompt_variant == "grounding_first":
        return "Judge grounding first: a SEMANTIC_RISK label requires that the retired witness text plausibly contains evidence not present in the compressed substitute."
    return "Be strict but fair: retain SEMANTIC_RISK when the probe is valid and the witness text reveals a plausible replacement gap, even if the executor abstained."


def audit_messages(row: dict[str, Any], update: MemoryRecord | None, witness: MemoryRecord | None, prompt_variant: str) -> list[dict[str, str]]:
    user_payload = {
        "sanitized_probe": str(row.get("sanitized_question", "")),
        "probe_kind": str(row.get("kind", "")),
        "route_signature": row.get("route_signature", {}),
        "compressed_substitute_or_update_text": _truncate(update.content if update is not None else ""),
        "retired_witness_text": _truncate(witness.content if witness is not None else ""),
        "compressed_branch_answer": str(row.get("compressed_answer", "")),
        "witness_branch_answer": str(row.get("witness_answer", "")),
        "labels": {
            "SEMANTIC_RISK": "The probe is a reasonable test of witness-only or transition evidence, and retaining the witness is semantically defensible.",
            "PROBE_OR_CONTEXT_BAD": "The probe is malformed/underspecified, the witness text does not support it, or there is no meaningful compression gap.",
        },
    }
    system = (
        "You audit SafeForget UNCERTIFIED cases. You are not creating an expert reference annotation; you classify whether the automatic retention is semantically defensible. "
        "Use only the provided compressed/update text, retired witness text, probe, and branch answers. "
        f"{_variant_instruction(prompt_variant)} "
        "Return only JSON with keys probe_quality, witness_grounding, compressed_gap, retention_label, rationale. "
        "Allowed values: probe_quality VALID/BAD/AMBIGUOUS; witness_grounding SUPPORTED/UNSUPPORTED/AMBIGUOUS; "
        "compressed_gap GAP/NO_GAP/AMBIGUOUS; retention_label SEMANTIC_RISK/PROBE_OR_CONTEXT_BAD."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True)},
    ]


def _uses_completion_token_budget(model: str) -> bool:
    normalized = model.lower()
    return normalized.startswith(("gpt-5", "o1", "o3", "o4"))


def build_chat_payload(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    use_response_format: bool,
    disable_thinking: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if _uses_completion_token_budget(model):
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["temperature"] = 0
        payload["max_tokens"] = max_tokens
    if use_response_format:
        payload["response_format"] = {"type": "json_object"}
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _openai_chat(
    endpoint: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout: float,
    use_response_format: bool,
    disable_thinking: bool,
) -> dict[str, Any]:
    payload = build_chat_payload(model, messages, max_tokens, use_response_format, disable_thinking)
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


def _load_decisions(path: Path) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        key = str(row.get("trace_key", ""))
        if key and str(row.get("retention_label", "")).upper() in LABELS:
            decisions[key] = row
    return decisions


def _memory_lookup(samples: list[WorldMemSample]) -> dict[str, dict[str, MemoryRecord]]:
    return {sample.sample_id: {memory.memory_id: memory for memory in sample.memories} for sample in samples}


def _audit_row_with_model(
    row: dict[str, Any],
    update: MemoryRecord | None,
    witness: MemoryRecord | None,
    endpoint: str,
    api_key: str,
    model: str,
    prompt_variant: str,
    max_tokens: int,
    timeout: float,
    retries: int,
    use_response_format: bool,
    disable_thinking: bool,
) -> dict[str, Any]:
    key = trace_key(row, model, prompt_variant)
    last_error = ""
    for attempt in range(retries + 1):
        try:
            response = _openai_chat(
                endpoint,
                api_key,
                model,
                audit_messages(row, update, witness, prompt_variant),
                max_tokens,
                timeout,
                use_response_format,
                disable_thinking,
            )
            parsed = parse_audit_response(response["content"])
            return {
                "row_id": row_id(row),
                "trace_key": key,
                "sample_id": row.get("sample_id", ""),
                "update_memory_id": row.get("update_memory_id", ""),
                "witness_memory_id": row.get("witness_memory_id", ""),
                "probe_id": row.get("probe_id", ""),
                "reason": classify_uncertified_reason(row),
                "model": model,
                "prompt_version": DEFAULT_PROMPT_VERSION,
                "prompt_variant": prompt_variant,
                "model_called": True,
                **parsed,
                "latency_ms": response.get("latency_ms", 0.0),
                "usage": response.get("usage", {}),
                "raw_response": response.get("content", ""),
            }
        except error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")[:800]
            except Exception:  # noqa: BLE001
                body = ""
            last_error = f"{repr(exc)} body={body}"
            if attempt < retries:
                time.sleep(min(15.0, 1.0 * (2**attempt)))
        except (ValueError, KeyError, json.JSONDecodeError, TimeoutError, error.URLError) as exc:
            last_error = repr(exc)
            if attempt < retries:
                time.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"semantic audit failed for {key}: {last_error}")


def majority_label(decisions: list[dict[str, Any]]) -> str:
    counts = Counter(str(row.get("retention_label", "")).upper() for row in decisions)
    counts.pop("", None)
    if not counts:
        return "TIE"
    top_count = max(counts.values())
    winners = sorted(label for label, count in counts.items() if count == top_count)
    return winners[0] if len(winners) == 1 else "TIE"


def _fleiss_kappa(votes_by_item: dict[str, list[str]], labels: tuple[str, ...] = MODEL_LABELS) -> float | None:
    usable = [votes for votes in votes_by_item.values() if len(votes) >= 2 and all(vote in labels for vote in votes)]
    if not usable:
        return None
    n_raters = len(usable[0])
    usable = [votes for votes in usable if len(votes) == n_raters]
    if n_raters < 2 or not usable:
        return None
    total_label_counts = Counter(vote for votes in usable for vote in votes)
    total_votes = len(usable) * n_raters
    p_e = sum((total_label_counts[label] / total_votes) ** 2 for label in labels)
    p_values = []
    for votes in usable:
        counts = Counter(votes)
        p_values.append(sum(counts[label] * (counts[label] - 1) for label in labels) / (n_raters * (n_raters - 1)))
    p_bar = sum(p_values) / len(p_values)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def _wilson(successes: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    phat = successes / n
    denom = 1.0 + z * z / n
    center = phat + z * z / (2.0 * n)
    margin = z * ((phat * (1.0 - phat) + z * z / (4.0 * n)) / n) ** 0.5
    return [(center - margin) / denom, (center + margin) / denom]


def summarize_audit(selected_rows: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for decision in decisions:
        by_row[str(decision.get("row_id", ""))].append(decision)

    row_reason = {row_id(row): classify_uncertified_reason(row) for row in selected_rows}
    if not row_reason:
        for decision in decisions:
            if decision.get("row_id"):
                row_reason[str(decision["row_id"])] = str(decision.get("reason", ""))

    majority_counts: Counter[str] = Counter()
    by_reason: dict[str, Counter[str]] = defaultdict(Counter)
    model_majority_total = 0
    model_majority_semantic = 0
    protocol_boundary_rows = 0
    for rid, votes in sorted(by_row.items()):
        label = majority_label(votes)
        majority_counts[label] += 1
        reason = row_reason.get(rid, str(votes[0].get("reason", "")) if votes else "")
        by_reason[reason][label] += 1
        if label == "PROTOCOL_BOUNDARY":
            protocol_boundary_rows += 1
        elif label in MODEL_LABELS:
            model_majority_total += 1
            if label == "SEMANTIC_RISK":
                model_majority_semantic += 1

    model_votes_by_row = {
        rid: [str(vote.get("retention_label", "")).upper() for vote in votes if vote.get("model_called")]
        for rid, votes in by_row.items()
    }
    model_votes_by_row = {rid: votes for rid, votes in model_votes_by_row.items() if votes}
    ci_low, ci_high = _wilson(model_majority_semantic, model_majority_total)
    return {
        "num_selected_rows": len(by_row),
        "num_source_selected_rows": len(selected_rows),
        "num_decisions": len(decisions),
        "num_model_called_decisions": sum(1 for row in decisions if row.get("model_called")),
        "num_protocol_boundary_rows": protocol_boundary_rows,
        "majority_label_counts": dict(sorted(majority_counts.items())),
        "semantic_risk_rows": model_majority_semantic,
        "model_judged_rows": model_majority_total,
        "semantic_risk_rate": model_majority_semantic / model_majority_total if model_majority_total else 0.0,
        "semantic_risk_rate_wilson_ci": [ci_low, ci_high],
        "fleiss_kappa": _fleiss_kappa(model_votes_by_row),
        "reason_counts": dict(sorted(Counter(row_reason.values()).items())),
        "by_reason_majority_labels": {reason: dict(sorted(counts.items())) for reason, counts in sorted(by_reason.items())},
    }


def render_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# WorldMem UNCERTIFIED Semantic Audit",
        "",
        "This model-based audit checks whether sampled UNCERTIFIED retention decisions are semantically defensible. It is not an expert reference set; it is an independent rubric-based robustness audit over cached certificate rows.",
        "",
        "## Summary",
        "",
        f"- Selected rows: {summary['num_selected_rows']}",
        f"- Model-judged rows: {summary['model_judged_rows']}",
        f"- Protocol-boundary rows: {summary['num_protocol_boundary_rows']}",
        f"- Semantic-risk majority rate: {summary['semantic_risk_rate']:.4f}",
    ]
    if summary.get("fleiss_kappa") is not None:
        lines.append(f"- Fleiss kappa over model votes: {summary['fleiss_kappa']:.4f}")
    lines.extend(["", "## Majority Labels", "", "| Label | Rows |", "| --- | ---: |"])
    for label, count in summary["majority_label_counts"].items():
        lines.append(f"| {label} | {count} |")
    lines.extend(["", "## Reason Breakdown", "", "| Reason | Selected | Majority labels |", "| --- | ---: | --- |"])
    for reason, count in summary["reason_counts"].items():
        labels = summary["by_reason_majority_labels"].get(reason, {})
        label_text = ", ".join(f"{label}:{value}" for label, value in labels.items())
        lines.append(f"| {reason} | {count} | {label_text} |")
    return "\n".join(lines) + "\n"


def representative_cases(selected_rows: list[dict[str, Any]], decisions: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    votes_by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for decision in decisions:
        votes_by_row[str(decision.get("row_id", ""))].append(decision)
    cases: list[dict[str, Any]] = []
    for row in selected_rows:
        rid = row_id(row)
        votes = votes_by_row.get(rid, [])
        cases.append(
            {
                "row_id": rid,
                "sample_id": row.get("sample_id", ""),
                "update_memory_id": row.get("update_memory_id", ""),
                "witness_memory_id": row.get("witness_memory_id", ""),
                "reason": classify_uncertified_reason(row),
                "probe": row.get("sanitized_question", ""),
                "compressed_answer": row.get("compressed_answer", ""),
                "witness_answer": row.get("witness_answer", ""),
                "majority_label": majority_label(votes),
                "rationales": [str(vote.get("rationale", "")) for vote in votes[:3]],
            }
        )
    cases.sort(key=lambda item: (str(item["majority_label"]), str(item["reason"]), str(item["sample_id"])))
    return cases[:limit]


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    cert_rows = _read_jsonl(args.certificate_traces)
    selected = select_audit_rows(cert_rows, args.limit, args.seed)
    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    memories = _memory_lookup(samples)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected_path = args.out_dir / "selected_rows.jsonl"
    decisions_path = args.out_dir / "audit_decisions.jsonl"
    errors_path = args.out_dir / "audit_errors.jsonl"
    _write_jsonl(selected_path, selected)
    cached = _load_decisions(decisions_path)
    lock = threading.Lock()
    decisions = list(cached.values())

    pending: list[tuple[dict[str, Any], str]] = []
    for row in selected:
        for variant in args.prompt_variants:
            boundary = protocol_boundary_decision(row, args.model, variant)
            if boundary is not None:
                key = str(boundary["trace_key"])
                if key not in cached:
                    cached[key] = boundary
                    decisions.append(boundary)
                    _append_jsonl(decisions_path, boundary, lock)
                continue
            key = trace_key(row, args.model, variant)
            if key in cached:
                continue
            pending.append((row, variant))

    if args.max_new_calls and len(pending) > args.max_new_calls:
        pending = pending[: args.max_new_calls]

    def worker(item: tuple[dict[str, Any], str]) -> dict[str, Any]:
        row, variant = item
        sample_memories = memories.get(str(row.get("sample_id", "")), {})
        return _audit_row_with_model(
            row,
            sample_memories.get(str(row.get("update_memory_id", ""))),
            sample_memories.get(str(row.get("witness_memory_id", ""))),
            args.endpoint,
            args.api_key,
            args.model,
            variant,
            args.max_tokens,
            args.timeout,
            args.retries,
            not args.no_response_format,
            args.disable_thinking,
        )

    if pending:
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            future_map = {pool.submit(worker, item): item for item in pending}
            for future in as_completed(future_map):
                row, variant = future_map[future]
                try:
                    decision = future.result()
                    decisions.append(decision)
                    cached[str(decision["trace_key"])] = decision
                    _append_jsonl(decisions_path, decision, lock)
                    print(json.dumps({"audited": decision["row_id"], "variant": variant, "label": decision["retention_label"]}, sort_keys=True))
                except Exception as exc:  # noqa: BLE001
                    error_row = {"row_id": row_id(row), "prompt_variant": variant, "error": repr(exc)}
                    _append_jsonl(errors_path, error_row, lock)
                    print(json.dumps({"error": error_row}, sort_keys=True), file=sys.stderr)
                    if not args.keep_going:
                        raise

    decisions = list(_load_decisions(decisions_path).values())
    selected_ids = {row_id(row) for row in selected}
    selected_decisions = [decision for decision in decisions if str(decision.get("row_id", "")) in selected_ids]
    payload = {
        "config": {
            "certificate_traces": str(args.certificate_traces),
            "data_root": str(args.data_root),
            "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
            "limit": args.limit,
            "seed": args.seed,
            "model": args.model,
            "endpoint": args.endpoint,
            "prompt_version": DEFAULT_PROMPT_VERSION,
            "prompt_variants": list(args.prompt_variants),
            "max_new_calls": args.max_new_calls,
            "small_only": bool(args.small_only),
            "include_domain": list(args.include_domain),
            "include_family": list(args.include_family),
            "include_dataset": list(args.include_dataset),
        },
        "summary": summarize_audit(selected, selected_decisions),
        "representative_cases": representative_cases(selected, selected_decisions, limit=args.case_limit),
    }
    _write_json(args.out_dir / "metrics.json", payload)
    (args.out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    _write_json(args.out_dir / "representative_cases.json", payload["representative_cases"])
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit sampled WorldMem UNCERTIFIED rows with an independent rubric-based model judge.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--certificate-traces", required=True, type=Path)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen36-27b")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--limit", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--prompt-variants", nargs="+", default=list(DEFAULT_PROMPT_VARIANTS))
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--max-new-calls", type=int, default=0)
    parser.add_argument("--case-limit", type=int, default=20)
    parser.add_argument("--no-response-format", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    args = parser.parse_args()
    args.api_key = resolve_api_key(args.api_key, args.api_key_file, args.api_key_env)
    payload = run_audit(args)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
