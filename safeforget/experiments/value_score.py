from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib import request


from safeforget.worldmem import MemoryRecord, load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest

PROMPT_VERSION = "safeforget_write_time_value_score_v1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def score_key(row: dict[str, Any]) -> str:
    payload = "|".join(str(row.get(key, "")) for key in ("sample_id", "update_memory_id", "witness_memory_id"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _clamped_score(raw_score: object) -> float:
    try:
        score = float(raw_score)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid score: {raw_score!r}") from exc
    return max(0.0, min(10.0, score))


def parse_score_response(text: str) -> dict[str, Any]:
    """Extract a 0--10 value score from JSON or common score-line outputs."""

    matches = list(re.finditer(r"\{.*?\}", text, flags=re.DOTALL))
    for match in reversed(matches):
        try:
            candidate = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "score" in candidate:
            return {
                "score": _clamped_score(candidate.get("score")),
                "rationale": str(candidate.get("rationale", ""))[:800],
            }

    score_match = re.search(r"(?i)\bscore\b\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text)
    if score_match:
        rationale = re.sub(r"(?is).*?\bscore\b\s*[:=]\s*[0-9]+(?:\.[0-9]+)?", "", text, count=1).strip()
        return {"score": _clamped_score(score_match.group(1)), "rationale": rationale[:800]}

    bare_number = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*", text)
    if bare_number:
        return {"score": _clamped_score(bare_number.group(1)), "rationale": ""}
    raise ValueError("missing score in model response")


def memory_lookup(samples) -> dict[str, dict[str, MemoryRecord]]:
    return {sample.sample_id: {memory.memory_id: memory for memory in sample.memories} for sample in samples}


def build_scoring_rows(certificate_rows: list[dict[str, Any]], samples) -> list[dict[str, Any]]:
    """Deduplicate certified write-time witness candidates and attach texts."""

    by_sample_memory = memory_lookup(samples)
    seen: set[tuple[str, str, str]] = set()
    rows: list[dict[str, Any]] = []
    for cert in certificate_rows:
        sample_id = str(cert.get("sample_id", ""))
        update_id = str(cert.get("update_memory_id", ""))
        witness_id = str(cert.get("witness_memory_id", ""))
        key = (sample_id, update_id, witness_id)
        if not all(key) or key in seen:
            continue
        seen.add(key)
        memories = by_sample_memory.get(sample_id, {})
        update = memories.get(update_id)
        witness = memories.get(witness_id)
        if update is None or witness is None:
            continue
        rows.append(
            {
                "row_id": score_key({"sample_id": sample_id, "update_memory_id": update_id, "witness_memory_id": witness_id}),
                "sample_id": sample_id,
                "update_memory_id": update_id,
                "witness_memory_id": witness_id,
                "update_content": update.content,
                "witness_content": witness.content,
                "update_timestamp": update.timestamp,
                "witness_timestamp": witness.timestamp,
            }
        )
    rows.sort(key=lambda row: (row["sample_id"], row["update_memory_id"], row["witness_memory_id"]))
    return rows


def value_score_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You score visual memory evidence at write time. You never see future questions, "
        "gold answers, or retrieval traces. Return only JSON."
    )
    user = f"""A multimodal memory system is about to replace a retired visual witness with a compressed update.
Score how likely the retired witness will still be useful for future questions that the compressed update cannot answer.

Use only the two write-time memories below. A high score means the witness contains concrete visual details, identities, text/OCR, spatial relations, or before/after facts that are missing from the compressed update. A low score means the update already preserves the important content or the witness is vague/redundant.

Compressed update:
{row['update_content']}

Retired witness:
{row['witness_content']}

Return JSON exactly as: {{"score": <number from 0 to 10>, "rationale": "<short reason>"}}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def chat(endpoint: str, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float, timeout: float, disable_thinking: bool = False) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    encoded = json.dumps(payload).encode("utf-8")
    req = request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=encoded,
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


def score_one(row: dict[str, Any], endpoint: str, model: str, max_tokens: int, temperature: float, timeout: float, disable_thinking: bool = False) -> dict[str, Any]:
    response = chat(endpoint, model, value_score_messages(row), max_tokens=max_tokens, temperature=temperature, timeout=timeout, disable_thinking=disable_thinking)
    parsed = parse_score_response(response["content"])
    return {
        **{key: row[key] for key in ("row_id", "sample_id", "update_memory_id", "witness_memory_id")},
        "score": parsed["score"],
        "rationale": parsed["rationale"],
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "usage": response.get("usage", {}),
        "latency_ms": response.get("latency_ms", 0.0),
    }


def summarize_scores(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    scores = [float(row.get("score", 0.0)) for row in rows]
    bins = Counter(str(int(round(score))) for score in scores)
    return {
        "config": config,
        "summary": {
            "num_scored_witnesses": len(rows),
            "score_mean": sum(scores) / len(scores) if scores else 0.0,
            "score_min": min(scores) if scores else 0.0,
            "score_max": max(scores) if scores else 0.0,
            "score_bins": dict(sorted(bins.items(), key=lambda item: int(item[0]))),
        },
        "scores": [
            {key: row.get(key) for key in ("sample_id", "witness_memory_id", "update_memory_id", "score")}
            for row in sorted(rows, key=lambda item: (item["sample_id"], item["witness_memory_id"]))
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score WorldMem witnesses with a write-time LLM value baseline.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--certificate-traces", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen36-27b")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--disable-thinking", action="store_true", help="Pass chat_template_kwargs={enable_thinking:false} for Qwen-style local servers.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    args = parser.parse_args()

    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    certificate_rows = read_jsonl(args.certificate_traces)
    rows = build_scoring_rows(certificate_rows, samples)
    if args.limit:
        rows = rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.out_dir / "scores.jsonl"
    existing = read_jsonl(scores_path) if scores_path.exists() else []
    done = {str(row.get("row_id", "")) for row in existing}
    pending = [row for row in rows if row["row_id"] not in done]

    def task(row: dict[str, Any]) -> dict[str, Any]:
        return score_one(row, args.endpoint, args.model, args.max_tokens, args.temperature, args.timeout, disable_thinking=args.disable_thinking)

    completed = len(existing)
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        futures = {pool.submit(task, row): row for row in pending}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # keep failed calls resumable without poisoning scores.
                result = {
                    **{key: row[key] for key in ("row_id", "sample_id", "update_memory_id", "witness_memory_id")},
                    "model": args.model,
                    "prompt_version": PROMPT_VERSION,
                    "error": repr(exc),
                }
                append_jsonl(args.out_dir / "errors.jsonl", result)
            else:
                append_jsonl(scores_path, result)
            completed += 1
            print(json.dumps({"completed": completed, "total": len(rows), "row_id": result["row_id"], "score": result.get("score"), "error": result.get("error", "")}, sort_keys=True), flush=True)

    final_rows = read_jsonl(scores_path)
    final_rows = [row for row in final_rows if str(row.get("row_id", "")) in {item["row_id"] for item in rows}]
    config = {
        "data_root": str(args.data_root),
        "certificate_traces": str(args.certificate_traces),
        "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
        "endpoint": args.endpoint,
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "disable_thinking": bool(args.disable_thinking),
        "limit": args.limit,
    }
    write_json(args.out_dir / "metrics.json", summarize_scores(final_rows, config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
