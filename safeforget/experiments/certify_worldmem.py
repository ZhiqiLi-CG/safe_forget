from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any
from urllib import request


from safeforget.certificate import execute_probe_record
from safeforget.probes import prepare_probe_records
from safeforget.selection import dedupe_update_witness_pairs, select_evenly_spaced, select_grouped_by_sample
from safeforget.worldmem import MemoryRecord, build_state_index, load_worldmem_samples
from safeforget.manifest import filter_worldmem_samples, load_sample_manifest


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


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


def _pair_key_from_parts(sample_id: str, update_memory_id: str, witness_memory_id: str, generation_seed: int = 0) -> tuple[str, str, str, int]:
    return (str(sample_id), str(update_memory_id), str(witness_memory_id), int(generation_seed))


def _pair_key(row: dict[str, Any]) -> tuple[str, str, str, int]:
    return _pair_key_from_parts(row.get("sample_id", ""), row.get("update_memory_id", ""), row.get("witness_memory_id", ""), row.get("generation_seed", 0))


def _chat(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: float,
    seed: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if seed is not None:
        payload["seed"] = seed
    encoded_payload = json.dumps(payload).encode("utf-8")
    req = request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=encoded_payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    with request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - start) * 1000.0
    content = data["choices"][0]["message"]["content"]
    return {"content": content, "usage": data.get("usage", {}), "latency_ms": elapsed_ms}


def _estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def _uncertified_trace(
    sample_id: str, checkpoint_id: str, update_memory_id: str, witness_memory_id: str, generation_seed: int, failure_stage: str, error: Exception | None = None,
) -> dict[str, Any]:
    trace = {
        "sample_id": sample_id, "checkpoint_id": checkpoint_id, "update_memory_id": update_memory_id,
        "witness_memory_id": witness_memory_id, "generation_seed": generation_seed,
        "status": "UNCERTIFIED", "failure_stage": failure_stage,
    }
    if error is not None:
        trace["error"] = repr(error)
    return trace


def _iter_update_witnesses(samples) -> list[tuple[str, str, MemoryRecord, MemoryRecord]]:
    rows: list[tuple[str, str, MemoryRecord, MemoryRecord]] = []
    for sample in samples:
        index = build_state_index(sample)
        by_id = {memory.memory_id: memory for memory in index.memories}
        for update_id, witness_ids in sorted(index.witness_by_update.items()):
            update = by_id.get(update_id)
            if update is None:
                continue
            for witness_id in witness_ids:
                witness = by_id.get(witness_id)
                if witness is None:
                    continue
                checkpoint_id = f"write:{update.memory_id}"
                rows.append((sample.sample_id, checkpoint_id, update, witness))
    return rows


def _probe_generation_prompt(witness: MemoryRecord, update: MemoryRecord, max_probes: int) -> str:
    return f"""You are creating prospective visual regression probes before an agent forgets a retired visual witness.

Retired witness memory:
{witness.content}

Compressed updated memory:
{update.content}

Write exactly {max_probes} future-facing probes as JSON. Each probe must test whether the compressed memory is behaviorally sufficient.
Rules:
- Do not include the old answer value itself in the question. Ask for the slot, not the value.
- Prefer visual_detail, stale_trap, identity, or evolution kinds.
- Use short natural questions that a future user might ask.
- key_terms must contain entity/slot words only, not old values.
Return only a JSON list of objects with keys kind, question, key_terms."""


def _answer_prompt(context_label: str, context: str, question: str) -> str:
    return f"""Answer the probe using only the provided {context_label}.
If the answer is not explicitly supported, reply exactly UNKNOWN.
Keep the answer short.

{context_label}:
{context}

Probe question: {question}

Answer:"""


def _render_report(metrics: dict[str, Any]) -> str:
    status_counts = metrics["status_counts"]
    lines = [
        "# WorldMem Executable Certificate Run",
        "",
        f"Update-witness pairs attempted: {metrics['num_update_witness_pairs']}.",
        f"Prepared probes: {metrics['num_prepared_probes']}; executed probes: {metrics['num_executed_probes']}.",
        "",
        "## Certificate Status",
        "",
        "| Status | Count |",
        "| --- | ---: |",
    ]
    for status in ("PASS", "FAIL", "UNCERTIFIED", "PENDING", "GENERATION_ERROR"):
        if status_counts.get(status, 0):
            lines.append(f"| {status} | {status_counts[status]} |")
    lines.extend(
        [
            "",
            "## No-Leak Audit",
            "",
            f"Probe records with forbidden old-value terms removed: {metrics['records_with_forbidden_terms_removed']}.",
            f"Forbidden terms removed total: {metrics['forbidden_terms_removed_total']}.",
            "",
            "Query-time keys use sanitized probes and key terms only; raw generation prompts and raw answers are retained only in the offline trace artifact for audit.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate probes for WorldMemArena update-witness pairs, execute both branches, and write the certificate rows.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--limit-updates", type=int, default=20)
    parser.add_argument("--selection", choices=("evenly_spaced", "sample_grouped"), default="evenly_spaced")
    parser.add_argument("--limit-samples", type=int, default=20)
    parser.add_argument("--pairs-per-sample", type=int, default=4)
    parser.add_argument("--max-probes", type=int, default=2)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--include-domain", action="append", default=[])
    parser.add_argument("--include-family", action="append", default=[])
    parser.add_argument("--include-dataset", action="append", default=[])
    parser.add_argument("--resume", action="store_true", help="Skip update-witness pairs that already have trace rows in out-dir.")
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--generator-endpoint", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--generator-model", default="gemma-4-31b-it")
    parser.add_argument("--executor-endpoint", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--executor-model", default="gemma-4-31b-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        for name in ("prompts.jsonl", "raw_generations.jsonl", "probes.jsonl", "traces.jsonl", "errors.jsonl", "execution_requests.jsonl"):
            path = args.out_dir / name
            if path.exists():
                path.unlink()

    existing_traces = _read_jsonl(args.out_dir / "traces.jsonl") if args.resume else []
    existing_probes = _read_jsonl(args.out_dir / "probes.jsonl") if args.resume else []
    existing_generations = _read_jsonl(args.out_dir / "raw_generations.jsonl") if args.resume else []
    completed_pairs = {_pair_key(row) for row in existing_traces if all(str(row.get(key, "")) for key in ("sample_id", "update_memory_id", "witness_memory_id"))}

    config = {
        "data_root": str(args.data_root),
        "small_only": bool(args.small_only),
        "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
        "include_domain": list(args.include_domain),
        "include_family": list(args.include_family),
        "include_dataset": list(args.include_dataset),
        "limit_updates": args.limit_updates,
        "selection": args.selection,
        "limit_samples": args.limit_samples,
        "pairs_per_sample": args.pairs_per_sample,
        "max_probes": args.max_probes,
        "generator_endpoint": args.generator_endpoint,
        "generator_model": args.generator_model,
        "executor_endpoint": args.executor_endpoint,
        "executor_model": args.executor_model,
        "temperature": args.temperature,
        "timeout": args.timeout,
        "resume": bool(args.resume),
        "probe_seeds": args.probe_seeds,
        "prompt_version": "worldmem_executable_certificate_v1",
    }
    _write_json(args.out_dir / "config.json", config)

    samples = load_worldmem_samples(args.data_root, small_only=args.small_only)
    samples = filter_worldmem_samples(
        samples,
        manifest_ids=load_sample_manifest(args.sample_manifest),
        include_domains=set(args.include_domain),
        include_families=set(args.include_family),
        include_datasets=set(args.include_dataset),
    )
    all_pairs = _iter_update_witnesses(samples)
    if args.selection == "sample_grouped":
        pairs = select_grouped_by_sample(all_pairs, args.limit_samples, args.pairs_per_sample)
        if args.limit_updates >= 0:
            pairs = pairs[: args.limit_updates]
    else:
        pairs = select_evenly_spaced(all_pairs, args.limit_updates)
    pairs = dedupe_update_witness_pairs(pairs)
    pairs = [(*pair, generation_seed) for pair in pairs for generation_seed in args.probe_seeds]
    status_counts: Counter[str] = Counter(str(row.get("status", "PENDING")) for row in existing_traces)
    prepared = len(existing_probes)
    executed = len(existing_traces)
    forbidden_records = sum(1 for row in existing_probes if row.get("forbidden_terms_removed"))
    forbidden_terms_total = sum(len(row.get("forbidden_terms_removed", [])) for row in existing_probes)
    generator_latency = [float(row["latency_ms"]) for row in existing_generations if row.get("latency_ms") is not None]
    executor_latency = []
    for row in existing_traces:
        for key in ("compressed_latency_ms", "witness_latency_ms"):
            if row.get(key) is not None:
                executor_latency.append(float(row[key]))

    for pair_index, (sample_id, checkpoint_id, update, witness, generation_seed) in enumerate(pairs):
        if _pair_key_from_parts(sample_id, update.memory_id, witness.memory_id, generation_seed) in completed_pairs:
            continue
        prompt = _probe_generation_prompt(witness, update, args.max_probes)
        _append_jsonl(
            args.out_dir / "prompts.jsonl",
            {
                "sample_id": sample_id,
                "checkpoint_id": checkpoint_id,
                "update_memory_id": update.memory_id,
                "witness_memory_id": witness.memory_id,
                "prompt": prompt,
                "generation_seed": generation_seed,
                "prompt_est_tokens": _estimate_tokens(prompt),
            },
        )
        try:
            generation = _chat(
                args.generator_endpoint,
                args.generator_model,
                [
                    {"role": "system", "content": "You output only valid JSON. Do not explain, reason, or use markdown."},
                    {"role": "user", "content": prompt + "\n\nOutput must begin with [ and end with ]."},
                ],
                max_tokens=768,
                temperature=args.temperature,
                timeout=args.timeout,
                seed=generation_seed,
            )
            generator_latency.append(generation["latency_ms"])
            _append_jsonl(
                args.out_dir / "raw_generations.jsonl",
                {
                    "sample_id": sample_id,
                    "checkpoint_id": checkpoint_id,
                    "update_memory_id": update.memory_id,
                    "witness_memory_id": witness.memory_id,
                    "content": generation["content"],
                    "generation_seed": generation_seed,
                    "usage": generation.get("usage", {}),
                    "latency_ms": generation["latency_ms"],
                },
            )
            records = prepare_probe_records(sample_id, checkpoint_id, update, witness, generation["content"])[: args.max_probes]
        except Exception as exc:  # noqa: BLE001
            status_counts["UNCERTIFIED"] += 1
            executed += 1
            _append_jsonl(
                args.out_dir / "errors.jsonl",
                {
                    "stage": "generation",
                    "sample_id": sample_id,
                    "checkpoint_id": checkpoint_id,
                    "update_memory_id": update.memory_id,
                    "witness_memory_id": witness.memory_id,
                    "generation_seed": generation_seed,
                    "error": repr(exc),
                },
            )
            print(json.dumps({"pair": pair_index, "error": repr(exc)}), flush=True)
            _append_jsonl(
                args.out_dir / "traces.jsonl",
                _uncertified_trace(sample_id, checkpoint_id, update.memory_id, witness.memory_id, generation_seed, "generation", exc),
            )
            continue

        valid_probe_count = 0
        for record in records:
            prepared += 1
            record["generation_seed"] = generation_seed
            record["probe_id"] = f"{record['probe_id']}:seed:{generation_seed}"
            forbidden_removed = len(record["forbidden_terms_removed"])
            forbidden_terms_total += forbidden_removed
            if forbidden_removed:
                forbidden_records += 1
            _append_jsonl(args.out_dir / "probes.jsonl", record)

            quality = record.get("probe_quality", {})
            audit = record.get("no_leak_audit", {})
            if not quality.get("is_valid") or not audit.get("is_safe"):
                trace = dict(record)
                trace.update({"status": "UNCERTIFIED", "failure_stage": "probe_validation"})
                status_counts["UNCERTIFIED"] += 1
                executed += 1
                _append_jsonl(args.out_dir / "traces.jsonl", trace)
                continue
            valid_probe_count += 1
            compressed_prompt = _answer_prompt("compressed updated memory", update.content, record["sanitized_question"])
            witness_context = "\n".join(["Retired witness:", witness.content, "Compressed updated memory:", update.content])
            witness_prompt = _answer_prompt("retired witness plus updated memory", witness_context, record["sanitized_question"])
            try:
                answer_system = {"role": "system", "content": "Answer with a short phrase or exactly UNKNOWN. Do not explain."}
                compressed_messages = [answer_system, {"role": "user", "content": compressed_prompt}]
                _append_jsonl(
                    args.out_dir / "execution_requests.jsonl",
                    {
                        "sample_id": sample_id,
                        "update_memory_id": update.memory_id,
                        "witness_memory_id": witness.memory_id,
                        "generation_seed": generation_seed,
                        "probe_id": record["probe_id"],
                        "branch": "compressed",
                        "endpoint": args.executor_endpoint,
                        "model": args.executor_model,
                        "messages": compressed_messages,
                        "max_tokens": 96,
                        "temperature": 0.0,
                        "timeout": args.timeout,
                        "seed": generation_seed,
                    },
                )
                compressed = _chat(
                    args.executor_endpoint,
                    args.executor_model,
                    compressed_messages,
                    max_tokens=96,
                    temperature=0.0,
                    timeout=args.timeout,
                    seed=generation_seed,
                )
                witness_messages = [answer_system, {"role": "user", "content": witness_prompt}]
                _append_jsonl(
                    args.out_dir / "execution_requests.jsonl",
                    {
                        "sample_id": sample_id,
                        "update_memory_id": update.memory_id,
                        "witness_memory_id": witness.memory_id,
                        "generation_seed": generation_seed,
                        "probe_id": record["probe_id"],
                        "branch": "witness",
                        "endpoint": args.executor_endpoint,
                        "model": args.executor_model,
                        "messages": witness_messages,
                        "max_tokens": 96,
                        "temperature": 0.0,
                        "timeout": args.timeout,
                        "seed": generation_seed,
                    },
                )
                witness_answer = _chat(
                    args.executor_endpoint,
                    args.executor_model,
                    witness_messages,
                    max_tokens=96,
                    temperature=0.0,
                    timeout=args.timeout,
                    seed=generation_seed,
                )
                executor_latency.extend([compressed["latency_ms"], witness_answer["latency_ms"]])
                executed_record = execute_probe_record(record, compressed["content"].strip(), witness_answer["content"].strip())
                executed_record.update(
                    {
                        "compressed_prompt_est_tokens": _estimate_tokens(compressed_prompt),
                        "witness_prompt_est_tokens": _estimate_tokens(witness_prompt),
                        "compressed_usage": compressed.get("usage", {}),
                        "witness_usage": witness_answer.get("usage", {}),
                        "compressed_latency_ms": compressed["latency_ms"],
                        "witness_latency_ms": witness_answer["latency_ms"],
                    }
                )
                status_counts[executed_record["status"]] += 1
                executed += 1
                _append_jsonl(args.out_dir / "traces.jsonl", executed_record)
            except Exception as exc:  # noqa: BLE001
                status_counts["UNCERTIFIED"] += 1
                executed += 1
                _append_jsonl(args.out_dir / "errors.jsonl", {**record, "stage": "execution", "error": repr(exc)})
                trace = dict(record)
                trace.update({"status": "UNCERTIFIED", "failure_stage": "execution", "error": repr(exc)})
                _append_jsonl(args.out_dir / "traces.jsonl", trace)
        if valid_probe_count == 0:
            status_counts["UNCERTIFIED"] += 1
            executed += 1
            _append_jsonl(args.out_dir / "traces.jsonl", _uncertified_trace(sample_id, checkpoint_id, update.memory_id, witness.memory_id, generation_seed, "zero_valid_probes"))
        completed_pairs.add(_pair_key_from_parts(sample_id, update.memory_id, witness.memory_id, generation_seed))
        print(
            json.dumps(
                {
                    "pair": pair_index + 1,
                    "prepared": prepared,
                    "executed": executed,
                    "status_counts": dict(status_counts),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            flush=True,
        )

    metrics = {
        "config": config,
        "num_samples": len(samples),
        "num_update_witness_pairs": len(pairs),
        "num_prepared_probes": prepared,
        "num_executed_probes": executed,
        "status_counts": dict(status_counts),
        "records_with_forbidden_terms_removed": forbidden_records,
        "forbidden_terms_removed_total": forbidden_terms_total,
        "avg_generator_latency_ms": sum(generator_latency) / len(generator_latency) if generator_latency else 0.0,
        "avg_executor_latency_ms": sum(executor_latency) / len(executor_latency) if executor_latency else 0.0,
    }
    _write_json(args.out_dir / "metrics.json", metrics)
    (args.out_dir / "report.md").write_text(_render_report(metrics), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
