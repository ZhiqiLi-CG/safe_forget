from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import json
import mimetypes
from pathlib import Path
import time
from typing import Any
from urllib import request


from safeforget.verifier import classify_dual_execution
from safeforget.manifest import load_sample_manifest, sample_metadata_from_path

PRESERVE_STATUSES = {"FAIL", "UNCERTIFIED"}
STATUS_ORDER = {"FAIL": 0, "UNCERTIFIED": 1, "PASS": 2}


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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def iter_raw_memories(sample_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for block in sample_obj.get("memory_points", []) or []:
        for raw in block.get("memory_points", []) or []:
            if isinstance(raw, dict) and raw.get("memory_id"):
                by_id[str(raw["memory_id"])] = raw
    return by_id


def collect_attachment_map(sample_obj: dict[str, Any]) -> dict[str, str]:
    attachments: dict[str, str] = {}
    for session in sample_obj.get("sessions", []) or []:
        for turn in session.get("dialogue", []) or []:
            for attachment in turn.get("attachments", []) or []:
                if not isinstance(attachment, dict):
                    continue
                image_id = str(attachment.get("image_id", "")).strip()
                file_path = str(attachment.get("file_path", "")).strip()
                if image_id and file_path:
                    attachments[image_id] = file_path.replace("\\", "/")
    return attachments


def resolve_memory_image_path(sample_path: Path, sample_obj: dict[str, Any], raw_memory: dict[str, Any]) -> Path | None:
    sample_path = Path(sample_path)
    sample_dir = sample_path.parent
    image_id = str(raw_memory.get("image_id") or raw_memory.get("_image_path") or "").strip()
    candidates: list[Path] = []

    attachment_map = collect_attachment_map(sample_obj)
    if image_id and image_id in attachment_map:
        path = Path(attachment_map[image_id])
        candidates.append(path if path.is_absolute() else sample_dir / path)

    for key in ("file_path", "image_path", "image_file"):
        value = str(raw_memory.get(key) or "").strip()
        if value:
            path = Path(value.replace("\\", "/"))
            candidates.append(path if path.is_absolute() else sample_dir / path)

    if image_id:
        name = image_id if Path(image_id).suffix else f"{image_id}.png"
        candidates.append(sample_dir / "images" / str(sample_obj.get("sample_id", "")) / name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_sample_lookup(data_root: Path, manifest_path: Path | None = None) -> dict[str, dict[str, Any]]:
    data_root = Path(data_root)
    manifest_ids = load_sample_manifest(manifest_path)
    lookup: dict[str, dict[str, Any]] = {}
    for path in sorted(data_root.rglob("*.json")):
        if path.name == "small_ids.json" or ".cache" in path.parts:
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            continue
        sample_id = str(obj.get("sample_id", ""))
        if not sample_id or (manifest_ids is not None and sample_id not in manifest_ids):
            continue
        metadata = sample_metadata_from_path(data_root, path)
        raw_by_id = iter_raw_memories(obj)
        lookup[sample_id] = {"path": path, "obj": obj, "raw_by_id": raw_by_id, **metadata}
    return lookup


def enrich_certificate_rows(rows: list[dict[str, Any]], sample_lookup: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row.get("sample_id", ""))
        sample = sample_lookup.get(sample_id)
        if sample is None:
            continue
        raw_by_id = sample["raw_by_id"]
        witness = raw_by_id.get(str(row.get("witness_memory_id", "")))
        update = raw_by_id.get(str(row.get("update_memory_id", "")))
        if witness is None or update is None:
            continue
        image_path = resolve_memory_image_path(Path(sample["path"]), sample["obj"], witness)
        out = dict(row)
        out.update({
            "sample_path": str(sample["path"]),
            "dataset": sample.get("dataset", ""),
            "domain": sample.get("domain", ""),
            "family": sample.get("family", ""),
            "witness_content": str(witness.get("memory_content", "")),
            "update_content": str(update.get("memory_content", "")),
            "image_path": str(image_path) if image_path else "",
            "image_id": str(witness.get("image_id") or witness.get("_image_path") or ""),
        })
        enriched.append(out)
    return enriched


def _usable_probe(row: dict[str, Any]) -> bool:
    return bool(
        str(row.get("sample_id", "")).strip()
        and str(row.get("witness_memory_id", "")).strip()
        and str(row.get("probe_id", "")).strip()
        and str(row.get("sanitized_question", "")).strip()
        and str(row.get("update_content", "")).strip()
        and str(row.get("witness_content", "")).strip()
        and str(row.get("image_path", "")).strip()
    )


def select_validation_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    usable = [row for row in rows if _usable_probe(row)]
    usable.sort(key=lambda row: (
        str(row.get("family", "")),
        STATUS_ORDER.get(str(row.get("status", "")).upper(), 9),
        str(row.get("sample_id", "")),
        str(row.get("witness_memory_id", "")),
        str(row.get("probe_id", "")),
    ))
    selected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in usable:
        buckets[(str(row.get("family", "")), str(row.get("status", "")).upper())].append(row)
    bucket_keys = sorted(buckets)
    while bucket_keys and (limit <= 0 or len(selected) < limit):
        progressed = False
        for key in list(bucket_keys):
            bucket = buckets[key]
            while bucket:
                row = bucket.pop(0)
                pair_key = (str(row.get("sample_id", "")), str(row.get("witness_memory_id", "")))
                if pair_key in seen_pairs:
                    continue
                selected.append(row)
                seen_pairs.add(pair_key)
                progressed = True
                break
            if not bucket:
                bucket_keys.remove(key)
            if limit > 0 and len(selected) >= limit:
                break
        if not progressed:
            break
    selected.sort(key=lambda row: str(row.get("probe_id", "")))
    return selected


def _pair_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("sample_id", "")), str(row.get("witness_memory_id", "")))


def _certificate_status(rows: list[dict[str, Any]], field: str) -> str:
    statuses = [_status(row.get(field)) for row in rows]
    if not statuses:
        return "UNCERTIFIED"
    return sorted(statuses, key=lambda status: STATUS_ORDER.get(status, 9))[0]


def _pair_selection_status(rows: list[dict[str, Any]]) -> str:
    return _certificate_status(rows, "status")


def select_complete_witness_rows(rows: list[dict[str, Any]], witness_limit: int) -> list[dict[str, Any]]:
    usable = [row for row in rows if _usable_probe(row)]
    usable.sort(key=lambda row: (
        str(row.get("family", "")),
        str(row.get("sample_id", "")),
        str(row.get("witness_memory_id", "")),
        str(row.get("probe_id", "")),
    ))
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in usable:
        by_pair[_pair_key(row)].append(row)

    buckets: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for pair, pair_rows in by_pair.items():
        family = str(pair_rows[0].get("family", ""))
        status = _pair_selection_status(pair_rows)
        buckets[(family, status)].append(pair)
    for pairs in buckets.values():
        pairs.sort()

    selected_pairs: list[tuple[str, str]] = []
    bucket_keys = sorted(buckets, key=lambda item: (item[0], STATUS_ORDER.get(item[1], 9)))
    while bucket_keys and (witness_limit <= 0 or len(selected_pairs) < witness_limit):
        progressed = False
        for key in list(bucket_keys):
            pairs = buckets[key]
            if pairs:
                selected_pairs.append(pairs.pop(0))
                progressed = True
            if not pairs:
                bucket_keys.remove(key)
            if witness_limit > 0 and len(selected_pairs) >= witness_limit:
                break
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    for pair in selected_pairs:
        selected.extend(by_pair[pair])
    selected.sort(key=lambda row: (str(row.get("sample_id", "")), str(row.get("witness_memory_id", "")), str(row.get("probe_id", ""))))
    return selected


def encode_image_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    data = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _answer_system() -> dict[str, str]:
    return {"role": "system", "content": "Answer with a short phrase or exactly UNKNOWN. Do not explain."}


def build_text_messages(row: dict[str, Any], branch: str) -> list[dict[str, str]]:
    question = str(row.get("sanitized_question", "")).strip()
    update = str(row.get("update_content", "")).strip()
    witness = str(row.get("witness_content", "")).strip()
    if branch == "compressed":
        context_label = "compressed updated memory"
        context = update
    elif branch == "text_witness":
        context_label = "retired witness plus updated memory"
        context = f"Retired witness:\n{witness}\nCompressed updated memory:\n{update}"
    else:
        raise ValueError(f"unknown text branch: {branch}")
    prompt = f"""Answer the probe using only the provided {context_label}.
If the answer is not explicitly supported, reply exactly UNKNOWN.
Keep the answer short.

{context_label}:
{context}

Probe question: {question}

Answer:"""
    return [_answer_system(), {"role": "user", "content": prompt}]


def build_raw_image_messages(row: dict[str, Any], image_path: Path) -> list[dict[str, Any]]:
    question = str(row.get("sanitized_question", "")).strip()
    update = str(row.get("update_content", "")).strip()
    text = f"""Answer the probe using only the attached retired witness image and the compressed updated memory below.
If the answer is not explicitly supported by the image or updated memory, reply exactly UNKNOWN.
Keep the answer short.

Compressed updated memory:
{update}

Probe question: {question}

Answer:"""
    return [
        _answer_system(),
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}},
            ],
        },
    ]


def chat(endpoint: str, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float, timeout: float, seed: int | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if seed is not None:
        payload["seed"] = seed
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
        "content": data["choices"][0]["message"].get("content", ""),
        "usage": data.get("usage", {}),
        "latency_ms": (time.monotonic() - start) * 1000.0,
    }


def _status(value: object) -> str:
    status = str(value or "UNCERTIFIED").upper()
    return status if status in {"PASS", "FAIL", "UNCERTIFIED"} else "UNCERTIFIED"


def _preserved(status: str) -> bool:
    return _status(status) in PRESERVE_STATUSES


def validation_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("sample_id", "")), str(row.get("probe_id", "")))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    phat = successes / n
    denom = 1 + (z * z / n)
    center = (phat + (z * z) / (2 * n)) / denom
    margin = (z * ((phat * (1 - phat) / n + (z * z) / (4 * n * n)) ** 0.5)) / denom
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _basic_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    confusion: dict[str, dict[str, int]] = {s: {t: 0 for t in ("PASS", "FAIL", "UNCERTIFIED")} for s in ("PASS", "FAIL", "UNCERTIFIED")}
    status_agree = 0
    preserve_agree = 0
    image_supported = 0
    text_supported = 0
    text_preserved = 0
    image_preserved = 0
    for row in rows:
        text_status = _status(row.get("text_status"))
        image_status = _status(row.get("image_status"))
        text_keep = _preserved(text_status)
        image_keep = _preserved(image_status)
        confusion[text_status][image_status] += 1
        status_agree += int(text_status == image_status)
        preserve_agree += int(text_keep == image_keep)
        text_preserved += int(text_keep)
        image_preserved += int(image_keep)
        image_supported += int(str(row.get("image_witness_answer", "")).strip().upper() != "UNKNOWN")
        text_supported += int(str(row.get("text_witness_answer", "")).strip().upper() != "UNKNOWN")
    return {
        "n": n,
        "status_agreement": status_agree / n if n else 0.0,
        "status_agreement_count": status_agree,
        "status_agreement_n": n,
        "status_agreement_wilson95": wilson_interval(status_agree, n),
        "preservation_agreement": preserve_agree / n if n else 0.0,
        "preservation_agreement_count": preserve_agree,
        "preservation_agreement_n": n,
        "preservation_agreement_wilson95": wilson_interval(preserve_agree, n),
        "text_preserve_rate": text_preserved / n if n else 0.0,
        "image_preserve_rate": image_preserved / n if n else 0.0,
        "text_witness_supported_rate": text_supported / n if n else 0.0,
        "image_witness_supported_rate": image_supported / n if n else 0.0,
        "confusion": confusion,
    }


def _certificate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        sample_id, witness_id = _pair_key(row)
        if sample_id and witness_id:
            grouped[(sample_id, witness_id)].append(row)
    n = len(grouped)
    confusion: dict[str, dict[str, int]] = {s: {t: 0 for t in ("PASS", "FAIL", "UNCERTIFIED")} for s in ("PASS", "FAIL", "UNCERTIFIED")}
    status_agree = 0
    preserve_agree = 0
    for pair_rows in grouped.values():
        text_status = _certificate_status(pair_rows, "text_status")
        image_status = _certificate_status(pair_rows, "image_status")
        confusion[text_status][image_status] += 1
        status_agree += int(text_status == image_status)
        preserve_agree += int(_preserved(text_status) == _preserved(image_status))
    return {
        "certificate_n": n,
        "certificate_status_agreement": status_agree / n if n else 0.0,
        "certificate_status_agreement_count": status_agree,
        "certificate_status_agreement_wilson95": wilson_interval(status_agree, n),
        "certificate_preservation_agreement": preserve_agree / n if n else 0.0,
        "certificate_preservation_agreement_count": preserve_agree,
        "certificate_preservation_agreement_wilson95": wilson_interval(preserve_agree, n),
        "certificate_confusion": confusion,
    }


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = _basic_metrics(rows)
    metrics.update(_certificate_metrics(rows))
    by_family: dict[str, Any] = {}
    for family in sorted({str(row.get("family", "")) for row in rows}):
        subset = [row for row in rows if str(row.get("family", "")) == family]
        if subset:
            family_metrics = _basic_metrics(subset)
            family_metrics.update(_certificate_metrics(subset))
            by_family[family] = family_metrics
    metrics["by_family"] = by_family
    return metrics

def render_report(metrics: dict[str, Any]) -> str:
    summary = metrics["summary"]
    lines = [
        "# WorldMem Raw-Image Validation",
        "",
        f"Rows evaluated: {summary['n']}.",
        f"Status agreement: {summary['status_agreement']:.4f} (95% Wilson CI [{summary['status_agreement_wilson95'][0]:.4f}, {summary['status_agreement_wilson95'][1]:.4f}]).",
        f"Preservation agreement: {summary['preservation_agreement']:.4f} (95% Wilson CI [{summary['preservation_agreement_wilson95'][0]:.4f}, {summary['preservation_agreement_wilson95'][1]:.4f}]).",
        f"Certificate-level preservation agreement: {summary.get('certificate_preservation_agreement', 0.0):.4f} over {summary.get('certificate_n', 0)} witnesses.",
        f"Text witness support rate: {summary['text_witness_supported_rate']:.4f}.",
        f"Raw-image witness support rate: {summary['image_witness_supported_rate']:.4f}.",
        "",
        "## Status Confusion",
        "",
        "Rows are text-witness Qwen3-VL statuses; columns are raw-image Qwen3-VL statuses.",
        "",
        "| Text \\ image | PASS | FAIL | UNCERTIFIED |",
        "| --- | ---: | ---: | ---: |",
    ]
    for status in ("PASS", "FAIL", "UNCERTIFIED"):
        row = summary["confusion"][status]
        lines.append(f"| {status} | {row['PASS']} | {row['FAIL']} | {row['UNCERTIFIED']} |")
    if summary.get("by_family"):
        lines.extend(["", "## Family Slices", "", "| Family | n | Preserve agreement | Status agreement |", "| --- | ---: | ---: | ---: |"] )
        for family, row in sorted(summary["by_family"].items()):
            lines.append(f"| {family} | {row['n']} | {row['preservation_agreement']:.4f} | {row['status_agreement']:.4f} |")
    return "\n".join(lines) + "\n"


def run_validation(rows: list[dict[str, Any]], endpoint: str, model: str, max_tokens: int, timeout: float, seed: int | None, out_dir: Path, resume: bool) -> list[dict[str, Any]]:
    trace_path = out_dir / "traces.jsonl"
    existing = read_jsonl(trace_path) if resume and trace_path.exists() else []
    done = {validation_key(row) for row in existing}
    output_rows = list(existing)
    if not resume and trace_path.exists():
        trace_path.unlink()

    for idx, row in enumerate(rows, start=1):
        if validation_key(row) in done:
            continue
        image_path = Path(str(row["image_path"]))
        calls: dict[str, dict[str, Any]] = {}
        try:
            calls["compressed"] = chat(endpoint, model, build_text_messages(row, "compressed"), max_tokens, 0.0, timeout, seed)
            calls["text_witness"] = chat(endpoint, model, build_text_messages(row, "text_witness"), max_tokens, 0.0, timeout, seed)
            calls["image_witness"] = chat(endpoint, model, build_raw_image_messages(row, image_path), max_tokens, 0.0, timeout, seed)
            text_status = _status(classify_dual_execution(calls["compressed"]["content"], calls["text_witness"]["content"]))
            image_status = _status(classify_dual_execution(calls["compressed"]["content"], calls["image_witness"]["content"]))
            out = {
                **{k: row.get(k) for k in ("sample_id", "dataset", "domain", "family", "update_memory_id", "witness_memory_id", "probe_id", "status", "sanitized_question", "image_id", "image_path")},
                "compressed_answer": calls["compressed"]["content"].strip(),
                "text_witness_answer": calls["text_witness"]["content"].strip(),
                "image_witness_answer": calls["image_witness"]["content"].strip(),
                "text_status": text_status,
                "image_status": image_status,
                "primary_text_status": _status(row.get("status")),
                "compressed_usage": calls["compressed"].get("usage", {}),
                "text_witness_usage": calls["text_witness"].get("usage", {}),
                "image_witness_usage": calls["image_witness"].get("usage", {}),
                "compressed_latency_ms": calls["compressed"].get("latency_ms"),
                "text_witness_latency_ms": calls["text_witness"].get("latency_ms"),
                "image_witness_latency_ms": calls["image_witness"].get("latency_ms"),
            }
        except Exception as exc:  # noqa: BLE001
            out = {
                **{k: row.get(k) for k in ("sample_id", "dataset", "domain", "family", "update_memory_id", "witness_memory_id", "probe_id", "status", "sanitized_question", "image_id", "image_path")},
                "text_status": "UNCERTIFIED",
                "image_status": "UNCERTIFIED",
                "primary_text_status": _status(row.get("status")),
                "error": repr(exc),
            }
        append_jsonl(trace_path, out)
        output_rows.append(out)
        print(json.dumps({"completed": idx, "probe_id": row.get("probe_id"), "text_status": out.get("text_status"), "image_status": out.get("image_status")}, ensure_ascii=False, sort_keys=True), flush=True)
    return output_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute the certificate probes against the original witness images with a vision-language model.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--certificate-traces", required=True, type=Path)
    parser.add_argument("--sample-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8012/v1")
    parser.add_argument("--model", default="qwen3-vl-2b-instruct")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--selection-mode", choices=["one_probe_per_witness", "complete_witnesses"], default="one_probe_per_witness")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only build and write the selected manifest.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "data_root": str(args.data_root),
        "certificate_traces": str(args.certificate_traces),
        "sample_manifest": str(args.sample_manifest) if args.sample_manifest else "",
        "endpoint": args.endpoint,
        "model": args.model,
        "limit": args.limit,
        "selection_mode": args.selection_mode,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "seed": args.seed,
        "prompt_version": "worldmem_raw_image_validation_v1",
    }
    write_json(args.out_dir / "config.json", config)

    sample_lookup = load_sample_lookup(args.data_root, args.sample_manifest)
    enriched = enrich_certificate_rows(read_jsonl(args.certificate_traces), sample_lookup)
    if args.selection_mode == "complete_witnesses":
        selected = select_complete_witness_rows(enriched, args.limit)
    else:
        selected = select_validation_rows(enriched, args.limit)
    selected_manifest = args.out_dir / "selected_rows.jsonl"
    if selected_manifest.exists():
        selected_manifest.unlink()
    for row in selected:
        append_jsonl(selected_manifest, row)

    if args.dry_run:
        write_json(args.out_dir / "metrics.json", {"config": config, "summary": {"n": 0}, "selected": len(selected)})
        return 0

    traces = run_validation(selected, args.endpoint, args.model, args.max_tokens, args.timeout, args.seed, args.out_dir, args.resume)
    metrics = {"config": config, "summary": summarize_metrics(traces), "selected": len(selected)}
    write_json(args.out_dir / "metrics.json", metrics)
    (args.out_dir / "report.md").write_text(render_report(metrics), encoding="utf-8")
    print(json.dumps(metrics["summary"], ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
