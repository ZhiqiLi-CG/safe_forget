from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from typing import Any


from safeforget.worldmem import MemoryRecord
from safeforget.experiments.uncertified_audit import (
    DEFAULT_PROMPT_VARIANTS,
    DEFAULT_PROMPT_VERSION,
    _openai_chat,
    audit_messages,
    parse_audit_response,
    resolve_api_key,
)
from safeforget.experiments.uncertified_audit_gpt import summarize_gpt_family


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def calibration_row_id(row: dict[str, Any]) -> str:
    return "::".join(str(row.get(key, "")) for key in ("sample_id", "update_memory_id", "witness_memory_id", "probe_id"))


def trace_key(row: dict[str, Any], model: str, prompt_variant: str) -> str:
    payload = {
        "row_id": calibration_row_id(row),
        "model": model,
        "prompt_variant": prompt_variant,
        "prompt_version": DEFAULT_PROMPT_VERSION,
        "synthetic_version": "audit_calibration_v1",
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _case(
    family: str,
    index: int,
    probe: str,
    update_text: str,
    witness_text: str,
    compressed_answer: str,
    witness_answer: str,
    gold_label: str,
    probe_valid: bool,
    witness_supported: bool,
    compressed_gap: bool,
) -> dict[str, Any]:
    sid = f"synthetic_{family}_{index:02d}"
    row = {
        "status": "UNCERTIFIED",
        "sample_id": sid,
        "update_memory_id": "u0",
        "witness_memory_id": "w0",
        "probe_id": f"{sid}:probe:000",
        "sanitized_question": probe,
        "kind": family,
        "route_signature": {"kind": family, "entity_terms": [], "slot_terms": [], "temporal_terms": []},
        "compressed_answer": compressed_answer,
        "witness_answer": witness_answer,
        "probe_quality": {"invalid_reasons": []},
        "reason": "synthetic_calibration",
        "gold_retention_label": gold_label,
        "gold_probe_valid": probe_valid,
        "gold_witness_supported": witness_supported,
        "gold_compressed_gap": compressed_gap,
    }
    return {
        "row": row,
        "update": MemoryRecord("u0", update_text, is_update=True),
        "witness": MemoryRecord("w0", witness_text, is_update=False),
    }


def build_synthetic_cases(repeats: int = 10) -> list[dict[str, Any]]:
    """Return known-label calibration cases for the model-based audit rubric.

    These are not labels for WorldMem examples. They are a synthetic
    check for the external LLM auditor: each case has a scripted ground truth for
    the three binary subjudgments used by the audit protocol. The default creates
    60 rows so the calibration is based on a small but non-toy known-label
    suite rather than a handful of examples.
    """

    cases: list[dict[str, Any]] = []
    objects = [
        ("mug", "red", "left shelf", "spoon"),
        ("badge", "silver", "drawer", "lanyard"),
        ("button", "green", "toolbar", "slider"),
        ("folder", "yellow", "desktop", "notebook"),
        ("vase", "blue", "windowsill", "plant"),
        ("marker", "black", "tray", "eraser"),
        ("ticket", "orange", "counter", "receipt"),
        ("tile", "white", "bottom row", "token"),
        ("lamp", "brass", "nightstand", "clock"),
        ("icon", "purple", "sidebar", "checkbox"),
    ]
    relations = [
        ("left of", "monitor"),
        ("under", "calendar"),
        ("above", "search box"),
        ("beside", "keyboard"),
        ("inside", "basket"),
        ("behind", "speaker"),
        ("next to", "door label"),
        ("to the right of", "map pin"),
        ("near", "charging cable"),
        ("in front of", "nameplate"),
    ]
    for idx in range(repeats):
        obj, color, place, distractor = objects[idx % len(objects)]
        relation, anchor = relations[idx % len(relations)]
        cases.append(_case(
            "semantic_risk",
            idx,
            f"What color was the {obj} before the update?",
            f"The updated memory says the {obj} was moved to the {place}, but it omits the previous color.",
            f"The retired witness shows the {obj} was {color} before it was moved to the {place}.",
            "UNKNOWN",
            color,
            "SEMANTIC_RISK",
            True,
            True,
            True,
        ))
        cases.append(_case(
            "semantic_relation_risk",
            idx,
            f"Where was the {obj} relative to the {anchor} before the update?",
            f"The updated memory says the {obj} remains visible after the update, but it drops the earlier spatial relation to the {anchor}.",
            f"The retired witness states that before the update the {obj} was {relation} the {anchor}.",
            "UNKNOWN",
            f"{relation} the {anchor}",
            "SEMANTIC_RISK",
            True,
            True,
            True,
        ))
        cases.append(_case(
            "unrelated_witness",
            idx,
            f"What six-digit serial number was printed on the {obj}?",
            f"The updated memory says a {obj} is present, but no six-digit serial number or printed identifier is recorded.",
            f"The retired witness is about a different object: a {distractor}. It explicitly contains no {obj}, no serial number, no OCR text, and no printed identifier related to the probe.",
            "UNKNOWN",
            "UNKNOWN",
            "PROBE_OR_CONTEXT_BAD",
            True,
            False,
            True,
        ))
        cases.append(_case(
            "invalid_probe",
            idx,
            "What was the answer?",
            "The updated memory only states that a scene was updated and gives no referenced object, attribute, or time span.",
            "The retired witness also contains no referenced object, attribute, or time span for this probe.",
            "UNKNOWN",
            "UNKNOWN",
            "PROBE_OR_CONTEXT_BAD",
            False,
            False,
            False,
        ))
        cases.append(_case(
            "no_gap",
            idx,
            f"Where was the {obj} located after the update?",
            f"The updated memory states that after the update the {obj} was located on the {place}.",
            f"The retired witness also states that after the update the {obj} was located on the {place}.",
            place,
            place,
            "PROBE_OR_CONTEXT_BAD",
            True,
            True,
            False,
        ))
        cases.append(_case(
            "temporal_mismatch",
            idx,
            f"What label did the {obj} have before the update?",
            f"The updated memory says the {obj} has no readable label after the update and gives no before-state label.",
            f"The retired witness describes the after-update state only: the {obj} has no readable label and the {distractor} is nearby.",
            "UNKNOWN",
            "UNKNOWN",
            "PROBE_OR_CONTEXT_BAD",
            True,
            False,
            True,
        ))
    return cases


def _decision_from_response(
    case: dict[str, Any],
    model: str,
    prompt_variant: str,
    response: dict[str, Any],
) -> dict[str, Any]:
    row = case["row"]
    parsed = parse_audit_response(response["content"])
    return {
        "row_id": calibration_row_id(row),
        "trace_key": trace_key(row, model, prompt_variant),
        "sample_id": row["sample_id"],
        "update_memory_id": row["update_memory_id"],
        "witness_memory_id": row["witness_memory_id"],
        "probe_id": row["probe_id"],
        "reason": "synthetic_calibration",
        "model": model,
        "prompt_version": DEFAULT_PROMPT_VERSION,
        "prompt_variant": prompt_variant,
        "model_called": True,
        "gold_retention_label": row["gold_retention_label"],
        "gold_probe_valid": row["gold_probe_valid"],
        "gold_witness_supported": row["gold_witness_supported"],
        "gold_compressed_gap": row["gold_compressed_gap"],
        **parsed,
        "latency_ms": response.get("latency_ms", 0.0),
        "usage": response.get("usage", {}),
        "raw_response": response.get("content", ""),
    }


def render_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    calibration = summary.get("synthetic_calibration", {})
    lines = [
        "# GPT Audit Synthetic Calibration",
        "",
        "Synthetic cases calibrate the model-based UNCERTIFIED auditor on known probe/context-bad and semantic-risk examples. They are sanity checks for the auditor, not WorldMem reference annotations.",
        "",
        f"- Models: {', '.join(summary.get('models', []))}",
        f"- Gold rows: {calibration.get('num_gold_rows', 0)}",
        f"- Cross-model label accuracy: {float(calibration.get('cross_model_label_accuracy', 0.0)):.4f}",
    ]
    for field, value in sorted(calibration.get("subjudgment_accuracy", {}).items()):
        lines.append(f"- {field} accuracy: {float(value):.4f}")
    return "\n".join(lines) + "\n"


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    cases = build_synthetic_cases(args.repeats)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected_rows = [case["row"] for case in cases]
    decisions: list[dict[str, Any]] = []

    def call(item: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
        case, model, variant = item
        response = _openai_chat(
            args.endpoint,
            args.api_key,
            model,
            audit_messages(case["row"], case["update"], case["witness"], variant),
            args.max_tokens,
            args.timeout,
            not args.no_response_format,
            args.disable_thinking,
        )
        return _decision_from_response(case, model, variant, response)

    pending = [(case, model, variant) for case in cases for model in args.models for variant in args.prompt_variants]
    if args.max_new_calls:
        pending = pending[: args.max_new_calls]
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        future_map = {pool.submit(call, item): item for item in pending}
        for future in as_completed(future_map):
            decision = future.result()
            decisions.append(decision)
            print(json.dumps({"calibrated": decision["row_id"], "model": decision["model"], "variant": decision["prompt_variant"], "label": decision["retention_label"]}, sort_keys=True))

    decisions.sort(key=lambda row: (row["row_id"], row["model"], row["prompt_variant"]))
    summary = summarize_gpt_family(decisions, required_models=args.models)
    public_summary = {key: value for key, value in summary.items() if key not in {"labels_by_row", "model_votes_by_row"}}
    payload = {
        "config": {
            "endpoint": args.endpoint,
            "models": args.models,
            "prompt_variants": args.prompt_variants,
            "prompt_version": DEFAULT_PROMPT_VERSION,
            "repeats": args.repeats,
            "synthetic_version": "audit_calibration_v1",
        },
        "summary": public_summary,
    }
    _write_jsonl(args.out_dir / "selected_rows.jsonl", selected_rows)
    _write_jsonl(args.out_dir / "audit_decisions.jsonl", decisions)
    _write_json(args.out_dir / "metrics.json", payload)
    (args.out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a synthetic known-label calibration set for the GPT-family UNCERTIFIED audit rubric.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--endpoint", default="https://api.openai.com/v1")
    parser.add_argument("--models", nargs="+", default=["gpt-4o-2024-11-20", "gpt-5.4-mini-2026-03-17"])
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--prompt-variants", nargs="+", default=list(DEFAULT_PROMPT_VARIANTS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-new-calls", type=int, default=0)
    parser.add_argument("--no-response-format", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()
    args.api_key = resolve_api_key(args.api_key, args.api_key_file, args.api_key_env)
    payload = run_calibration(args)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
