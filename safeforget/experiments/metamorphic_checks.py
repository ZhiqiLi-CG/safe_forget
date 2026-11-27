from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


from safeforget.metamorphic import classify_metamorphic_case
from safeforget.metamorphic import MetamorphicCase, run_metamorphic_suite


def _verifier(case: MetamorphicCase) -> str:
    return classify_metamorphic_case(case)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _render_report(metrics: dict[str, Any]) -> str:
    lines = ["# SafeForget Metamorphic Verifier Suite", "", f"Cases: {metrics['num_cases']}", "", "## Family Pass Rates", "", "| Family | Pass rate |", "| --- | ---: |"]
    for family, values in metrics["family_metrics"].items():
        lines.append(f"| {family} | {values['pass_rate']:.2%} |")
    lines.extend(["", "## No-leak gate", "", f"Passed: {metrics['no_leak_gate_passed']}", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic SafeForget metamorphic verifier tests.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = run_metamorphic_suite(_verifier)
    metrics = {key: value for key, value in result.items() if key != "traces"}
    _write_json(args.out_dir / "metrics.json", metrics)
    with (args.out_dir / "traces.jsonl").open("w", encoding="utf-8") as handle:
        for trace in result["traces"]:
            handle.write(json.dumps(trace, sort_keys=True) + "\n")
    (args.out_dir / "report.md").write_text(_render_report(metrics), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
