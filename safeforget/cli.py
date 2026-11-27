"""Command line: `python -m safeforget <command> [options]` (or `safeforget <command>` after `pip install -e .`)."""
from __future__ import annotations

import importlib
import sys

COMMANDS = {  # command: (module in safeforget.experiments, what it does)
    "manifests": ("build_manifests", "build the WorldMemArena sample manifests"),
    "certify": ("certify_worldmem", "generate probes, execute both branches, write the certificate rows"),
    "value-score": ("value_score", "write-time value score of each candidate witness (matched-budget control)"),
    "gate": ("evaluate_gate", "retrieval of all retention policies and controls from the certificate rows"),
    "budget-controls": ("budget_controls", "matched-budget controls, future-needed deletion, selected witness sets"),
    "probe-budget": ("probe_budget", "replay with the first K probes per witness"),
    "metamorphic": ("metamorphic_checks", "metamorphic checks on the verifier"),
    "answer-accuracy": ("answer_accuracy", "end-to-end answer accuracy of the retrieved memories"),
    "seed-replays": ("seed_replays", "single-seed replays of the certificate"),
    "second-verifier": ("second_verifier", "rejudge the executed probes with an independent verifier"),
    "raw-image": ("raw_image_certificate", "execute the probes against the original witness images"),
    "raw-image-replay": ("raw_image_replay", "retrieval replay with the image-branch statuses"),
    "uncertified-audit": ("uncertified_audit", "model audit of sampled UNCERTIFIED rows under three rubrics"),
    "audit-committee": ("uncertified_audit_committee", "combine the UNCERTIFIED audits of several models"),
    "audit-calibration": ("uncertified_audit_calibration", "known-label calibration cases for the GPT audit rubric"),
    "audit-gpt": ("uncertified_audit_gpt", "GPT-4o / GPT-5.4-mini audit summary and replay"),
    "route-leak": ("route_leak_attack", "route-leak attack: recover the hidden answer from a route"),
    "reason-ablation": ("uncertified_reason_ablation", "retain only one UNCERTIFIED reason at a time"),
    "memeye-clue-recall": ("memeye_clue_recall", "MemEye clue retrieval of the five retrieval policies (no model call)"),
    "memeye": ("memeye_answers", "MemEye answer accuracy of the retrieval policies"),
    "summarize": ("summarize", "collect all metrics into summary.json and paper_numbers.tex"),
    "compare": ("compare", "numbers of a run next to the numbers of the paper"),
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        width = max(map(len, COMMANDS))
        print("usage: python -m safeforget <command> [options]   (<command> --help lists the options)\n")
        for name, (_module, text) in COMMANDS.items():
            print(f"  {name:<{width}}  {text}")
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    module = importlib.import_module(f"safeforget.experiments.{COMMANDS[argv[0]][0]}")
    sys.argv = [f"safeforget {argv[0]}", *argv[1:]]
    return int(module.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
