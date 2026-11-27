"""Numbers of a run next to the numbers of the paper:  metric | paper | run | diff

usage: python -m safeforget compare RUN_DIR [--all] [--paper FILE]
  paper   results/paper_numbers.tex, the LaTeX macros behind every number of the paper
  run     RUN_DIR/summary/paper_numbers.tex, written by `python -m safeforget summarize`;
          RUN_DIR is the output directory of scripts/run_all.sh or a stored copy such as results/reference_run
  diff    run - paper
Default: the headline metrics of the main text; --all: every macro of the paper file.
"""
import argparse
import re
from pathlib import Path

PAPER_NUMBERS = Path(__file__).resolve().parents[2] / "results" / "paper_numbers.tex"
MAIN = [  # (label, macro)
    ("samples", "WMCoverageCertifiedSamples"),
    ("clusters", "WMBudgetSafeForgetVsFailOnlyClusterN"),
    ("candidate witnesses", "WMCoverageCandidateWitnesses"),
    ("hard-update questions", "WMCoverageHardUpdateQuestions"),
    ("impacted hard-update questions", "WMCoverageImpactedHardUpdateQuestions"),
    ("probe rows", "WMCertificateProbeRows"),
    ("PASS / FAIL / UNCERTIFIED rows", "WMCertificatePassProbeRows"),
    ("", "WMCertificateFailProbeRows"),
    ("", "WMCertificateUncertifiedProbeRows"),
    ("Recall@5 SafeForget (impacted)", "WMPolicyExecutableSafeForgetImpactedRecall"),
    ("Recall@5 FAIL-retain", "WMPolicyExecutableFailOnlyImpactedRecall"),
    ("Recall@5 compressed state", "WMPolicyStateTableNoTestImpactedRecall"),
    ("Recall@5 typed route", "WMPolicyTypedRouteImpactedRecall"),
    ("Recall@5 keep-all", "WMPolicyAllCertifiedWitnessesImpactedRecall"),
    ("SafeForget - FAIL-retain", "WMSafeForgetVsFailOnlyDelta"),
    ("  95% CI (question)", "WMSafeForgetVsFailOnlyCI"),
    ("  95% CI (cluster)", "WMBudgetSafeForgetVsFailOnlyClusterCI"),
    ("SafeForget - compressed", "WMSafeForgetVsStateDelta"),
    ("  95% CI", "WMSafeForgetVsStateCI"),
    ("full hard-update: SafeForget - FAIL-retain", "WMSafeForgetFullHardVsFailOnlyDelta"),
    ("future-needed deletion, FAIL-retain", "WMBudgetFuturePolicyExecutableFailOnlyUnsafeDeletionRate"),
    ("future-needed deletion, SafeForget", "WMBudgetFuturePolicyExecutableSafeForgetUnsafeDeletionRate"),
    ("witnesses kept, FAIL-retain", "WMCertificateFailPreservedWitnesses"),
    ("witnesses kept, SafeForget", "WMCertificatePreservedWitnesses"),
    ("witnesses retired (PASS-only)", "WMCertificatePassOnlyWitnesses"),
    ("UNCERTIFIED-only witnesses", "WMCertificateUncertifiedOnlyWitnesses"),
    ("  unanswerable-witness", "WMUncertifiedReasonUnanswerableWitnessWitnesses"),
    ("budget: random top-up recall", "WMBudgetPolicyFailOnlyTopupRandomMeanRecall"),
    ("budget: value score recall", "WMBudgetPolicySameCountValueScoreRecall"),
    ("budget: value score 0.8x", "WMBudgetPolicyValueScoreBudgetLowRecall"),
    ("budget: value score 1.2x", "WMBudgetPolicyValueScoreBudgetHighRecall"),
    ("typed route: gain kept", "WMMechanismTypedRouteGainRecoveryPercent"),
    ("typed route: witness reduction", "WMMechanismTypedRouteWitnessReductionPercent"),
    ("2 probes: recall fraction of full", "ProbeBudgetKTwoRecallFractionOfFull"),
    ("2 probes: probe-row fraction", "ProbeBudgetKTwoUsedProbeFraction"),
    ("seed robustness: gain mean", "SeedRobustnessSafeForgetVsFailOnlyDeltaMean"),
    ("second verifier: gain", "SecondVerifierSafeForgetVsFailOnlyDelta"),
    ("  95% CI", "SecondVerifierSafeForgetVsFailOnlyCI"),
    ("answer acc. keep-all", "WMAnswerPolicyAllCertifiedWitnessesAccuracy"),
    ("answer acc. SafeForget", "WMAnswerPolicyExecutableSafeForgetAccuracy"),
    ("answer acc. typed route", "WMAnswerPolicyTypedRouteAccuracy"),
    ("answer acc. FAIL-retain", "WMAnswerPolicyExecutableFailOnlyAccuracy"),
    ("answer acc. compressed", "WMAnswerPolicyStateTableNoTestAccuracy"),
    ("raw image: probe rows", "RawImageValidationN"),
    ("raw image: row agreement", "RawImagePreservationAgreement"),
    ("raw image: decision agreement", "RawImageCertificatePreservationAgreement"),
    ("raw image: recall, text status", "RawImageDownstreamTextSafeForgetRecall"),
    ("raw image: recall, image status", "RawImageDownstreamImageSafeForgetRecall"),
    ("raw image: gain over FAIL-retain", "RawImageDownstreamImageSafeForgetVsFailOnlyDelta"),
    ("dual-execution tokens", "WMCostTotalExecutionTokens"),
    ("tokens / probe row", "WMCostAvgExecutionTokensPerProbe"),
    ("semantic audit (Qwen): risk rate", "SemanticAuditSemanticRiskRate"),
    ("route leak (all attacks): success rate", "RouteLeakAttackRouteSuccessRate"),
    ("route leak positive control: success", "RouteLeakPositiveControlLeakyRouteSuccessRate"),
    ("route leak: attack configurations", "RouteLeakAttackNumModels"),
    ("semantic committee: models", "SemanticCommitteeNumModels"),
    ("semantic committee: risk rate", "SemanticCommitteeSemanticRiskRate"),
    ("GPT-family audit: high-conf. semantic rate", "GPTFamilyAuditHighConfidenceSemanticRate"),
    ("GPT calibration accuracy", "GPTFamilyAuditCalibrationAccuracy"),
    ("metamorphic pass rate", "MetamorphicOverallPassRatePercent"),
    ("MemEye questions", "MemEyeRrfVsTextN"),
    ("MemEye acc. text-only", "MemEyePolicyTextOnlyAccuracy"),
    ("MemEye acc. caption-only", "MemEyePolicyCaptionOnlyAccuracy"),
    ("MemEye acc. caption-augmented", "MemEyePolicyCaptionAugmentedAccuracy"),
    ("MemEye acc. channel RRF", "MemEyePolicyChannelRrfAccuracy"),
    ("MemEye clue recall text-only", "MemEyePolicyTextOnlyClueRecall"),
    ("MemEye clue recall channel RRF", "MemEyePolicyChannelRrfClueRecall"),
    ("MemEye caption-only - text", "MemEyeCaptionOnlyVsTextDelta"),
    ("MemEye RRF - text", "MemEyeRrfVsTextDelta"),
]
# Pooled over the Qwen and GPT attack runs.
GPT_DEPENDENT = ("RouteLeakAttack",)


def macros(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", path.read_text(encoding="utf-8"), flags=re.M))


def num(value: str) -> float | None:
    try:
        return float(value.replace("\\%", "").replace(",", "").strip())
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--paper", type=Path, default=PAPER_NUMBERS, help="macro file with the paper numbers")
    ap.add_argument("--all", action="store_true", help="every macro of the paper file instead of the headline list")
    args = ap.parse_args()
    paper = macros(args.paper)
    run_file = args.run_dir / "summary" / "paper_numbers.tex"
    run = macros(run_file)
    rows = [(name, name) for name in paper if not name.startswith("SafeForgetCodeCommit")] if args.all else MAIN
    width = max(len(label or macro) for label, macro in rows)
    print(f"{'metric':<{width}} | {'paper':>18} | {'run':>18} | diff")
    missing = 0
    for label, macro in rows:
        p, r = paper.get(macro, "MISSING"), run.get(macro)
        note = " (pooled over Qwen + GPT attacks)" if macro.startswith(GPT_DEPENDENT) else ""
        if r is None:
            missing += 1
            diff = "n/a"
        else:
            pn, rn = num(p), num(r)
            diff = f"{rn - pn:+.4g}" if pn is not None and rn is not None else ("same" if p == r else "differs")
        print(f"{label or macro:<{width}} | {p.replace(chr(92), ''):>18} | {(r or '-').replace(chr(92), ''):>18} | {diff}{note}")
    print("n/a = macro absent from the run summary (its input step was skipped or failed, or the comparison was not emitted).")
    print(f"\n{len(rows) - missing}/{len(rows)} metrics present in the run ({len(run)} macros in {run_file}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
