from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path


def load_runner_module():
    return importlib.import_module("safeforget.experiments.summarize")


class SummarizeTest(unittest.TestCase):
    def test_extracts_positive_worldmem_and_memeye_numbers(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 10, "delta": 0.2, "ci_low": 0.1, "ci_high": 0.3},
                        "executable_safe_forget - executable_fail_only": {"n": 10, "delta": 0.07, "ci_low": 0.02, "ci_high": 0.12},
                        "exec_typed_route_trigger - same_count_transition_summary": {"n": 10, "delta": 0.04, "ci_low": 0.01, "ci_high": 0.08},
                    }
                },
                "split_metrics": {
                    "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.5, "avg_witnesses": 2.0}},
                    "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.3, "avg_witnesses": 0.0}},
                    "exec_typed_route_trigger": {"impacted_hard_update": {"recall_at_k": 0.45, "avg_witnesses": 1.0}},
                },
                "coverage": {"num_certified_samples": 4, "num_samples": 5}
            }), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({
                "paired_bootstrap": {
                    "channel_rrf - text_only accuracy": {"n": 10, "delta": 0.1, "ci_low": 0.01, "ci_high": 0.2},
                    "caption_only - text_only accuracy": {"n": 10, "delta": 0.08, "ci_low": 0.02, "ci_high": 0.14},
                    "caption_augmented - caption_only accuracy": {"n": 10, "delta": 0.05, "ci_low": 0.02, "ci_high": 0.09},
                },
                "policy_metrics": {
                    "channel_rrf": {"accuracy": 0.7, "clue_recall_at_k": 0.8, "parse_rate": 1.0},
                    "caption_only": {"accuracy": 0.6, "clue_recall_at_k": 0.65, "parse_rate": 1.0},
                }
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye)

        self.assertEqual(summary["worldmem"]["safe_forget_vs_state"]["delta"], 0.2)
        self.assertTrue(summary["worldmem"]["safe_forget_vs_state"]["ci_above_zero"])
        self.assertEqual(summary["memeye"]["rrf_vs_text"]["delta"], 0.1)
        self.assertTrue(summary["memeye"]["caption_only_vs_text"]["ci_above_zero"])
        claim_keys = [row["key"] for row in summary["evidence"]["main_comparisons"]]
        self.assertIn("caption_only_vs_text", claim_keys)

    def test_evidence_keeps_only_positive_faithful_slices(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 80, "delta": 0.12, "ci_low": 0.04, "ci_high": 0.20},
                        "exec_typed_route_trigger - same_count_transition_summary": {"n": 80, "delta": 0.03, "ci_low": 0.01, "ci_high": 0.07},
                    }
                },
                "paired_bootstrap_by_slice": {
                    "impacted_hard_update": {
                        "dataset": {
                            "interactive": {
                                "executable_safe_forget - state_table_no_test": {"n": 40, "delta": 0.11, "ci_low": 0.03, "ci_high": 0.18},
                                "exec_typed_route_trigger - same_count_transition_summary": {"n": 40, "delta": 0.04, "ci_low": 0.01, "ci_high": 0.08},
                                "exec_typed_route_trigger - same_count_static_loss": {"n": 40, "delta": 0.01, "ci_low": -0.02, "ci_high": 0.05},
                                "probe_key_trigger - state_table_no_test": {"n": 40, "delta": 0.25, "ci_low": 0.16, "ci_high": 0.34},
                            }
                        }
                    }
                },
                "coverage": {"num_certified_samples": 8, "num_samples": 10},
            }), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({
                "paired_bootstrap": {
                    "channel_rrf - caption_only accuracy": {"n": 40, "delta": 0.08, "ci_low": 0.02, "ci_high": 0.13},
                    "channel_rrf - text_only accuracy": {"n": 40, "delta": 0.03, "ci_low": -0.01, "ci_high": 0.08},
                    "caption_only - text_only accuracy": {"n": 40, "delta": 0.04, "ci_low": 0.01, "ci_high": 0.08},
                },
                "policy_metrics": {},
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye)

        evidence = summary["evidence"]
        claim_keys = [row["key"] for row in evidence["main_comparisons"]]
        self.assertIn("safe_forget_vs_state", claim_keys)
        self.assertNotIn("typed_route_vs_transition_summary", claim_keys)
        self.assertIn("caption_only_vs_text", claim_keys)
        self.assertNotIn("rrf_vs_text", claim_keys)

        slice_comparisons = [row["comparison"] for row in evidence["worldmem_positive_slices"]]
        self.assertEqual(slice_comparisons, [
            "executable_safe_forget - state_table_no_test",
        ])
        self.assertTrue(all(row["role"] == "faithful_comparison" for row in evidence["worldmem_positive_slices"]))

    def test_summarize_exports_worldmem_answer_metrics(self) -> None:
        # Catches regression: answer-level claims must come from cached E2E metrics, not hand-entered LaTeX.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({
                "paired_bootstrap": {"impacted_hard_update": {}},
                "coverage": {},
                "split_metrics": {},
            }), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            answer = root / "answer" / "metrics.json"
            answer.parent.mkdir()
            answer.write_text(json.dumps({
                "policy_metrics": {
                    "state_table_no_test": {"n": 50, "accuracy": 0.42, "judge_parse_rate": 1.0, "avg_retrieval_recall_at_k": 0.20},
                    "executable_fail_only": {"n": 50, "accuracy": 0.47, "judge_parse_rate": 1.0, "avg_retrieval_recall_at_k": 0.28},
                    "executable_safe_forget": {"n": 50, "accuracy": 0.56, "judge_parse_rate": 1.0, "avg_retrieval_recall_at_k": 0.36},
                    "exec_typed_route_trigger": {"n": 50, "accuracy": 0.54, "judge_parse_rate": 1.0, "avg_retrieval_recall_at_k": 0.34},
                },
                "paired_bootstrap": {
                    "executable_safe_forget - state_table_no_test": {"n": 50, "delta": 0.14, "ci_low": 0.04, "ci_high": 0.24},
                    "executable_safe_forget - executable_fail_only": {"n": 50, "delta": 0.09, "ci_low": 0.02, "ci_high": 0.16},
                    "exec_typed_route_trigger - state_table_no_test": {"n": 50, "delta": 0.12, "ci_low": 0.03, "ci_high": 0.21},
                },
                "retrieval_answer_slices": {
                    "executable_safe_forget": {
                        "evidence_hit": {"n": 30, "accuracy": 0.70, "judge_parse_rate": 1.0},
                        "evidence_miss": {"n": 20, "accuracy": 0.35, "judge_parse_rate": 1.0}
                    }
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, worldmem_answer_metrics_path=answer)

        self.assertEqual(summary["sources"]["worldmem_answer_metrics"], str(answer))
        self.assertEqual(summary["worldmem_answer"]["safe_forget_vs_state"]["delta"], 0.14)
        self.assertTrue(summary["worldmem_answer"]["safe_forget_vs_fail_only"]["ci_above_zero"])
        claim_pairs = [(row["section"], row["key"], row["role"]) for row in summary["evidence"]["main_comparisons"]]
        self.assertIn(("worldmem_answer", "safe_forget_vs_state", "behavioral_closure"), claim_pairs)

        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\WMAnswerPolicyStateTableNoTestAccuracy}{0.4200}", tex)
        self.assertIn("\\newcommand{\\WMAnswerPolicyExecutableSafeForgetParseRate}{1.0000}", tex)
        self.assertIn("\\newcommand{\\WMAnswerSafeForgetVsStateDelta}{+0.1400}", tex)
        self.assertIn("\\newcommand{\\WMAnswerSafeForgetVsFailOnlyCI}{[+0.0200, +0.1600]}", tex)
        self.assertIn("\\newcommand{\\WMAnswerPolicyExecutableSafeForgetEvidenceHitAccuracy}{0.7000}", tex)
        self.assertIn("\\newcommand{\\WMAnswerPolicyExecutableSafeForgetEvidenceMissN}{20}", tex)


    def test_summarize_exports_probe_budget_curve_macros(self) -> None:
        # Catches regression: probe-count cost claims must be generated from the
        # cached probe-budget replay metrics, not hand-entered.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({
                "paired_bootstrap": {"impacted_hard_update": {}},
                "coverage": {},
                "split_metrics": {},
            }), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            probe_budget = root / "probe_budget" / "metrics.json"
            probe_budget.parent.mkdir()
            probe_budget.write_text(json.dumps({
                "split": "impacted_hard_update",
                "curve": [
                    {
                        "probe_limit": 1,
                        "label": "1",
                        "used_probe_rows": 10,
                        "used_probe_fraction": 0.25,
                        "preserved_witnesses": 6,
                        "safe_forget_recall": 0.30,
                        "safe_forget_avg_witnesses": 2.0,
                        "safe_forget_vs_fail_only_delta": 0.05,
                        "safe_forget_vs_fail_only_ci_low": 0.01,
                        "safe_forget_vs_fail_only_ci_high": 0.09,
                        "safe_forget_unsafe_deletion_rate": 0.25,
                        "safe_forget_future_needed_retention_rate": 0.75,
                        "fail_only_unsafe_deletion_rate": 0.50,
                        "recall_fraction_of_full": 0.75,
                    },
                    {
                        "probe_limit": 0,
                        "label": "all",
                        "used_probe_rows": 40,
                        "used_probe_fraction": 1.0,
                        "preserved_witnesses": 8,
                        "safe_forget_recall": 0.40,
                        "safe_forget_avg_witnesses": 3.0,
                        "safe_forget_vs_fail_only_delta": 0.10,
                        "safe_forget_vs_fail_only_ci_low": 0.04,
                        "safe_forget_vs_fail_only_ci_high": 0.16,
                        "safe_forget_unsafe_deletion_rate": 0.10,
                        "safe_forget_future_needed_retention_rate": 0.90,
                        "fail_only_unsafe_deletion_rate": 0.45,
                        "recall_fraction_of_full": 1.0,
                    },
                ],
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, probe_budget_metrics_path=probe_budget)

        self.assertEqual(str(probe_budget), summary["sources"]["probe_budget_metrics"])
        self.assertEqual(2, len(summary["probe_budget"]["curve"]))
        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\ProbeBudgetKOneUsedProbeRows}{10}", tex)
        self.assertIn("\\newcommand{\\ProbeBudgetKOneUsedProbeFractionPercent}{25.0\\%}", tex)
        self.assertIn("\\newcommand{\\ProbeBudgetKOneRecallFractionOfFullPercent}{75.0\\%}", tex)
        self.assertIn("\\newcommand{\\ProbeBudgetKOneSafeForgetUnsafeDeletionRatePercent}{25.0\\%}", tex)
        self.assertIn("\\newcommand{\\ProbeBudgetKOneFailOnlyUnsafeDeletionRatePercent}{50.0\\%}", tex)
        self.assertIn("\\newcommand{\\ProbeBudgetFullSafeForgetRecall}{0.4000}", tex)


    def test_render_tex_exports_worldmem_policy_and_coverage_macros(self) -> None:
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({
                "paired_bootstrap": {"impacted_hard_update": {}},
                "coverage": {
                    "num_certified_samples": 4,
                    "num_certified_witnesses": 11,
                    "num_preserved_witnesses": 6,
                    "num_hard_update_questions": 19,
                    "num_impacted_hard_update_questions": 7,
                    "impacted_hard_update_question_rate": 0.3684,
                    "preserved_witness_rate": 0.625,
                },
                "split_metrics": {
                    "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.11, "avg_witnesses": 0.0}},
                    "executable_fail_only": {"impacted_hard_update": {"recall_at_k": 0.24, "avg_witnesses": 1.5}},
                    "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.42, "avg_witnesses": 2.5}},
                },
            }), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")

            summary = module.summarize(worldmem, memeye)

        tex = module.render_tex(summary)

        self.assertIn("\\newcommand{\\WMCoverageCertifiedSamples}{4}", tex)
        self.assertIn("\\newcommand{\\WMCoverageCandidateWitnesses}{11}", tex)
        self.assertIn("\\newcommand{\\WMCoveragePreservedWitnesses}{6}", tex)
        self.assertIn("\\newcommand{\\WMCoverageHardUpdateQuestions}{19}", tex)
        self.assertIn("\\newcommand{\\WMCoverageImpactedHardUpdateQuestions}{7}", tex)
        self.assertIn("\\newcommand{\\WMCoverageImpactedHardUpdateQuestionRate}{0.3684}", tex)
        self.assertIn("\\newcommand{\\WMCoveragePreservedWitnessRate}{0.6250}", tex)
        self.assertIn("\\newcommand{\\WMPolicyExecutableSafeForgetImpactedRecall}{0.4200}", tex)
        self.assertIn("\\newcommand{\\WMPolicyExecutableSafeForgetImpactedWitnesses}{2.5000}", tex)

    def test_render_tex_exports_memeye_policy_metric_macros(self) -> None:
        module = load_runner_module()
        summary = {
            "code_commit": "abc123",
            "worldmem": {"coverage": {}, "split_metrics": {}},
            "memeye": {
                "policy_metrics": {
                    "text_only": {"accuracy": 0.35, "clue_recall_at_k": 0.31, "parse_rate": 1.0},
                    "channel_rrf": {"accuracy": 0.40, "clue_recall_at_k": 0.52, "parse_rate": 1.0},
                }
            },
        }

        tex = module.render_tex(summary)

        self.assertIn("\\newcommand{\\SafeForgetCodeCommitShort}{abc123}", tex)
        self.assertIn("\\newcommand{\\MemEyePolicyTextOnlyAccuracy}{0.3500}", tex)
        self.assertIn("\\newcommand{\\MemEyePolicyTextOnlyClueRecall}{0.3100}", tex)
        self.assertIn("\\newcommand{\\MemEyePolicyTextOnlyParseRate}{1.0000}", tex)
        self.assertIn("\\newcommand{\\MemEyePolicyChannelRrfAccuracy}{0.4000}", tex)
        self.assertIn("\\newcommand{\\MemEyePolicyChannelRrfClueRecall}{0.5200}", tex)

    def test_summarize_exports_mechanism_numbers_from_metrics_and_certificate_traces(self) -> None:
        # Catches regression: mechanism numbers must be computed from artifacts, not hand-entered in TeX.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cert_traces = root / "certificate_traces.jsonl"
            cert_traces.write_text(
                "\n".join([
                    json.dumps({"sample_id": "s1", "witness_memory_id": "w_fail", "status": "FAIL"}),
                    json.dumps({"sample_id": "s1", "witness_memory_id": "w_unc", "status": "UNCERTIFIED"}),
                    json.dumps({"sample_id": "s1", "witness_memory_id": "w_both", "status": "FAIL"}),
                    json.dumps({"sample_id": "s1", "witness_memory_id": "w_both", "status": "UNCERTIFIED"}),
                    json.dumps({"sample_id": "s1", "witness_memory_id": "w_pass", "status": "PASS"}),
                ])
                + "\n",
                encoding="utf-8",
            )
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({
                "config": {"certificate_traces": str(cert_traces)},
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 20, "delta": 0.20, "ci_low": 0.10, "ci_high": 0.30},
                        "exec_typed_route_trigger - state_table_no_test": {"n": 20, "delta": 0.18, "ci_low": 0.08, "ci_high": 0.27},
                    }
                },
                "coverage": {},
                "split_metrics": {
                    "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.50, "avg_witnesses": 4.0}},
                    "exec_typed_route_trigger": {"impacted_hard_update": {"recall_at_k": 0.48, "avg_witnesses": 3.0}},
                },
            }), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({
                "paired_bootstrap": {},
                "policy_metrics": {
                    "text_only": {"clue_recall_at_k": 0.30},
                    "caption_only": {"clue_recall_at_k": 0.45},
                    "channel_rrf": {"clue_recall_at_k": 0.55},
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye)

        mechanism = summary["worldmem"]["mechanism"]
        inventory = summary["worldmem"]["certificate_inventory"]
        self.assertEqual(inventory["probe_rows"], 5)
        self.assertEqual(inventory["uncertified_only_witnesses"], 1)
        self.assertEqual(inventory["preserved_witnesses"], 3)
        self.assertAlmostEqual(inventory["uncertified_only_share_of_preserved"], 1 / 3)
        self.assertAlmostEqual(mechanism["typed_route_gain_recovery_rate"], 0.90)
        self.assertAlmostEqual(mechanism["typed_route_witness_fraction"], 0.75)
        self.assertAlmostEqual(summary["memeye"]["mechanism"]["rrf_clue_vs_text_delta"], 0.25)
        self.assertAlmostEqual(summary["memeye"]["mechanism"]["caption_only_clue_vs_text_delta"], 0.15)

        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\WMCertificateUncertifiedOnlyWitnesses}{1}", tex)
        self.assertIn("\\newcommand{\\WMCertificateUncertifiedOnlyShareOfPreservedPercent}{33.3\\%}", tex)
        self.assertIn("\\newcommand{\\WMMechanismTypedRouteGainRecoveryPercent}{90.0\\%}", tex)
        self.assertIn("\\newcommand{\\WMMechanismTypedRouteWitnessFractionPercent}{75.0\\%}", tex)
        self.assertIn("\\newcommand{\\MemEyeMechanismRrfClueVsTextDelta}{+0.2500}", tex)

    def test_summarize_exports_certificate_statistics(self) -> None:
        # Catches regression: certificate statistics must be derived from the metrics files rather than hand-entered.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cert_dir = root / "cert"
            cert_dir.mkdir()
            cert_traces = cert_dir / "traces.jsonl"
            cert_traces.write_text(
                "\n".join([
                    json.dumps({
                        "sample_id": "s1", "witness_memory_id": "w1", "status": "UNCERTIFIED",
                        "failure_stage": "probe_validation",
                        "probe_quality": {"invalid_reasons": ["query_time_key_leak"]},
                        "compressed_usage": {"prompt_tokens": 10, "completion_tokens": 1},
                        "witness_usage": {"prompt_tokens": 20, "completion_tokens": 2},
                    }),
                    json.dumps({
                        "sample_id": "s1", "witness_memory_id": "w2", "status": "UNCERTIFIED",
                        "failure_stage": "zero_valid_probes",
                        "compressed_usage": {}, "witness_usage": {},
                    }),
                    json.dumps({
                        "sample_id": "s1", "witness_memory_id": "w3", "status": "UNCERTIFIED",
                        "compressed_answer": "UNKNOWN", "witness_answer": "UNKNOWN",
                        "probe_quality": {"invalid_reasons": []},
                        "compressed_usage": {"prompt_tokens": 5, "completion_tokens": 1},
                        "witness_usage": {"prompt_tokens": 7, "completion_tokens": 1},
                    }),
                    json.dumps({
                        "sample_id": "s1", "witness_memory_id": "w4", "status": "FAIL",
                        "compressed_usage": {"prompt_tokens": 3, "completion_tokens": 1},
                        "witness_usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    }),
                ])
                + "\n",
                encoding="utf-8",
            )
            (cert_dir / "metrics.json").write_text(json.dumps({
                "num_executed_probes": 4,
                "num_update_witness_pairs": 4,
                "avg_generator_latency_ms": 1000.0,
                "avg_executor_latency_ms": 250.0,
            }), encoding="utf-8")
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir()
            impacted = {
                "state_table_no_test": {"recall_at_k": 0.10, "avg_witnesses": 0.0},
                "executable_fail_only": {"recall_at_k": 0.20, "avg_witnesses": 1.0},
                "executable_safe_forget": {"recall_at_k": 0.40, "avg_witnesses": 2.0},
                "exec_typed_route_trigger": {"recall_at_k": 0.35, "avg_witnesses": 1.5},
                "all_certified_witnesses": {"recall_at_k": 0.50, "avg_witnesses": 3.0},
            }
            full = {
                policy: {"recall_at_k": row["recall_at_k"] - 0.02, "avg_witnesses": row["avg_witnesses"]}
                for policy, row in impacted.items()
            }
            worldmem.write_text(json.dumps({
                "config": {"certificate_traces": str(cert_traces)},
                "coverage": {"num_hard_update_questions": 1282},
                "paired_bootstrap": {
                    "impacted_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 30, "delta": 0.30, "ci_low": 0.20, "ci_high": 0.40},
                        "exec_typed_route_trigger - state_table_no_test": {"n": 30, "delta": 0.25, "ci_low": 0.15, "ci_high": 0.35},
                    },
                    "certified_sample_hard_update": {
                        "executable_safe_forget - state_table_no_test": {"n": 1282, "delta": 0.28, "ci_low": 0.18, "ci_high": 0.38},
                        "executable_safe_forget - executable_fail_only": {"n": 1282, "delta": 0.18, "ci_low": 0.08, "ci_high": 0.28},
                    },
                },
                "split_metrics": {
                    policy: {"impacted_hard_update": impacted[policy], "certified_sample_hard_update": full[policy]}
                    for policy in impacted
                },
            }), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            metamorphic = root / "metamorphic.json"
            metamorphic.write_text(json.dumps({
                "num_cases": 2,
                "no_leak_gate_passed": True,
                "family_metrics": {
                    "answer_swap": {"n": 1, "pass_count": 1, "pass_rate": 1.0},
                    "leakage_injection": {"n": 1, "pass_count": 1, "pass_rate": 1.0},
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, metamorphic_metrics_path=metamorphic)

        self.assertEqual(summary["worldmem"]["uncertified_reason_rows"]["unsafe_key"], 1)
        self.assertEqual(summary["worldmem"]["uncertified_reason_rows"]["malformed_or_no_valid_probe"], 1)
        self.assertEqual(summary["worldmem"]["uncertified_reason_rows"]["unanswerable_witness"], 1)
        self.assertEqual(summary["worldmem"]["uncertified_only_witness_reasons"]["unanswerable_witness"], 1)
        self.assertAlmostEqual(summary["worldmem"]["keep_all_upper_bound"]["captured_gain_rate"], 0.75)
        self.assertEqual(summary["worldmem"]["safe_forget_full_hard_vs_state"]["n"], 1282.0)
        self.assertEqual(summary["worldmem"]["certificate_cost"]["total_execution_tokens"], 56)
        self.assertEqual(summary["metamorphic"]["num_cases"], 2)

        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\WMPolicyAllCertifiedWitnessesImpactedRecall}{0.5000}", tex)
        self.assertIn("\\newcommand{\\WMKeepAllCapturedGainPercent}{75.0\\%}", tex)
        self.assertIn("\\newcommand{\\WMFullHardSafeForgetVsStateDelta}{+0.2800}", tex)
        self.assertIn("\\newcommand{\\WMCostTotalExecutionTokens}{56}", tex)
        self.assertIn("\\newcommand{\\WMUncertifiedReasonUnanswerableWitnessRows}{1}", tex)
        self.assertIn("\\newcommand{\\MetamorphicOverallPassRatePercent}{100.0\\%}", tex)

    def test_render_positive_slices_tex_exports_summary_rows(self) -> None:
        module = load_runner_module()
        summary = {
            "evidence": {
                "worldmem_positive_slices": [{
                    "slice": "webarena_lite",
                    "comparison": "executable_safe_forget - state_table_no_test",
                    "n": 12.0,
                    "delta": 0.125,
                    "ci_low": 0.01,
                    "ci_high": 0.2,
                }]
            }
        }

        tex = module.render_positive_slices_tex(summary)

        self.assertIn("WebArena Lite", tex)
        self.assertIn("+0.1250", tex)
        self.assertIn(r"\safe{} $-$ compressed state", tex)
        self.assertIn("Predefined WorldMem slice evidence", tex)
        self.assertIn("predefined source-family and question-type slices", tex)
        self.assertNotIn("Positive WorldMem slices", tex)

    def test_render_main_slices_tex_pairs_state_and_fail_only_rows(self) -> None:
        module = load_runner_module()
        summary = {
            "evidence": {
                "worldmem_positive_slices": [
                    {"dimension": "dataset", "slice": "webarena_lite", "comparison": "executable_safe_forget - state_table_no_test", "n": 12.0, "delta": 0.125, "ci_low": 0.01, "ci_high": 0.2},
                    {"dimension": "dataset", "slice": "webarena_lite", "comparison": "executable_safe_forget - executable_fail_only", "n": 12.0, "delta": 0.050, "ci_low": 0.01, "ci_high": 0.09},
                    {"dimension": "dataset", "slice": "single_row", "comparison": "executable_safe_forget - state_table_no_test", "n": 12.0, "delta": 0.125, "ci_low": 0.01, "ci_high": 0.2},
                ]
            }
        }

        tex = module.render_main_slices_tex(summary)

        self.assertIn("WebArena Lite & 12 & +0.1250 & +0.0500", tex)
        self.assertNotIn("single\\_row", tex)


    def test_summarize_exports_second_verifier_metrics(self) -> None:
        # Catches regression: independent-verifier robustness claims must be artifact-derived.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            second = root / "second" / "metrics.json"
            second.parent.mkdir()
            second.write_text(json.dumps({
                "metrics": {
                    "model": "qwen36-27b",
                    "num_source_rows": 12,
                    "num_rejudgeable_rows": 10,
                    "num_second_verifier_rejudged_rows": 10,
                    "num_recovered_malformed_json_rows": 1,
                    "source_status_counts": {"PASS": 6, "FAIL": 3, "UNCERTIFIED": 3},
                    "second_verifier_status_counts": {"PASS": 7, "FAIL": 2, "UNCERTIFIED": 3},
                    "row_agreement": {
                        "accuracy": 0.9,
                        "cohen_kappa": 0.8,
                        "confusion_matrix": {
                            "PASS": {"PASS": 6, "FAIL": 0, "UNCERTIFIED": 0},
                            "FAIL": {"PASS": 1, "FAIL": 2, "UNCERTIFIED": 0},
                            "UNCERTIFIED": {"PASS": 0, "FAIL": 0, "UNCERTIFIED": 3},
                        },
                    },
                    "witness_preservation": {
                        "original_preserved": 5,
                        "second_verifier_preserved": 4,
                        "removed_by_second_verifier": 1,
                        "added_by_second_verifier": 0,
                        "jaccard": 0.8,
                    },
                },
                "gate_metrics": {
                    "split_metrics": {
                        "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.12, "avg_witnesses": 0.0}},
                        "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.31, "avg_witnesses": 2.9}},
                    },
                    "paired_bootstrap": {
                        "impacted_hard_update": {
                            "executable_safe_forget - state_table_no_test": {"n": 50, "delta": 0.19, "ci_low": 0.10, "ci_high": 0.25},
                            "executable_safe_forget - executable_fail_only": {"n": 50, "delta": 0.08, "ci_low": 0.02, "ci_high": 0.12},
                        }
                    },
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, second_verifier_metrics_path=second)

        self.assertEqual(summary["sources"]["second_verifier_metrics"], str(second))
        self.assertEqual(summary["second_verifier"]["safe_forget_vs_state"]["delta"], 0.19)
        claim_pairs = [(row["section"], row["key"], row["role"]) for row in summary["evidence"]["main_comparisons"]]
        self.assertIn(("second_verifier", "safe_forget_vs_state", "independent_verifier_robustness"), claim_pairs)

        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\SecondVerifierModel}{qwen36-27b}", tex)
        self.assertIn("\\newcommand{\\SecondVerifierRejudgedRows}{10}", tex)
        self.assertIn("\\newcommand{\\SecondVerifierRecoveredMalformedJsonRows}{1}", tex)
        self.assertIn("\\newcommand{\\SecondVerifierRowAgreement}{0.9000}", tex)
        self.assertIn("\\newcommand{\\SecondVerifierKappa}{0.8000}", tex)
        self.assertIn("\\newcommand{\\SecondVerifierPreservationJaccard}{0.8000}", tex)
        self.assertIn("\\newcommand{\\SecondVerifierPolicyExecutableSafeForgetImpactedRecall}{0.3100}", tex)
        self.assertIn("\\newcommand{\\SecondVerifierSafeForgetVsStateDelta}{+0.1900}", tex)


    def test_summarize_exports_seed_robustness_metrics(self) -> None:
        # Catches regression: probe-seed robustness must be generated from cached per-seed metrics.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            seeds = root / "seeds" / "metrics.json"
            seeds.parent.mkdir()
            seeds.write_text(json.dumps({
                "summary": {
                    "num_seeds": 3,
                    "seeds": [11, 12, 13],
                    "coverage": {
                        "num_preserved_witnesses": {"mean": 5.0, "std": 1.0},
                        "preserved_witness_rate": {"mean": 0.5, "std": 0.1},
                    },
                    "policies": {
                        "executable_safe_forget": {
                            "recall_at_k": {"mean": 0.34, "std": 0.01},
                            "avg_witnesses": {"mean": 3.0, "std": 0.2},
                        }
                    },
                    "deltas": {
                        "executable_safe_forget - state_table_no_test": {
                            "delta": {"mean": 0.22, "std": 0.01, "min": 0.20, "max": 0.24},
                            "positive_ci_low_count": 3,
                        },
                        "executable_safe_forget - executable_fail_only": {
                            "delta": {"mean": 0.09, "std": 0.02, "min": 0.07, "max": 0.11},
                            "positive_ci_low_count": 3,
                        },
                    },
                }
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, seed_robustness_metrics_path=seeds)

        self.assertEqual(summary["sources"]["seed_robustness_metrics"], str(seeds))
        self.assertEqual(summary["seed_robustness"]["num_seeds"], 3)
        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\SeedRobustnessNumSeeds}{3}", tex)
        self.assertIn("\\newcommand{\\SeedRobustnessSeeds}{11, 12, 13}", tex)
        self.assertIn("\\newcommand{\\SeedRobustnessPolicyExecutableSafeForgetRecallMean}{0.3400}", tex)
        self.assertIn("\\newcommand{\\SeedRobustnessSafeForgetVsStateDeltaMean}{+0.2200}", tex)
        self.assertIn("\\newcommand{\\SeedRobustnessSafeForgetVsFailOnlyPositiveSeeds}{3}", tex)


    def test_summarize_exports_raw_image_validation_metrics(self) -> None:
        # Catches regression: raw-image claims must come from cached VLM replay metrics.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            raw_image = root / "raw_image" / "metrics.json"
            raw_image.parent.mkdir()
            raw_image.write_text(json.dumps({
                "summary": {
                    "n": 100,
                    "preservation_agreement": 0.86,
                    "preservation_agreement_wilson95": [0.7786, 0.9147],
                    "status_agreement": 0.68,
                    "status_agreement_wilson95": [0.5834, 0.7633],
                    "text_preserve_rate": 0.73,
                    "image_preserve_rate": 0.73,
                    "certificate_n": 20,
                    "certificate_preservation_agreement": 0.90,
                    "certificate_preservation_agreement_wilson95": [0.6989, 0.9721],
                    "certificate_status_agreement": 0.55,
                    "certificate_status_agreement_wilson95": [0.3421, 0.7418],
                    "by_family": {
                        "agent/gui/webarena_lite": {"n": 24, "preservation_agreement": 0.875, "certificate_n": 4, "certificate_preservation_agreement": 0.75},
                    },
                }
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, raw_image_metrics_path=raw_image)

        self.assertEqual(summary["sources"]["raw_image_metrics"], str(raw_image))
        self.assertEqual(summary["raw_image"]["n"], 100)
        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\RawImageValidationN}{100}", tex)
        self.assertIn("\\newcommand{\\RawImagePreservationAgreementPercent}{86.0\\%}", tex)
        self.assertIn("\\newcommand{\\RawImagePreservationAgreementCIPercent}{[77.9\\%, 91.5\\%]}", tex)
        self.assertIn("\\newcommand{\\RawImageStatusAgreementPercent}{68.0\\%}", tex)
        self.assertIn("\\newcommand{\\RawImageCertificateN}{20}", tex)
        self.assertIn("\\newcommand{\\RawImageCertificatePreservationAgreementPercent}{90.0\\%}", tex)
        self.assertIn("\\newcommand{\\RawImageCertificatePreservationAgreementCIPercent}{[69.9\\%, 97.2\\%]}", tex)
        self.assertIn("\\newcommand{\\RawImageCertificateStatusAgreementPercent}{55.0\\%}", tex)
        self.assertIn("\\newcommand{\\RawImageFamilyWebarenaLitePreservationAgreementPercent}{87.5\\%}", tex)
        self.assertIn("\\newcommand{\\RawImageFamilyWebarenaLiteCertificateN}{4}", tex)
        self.assertIn("\\newcommand{\\RawImageFamilyWebarenaLiteCertificatePreservationAgreementPercent}{75.0\\%}", tex)


    def test_summarize_exports_raw_image_downstream_replay_metrics(self) -> None:
        # Catches regression: image-native downstream closure must be generated from cached replay metrics.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            replay = root / "raw_image_downstream" / "metrics.json"
            replay.parent.mkdir()
            replay.write_text(json.dumps({
                "shared_split_counts": {"impacted_hard_update": 111},
                "image": {
                    "coverage": {"num_certified_witnesses": 100, "num_preserved_witnesses": 89},
                    "split_metrics": {
                        "state_table_no_test": {"impacted_hard_update": {"recall_at_k": 0.1024, "avg_witnesses": 0.0}},
                        "executable_fail_only": {"impacted_hard_update": {"recall_at_k": 0.2808, "avg_witnesses": 2.9189}},
                        "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.3653, "avg_witnesses": 4.1441}},
                        "all_certified_witnesses": {"impacted_hard_update": {"recall_at_k": 0.4051, "avg_witnesses": 4.5766}},
                    },
                    "paired_bootstrap": {
                        "impacted_hard_update": {
                            "executable_safe_forget - state_table_no_test": {"n": 111, "delta": 0.2629, "ci_low": 0.2023, "ci_high": 0.3219},
                            "executable_safe_forget - executable_fail_only": {"n": 111, "delta": 0.0845, "ci_low": 0.0420, "ci_high": 0.1276},
                        }
                    },
                },
                "text": {
                    "coverage": {"num_certified_witnesses": 100, "num_preserved_witnesses": 87},
                    "split_metrics": {
                        "executable_safe_forget": {"impacted_hard_update": {"recall_at_k": 0.3871, "avg_witnesses": 4.0090}},
                    },
                },
                "image_vs_text": {
                    "executable_safe_forget": {
                        "impacted_hard_update": {"n": 111, "delta": -0.0218, "ci_low": -0.0443, "ci_high": -0.0015}
                    }
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, raw_image_downstream_metrics_path=replay)

        self.assertEqual(summary["sources"]["raw_image_downstream_metrics"], str(replay))
        self.assertEqual(summary["raw_image_downstream"]["image"]["safe_forget_vs_state"]["delta"], 0.2629)
        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\RawImageDownstreamImpactedQuestions}{111}", tex)
        self.assertIn("\\newcommand{\\RawImageDownstreamImageSafeForgetRecall}{0.3653}", tex)
        self.assertIn("\\newcommand{\\RawImageDownstreamImageSafeForgetVsStateDelta}{+0.2629}", tex)
        self.assertIn("\\newcommand{\\RawImageDownstreamImageSafeForgetVsFailOnlyCI}{[+0.0420, +0.1276]}", tex)
        self.assertIn("\\newcommand{\\RawImageDownstreamImageVsTextSafeForgetDelta}{-0.0218}", tex)


    def test_summarize_exports_uncertified_semantic_audit_metrics(self) -> None:
        # Catches regression: UNCERTIFIED semantic-audit claims must be artifact-derived.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            semantic = root / "semantic_audit" / "metrics.json"
            semantic.parent.mkdir()
            semantic.write_text(json.dumps({
                "summary": {
                    "num_selected_rows": 12,
                    "model_judged_rows": 9,
                    "num_protocol_boundary_rows": 3,
                    "semantic_risk_rows": 7,
                    "semantic_risk_rate": 7 / 9,
                    "semantic_risk_rate_wilson_ci": [0.45, 0.94],
                    "fleiss_kappa": 0.42,
                    "majority_label_counts": {
                        "SEMANTIC_RISK": 7,
                        "PROBE_OR_CONTEXT_BAD": 2,
                        "PROTOCOL_BOUNDARY": 3,
                    },
                    "by_reason_majority_labels": {
                        "unanswerable_witness": {"SEMANTIC_RISK": 7, "PROBE_OR_CONTEXT_BAD": 2},
                        "unsafe_key": {"PROTOCOL_BOUNDARY": 3},
                    },
                }
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, semantic_audit_metrics_path=semantic)

        self.assertEqual(summary["sources"]["semantic_audit_metrics"], str(semantic))
        self.assertEqual(summary["semantic_audit"]["model_judged_rows"], 9)
        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\SemanticAuditSelectedRows}{12}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditModelJudgedRows}{9}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditProtocolBoundaryRows}{3}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditSemanticRiskRows}{7}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditProbeOrContextBadRows}{2}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditSemanticRiskRatePercent}{77.8\\%}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditSemanticRiskRateCIPercent}{[45.0\\%, 94.0\\%]}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditFleissKappa}{0.4200}", tex)
        self.assertIn("\\newcommand{\\SemanticAuditUnanswerableWitnessSemanticRiskRows}{7}", tex)


    def test_summarize_exports_uncertified_committee_metrics(self) -> None:
        # Catches regression: cross-model UNCERTIFIED committee claims must be artifact-derived, not hand-entered.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            committee = root / "committee" / "metrics.json"
            committee.parent.mkdir()
            committee.write_text(json.dumps({
                "summary": {
                    "models": ["deepseek", "gemma", "qwen"],
                    "num_rows": 12,
                    "num_model_judged_rows": 9,
                    "num_protocol_boundary_rows": 3,
                    "semantic_risk_rows": 6,
                    "probe_or_context_bad_rows": 3,
                    "semantic_risk_rate": 2 / 3,
                    "semantic_risk_rate_wilson_ci": [0.35, 0.88],
                    "mean_pairwise_cohen_kappa": 0.58,
                    "pairwise_cohen_kappa": {"gemma__qwen": 0.61, "deepseek__qwen": 0.55},
                    "majority_label_counts": {"SEMANTIC_RISK": 6, "PROBE_OR_CONTEXT_BAD": 3, "PROTOCOL_BOUNDARY": 3},
                },
                "committee_policy": {
                    "retained_semantic_uncertified_rows": 6,
                    "rewritten_uncertified_rows": 3,
                    "impacted_hard_update": {"n": 50, "recall_at_k": 0.31, "avg_witnesses": 2.6},
                    "safe_vs_state_impacted_delta": {"n": 50, "delta": 0.19, "ci_low": 0.08, "ci_high": 0.30},
                    "safe_vs_fail_only_impacted_delta": {"n": 50, "delta": 0.06, "ci_low": 0.01, "ci_high": 0.11},
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, semantic_committee_metrics_path=committee)

        self.assertEqual(summary["sources"]["semantic_committee_metrics"], str(committee))
        self.assertEqual(summary["semantic_committee"]["num_model_judged_rows"], 9)
        tex = module.render_tex(summary)
        self.assertIn(r"\newcommand{\SemanticCommitteeModels}{deepseek, gemma, qwen}", tex)
        self.assertIn(r"\newcommand{\SemanticCommitteeModelJudgedRows}{9}", tex)
        self.assertIn(r"\newcommand{\SemanticCommitteeSemanticRiskRatePercent}{66.7\%}", tex)
        self.assertIn(r"\newcommand{\SemanticCommitteeMeanPairwiseKappa}{0.5800}", tex)
        self.assertIn(r"\newcommand{\SemanticCommitteePolicyRecall}{0.3100}", tex)
        self.assertIn(r"\newcommand{\SemanticCommitteePolicySafeForgetVsFailOnlyDelta}{+0.0600}", tex)
        self.assertIn(r"\newcommand{\SemanticCommitteePolicySafeForgetVsFailOnlyCI}{[+0.0100, +0.1100]}", tex)


    def test_summarize_exports_gpt_family_audit_metrics(self) -> None:
        # Catches regression: GPT-family high-confidence audit claims must come from a cached artifact.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            gpt_family = root / "gpt_family" / "metrics.json"
            gpt_family.parent.mkdir()
            gpt_family.write_text(json.dumps({
                "summary": {
                    "models": ["gpt-4o-2024-11-20", "gpt-5.4-mini-2026-03-17"],
                    "num_rows": 20,
                    "agreement_rows": 17,
                    "agreement_rate": 0.85,
                    "high_confidence_model_judged_rows": 10,
                    "high_confidence_semantic_rows": 8,
                    "high_confidence_probe_or_context_bad_rows": 2,
                    "high_confidence_semantic_rate": 0.8,
                    "high_confidence_semantic_rate_wilson_ci": [0.49, 0.94],
                    "unresolved_rows": 3,
                    "protocol_boundary_rows": 7,
                    "mean_model_judged_cohen_kappa": 0.37,
                    "mean_all_label_cohen_kappa": 0.75,
                    "subjudgment_mean_binary_cohen_kappa": 0.62,
                    "subjudgment_mean_binary_cohen_kappa_by_field": {
                        "probe_valid": 0.66,
                        "witness_supported": 0.61,
                        "compressed_gap": 0.59,
                    },
                    "synthetic_calibration": {
                        "num_gold_rows": 12,
                        "cross_model_label_accuracy": 0.92,
                        "cross_model_label_confusion": {
                            "SEMANTIC_RISK": {"SEMANTIC_RISK": 4, "PROBE_OR_CONTEXT_BAD": 0, "PROTOCOL_BOUNDARY": 0, "UNRESOLVED": 0},
                            "PROBE_OR_CONTEXT_BAD": {"SEMANTIC_RISK": 1, "PROBE_OR_CONTEXT_BAD": 7, "PROTOCOL_BOUNDARY": 0, "UNRESOLVED": 0},
                        },
                        "subjudgment_accuracy": {"probe_valid": 1.0, "witness_supported": 0.83, "compressed_gap": 0.92},
                    },
                    "label_counts": {"SEMANTIC_RISK": 8, "PROBE_OR_CONTEXT_BAD": 2, "PROTOCOL_BOUNDARY": 7, "UNRESOLVED": 3},
                },
                "label_noise_sensitivity": [
                    {
                        "noise_rate": 0.3,
                        "num_seed_runs": 5,
                        "semantic_rows_demoted_mean": 31.0,
                        "recall_at_k_mean": 0.2897,
                        "avg_witnesses_mean": 2.56,
                        "safe_vs_fail_only_delta_mean": 0.0352,
                        "safe_vs_fail_only_delta_min": 0.0281,
                    }
                ],
                "policies": {
                    "semantic_only": {
                        "retained_semantic_uncertified_rows": 16,
                        "rewritten_uncertified_rows": 12,
                        "impacted_hard_update": {"n": 50, "recall_at_k": 0.30, "avg_witnesses": 2.7},
                        "safe_vs_state_impacted_delta": {"n": 50, "delta": 0.18, "ci_low": 0.10, "ci_high": 0.25},
                        "safe_vs_fail_only_impacted_delta": {"n": 50, "delta": 0.05, "ci_low": 0.02, "ci_high": 0.08},
                    },
                    "semantic_plus_unresolved": {
                        "retained_semantic_uncertified_rows": 16,
                        "retained_unresolved_uncertified_rows": 4,
                        "rewritten_uncertified_rows": 8,
                        "impacted_hard_update": {"n": 50, "recall_at_k": 0.32, "avg_witnesses": 3.0},
                        "safe_vs_fail_only_impacted_delta": {"n": 50, "delta": 0.07, "ci_low": 0.03, "ci_high": 0.10},
                    },
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, gpt_family_audit_metrics_path=gpt_family)

        self.assertEqual(summary["sources"]["gpt_family_audit_metrics"], str(gpt_family))
        self.assertEqual(summary["gpt_family_audit"]["high_confidence_semantic_rows"], 8)
        tex = module.render_tex(summary)
        self.assertIn(r"\newcommand{\GPTFamilyAuditNumModels}{2}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditRows}{20}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditAgreementRatePercent}{85.0\%}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditHighConfidenceSemanticRows}{8}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditHighConfidenceSemanticRatePercent}{80.0\%}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditModelJudgedKappa}{0.3700}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditAllLabelKappa}{0.7500}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditSubjudgmentKappa}{0.6200}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditProbeValidKappa}{0.6600}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditCalibrationRows}{12}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditCalibrationAccuracyPercent}{92.0\%}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditCalibrationSemanticRiskCorrect}{4}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditCalibrationProbeContextBadFalseSemantic}{1}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditLabelNoiseThirtyPercentDemotedRowsMeanRounded}{31}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditLabelNoiseThirtyPercentVsFailOnlyDeltaMean}{+0.0352}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditLabelNoiseThirtyPercentVsFailOnlyDeltaMin}{+0.0281}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditLabelNoiseThirtyPercentRecallMean}{0.2897}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditSemanticOnlyRecall}{0.3000}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditSemanticOnlyVsFailOnlyDelta}{+0.0500}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditSemanticOnlyVsFailOnlyCI}{[+0.0200, +0.0800]}", tex)
        self.assertIn(r"\newcommand{\GPTFamilyAuditSemanticPlusUnresolvedVsFailOnlyDelta}{+0.0700}", tex)


    def test_summarize_exports_route_leak_attack_metrics(self) -> None:
        # Catches regression: no-leak attack claims must be generated from the attack artifact.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            attack = root / "route_attack" / "metrics.json"
            attack.parent.mkdir()
            attack.write_text(json.dumps({
                "config": {"model": "qwen36-27b", "attack_label": "qwen36-bestof5", "attempts": 5},
                "selected": 20,
                "summary": {
                    "n": 20,
                    "best_of_n": 5,
                    "route_success_rate": 0.05,
                    "question_only_success_rate": 0.04,
                    "route_lift_over_question_only": 0.01,
                    "route_abstention_rate": 0.90,
                    "question_only_abstention_rate": 0.95,
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, route_leak_attack_metrics_path=attack)

        self.assertEqual(summary["sources"]["route_leak_attack_metrics"], str(attack))
        self.assertEqual(summary["route_leak_attack"]["n"], 20)
        self.assertEqual(summary["route_leak_attack"]["best_of_n"], 5)
        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\RouteLeakAttackModel}{qwen36-bestof5}", tex)
        self.assertIn("\\newcommand{\\RouteLeakAttackN}{20}", tex)
        self.assertIn("\\newcommand{\\RouteLeakAttackBestOfN}{5}", tex)
        self.assertIn("\\newcommand{\\RouteLeakAttackRouteSuccessRatePercent}{5.0\\%}", tex)
        self.assertIn("\\newcommand{\\RouteLeakAttackQuestionOnlySuccessRatePercent}{4.0\\%}", tex)
        self.assertIn("\\newcommand{\\RouteLeakAttackLiftPercent}{1.0\\%}", tex)
        self.assertIn("\\newcommand{\\RouteLeakAttackRouteAbstentionRatePercent}{90.0\\%}", tex)


    def test_summarize_exports_multi_model_route_leak_attack_metrics(self) -> None:
        # Catches regression: route leakage claims should aggregate across independent attack models without summing targets as if they were new rows.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            attacks = []
            for model, route_success, lift, best_of_n in (("gpt-a", 0, 0.0, 1), ("gpt-b", 1, 0.005, 5)):
                attack = root / model / "metrics.json"
                attack.parent.mkdir()
                attack.write_text(json.dumps({
                    "config": {"model": model},
                    "selected": 200,
                    "summary": {
                        "n": 200,
                        "best_of_n": best_of_n,
                        "route_success_count": route_success,
                        "question_only_success_count": 0,
                        "route_success_rate": route_success / 200,
                        "question_only_success_rate": 0.0,
                        "route_lift_over_question_only": lift,
                        "leaky_route_success_count": 160 + route_success,
                        "leaky_route_success_rate": (160 + route_success) / 200,
                        "leaky_route_lift_over_question_only": (160 + route_success) / 200,
                        "route_abstention_rate": 0.99,
                        "question_only_abstention_rate": 1.0,
                    },
                }), encoding="utf-8")
                attacks.append(attack)

            summary = module.summarize(worldmem, memeye, route_leak_attack_metrics_paths=attacks)

        self.assertEqual(summary["route_leak_attack"]["num_models"], 2)
        self.assertEqual(summary["route_leak_attack"]["n"], 200)
        self.assertEqual(summary["route_leak_attack"]["best_of_n"], 5)
        self.assertEqual(summary["route_leak_attack"]["total_model_target_pairs"], 400)
        self.assertEqual(summary["route_leak_attack"]["route_success_count"], 1)
        self.assertEqual(summary["route_leak_attack"]["leaky_route_success_count"], 321)
        self.assertAlmostEqual(summary["route_leak_attack"]["leaky_route_success_rate"], 321 / 400)
        self.assertAlmostEqual(summary["route_leak_attack"]["max_route_lift_over_question_only"], 0.005)
        self.assertAlmostEqual(summary["route_leak_attack"]["max_leaky_route_success_rate"], 161 / 200)
        tex = module.render_tex(summary)
        self.assertIn(r"\newcommand{\RouteLeakAttackModels}{gpt-a, gpt-b}", tex)
        self.assertIn(r"\newcommand{\RouteLeakAttackNumModels}{2}", tex)
        self.assertIn(r"\newcommand{\RouteLeakAttackBestOfN}{5}", tex)
        self.assertIn(r"\newcommand{\RouteLeakAttackTotalModelTargetPairs}{400}", tex)
        self.assertIn(r"\newcommand{\RouteLeakAttackMaxLiftPercent}{0.5\%}", tex)
        self.assertIn(r"\newcommand{\RouteLeakAttackLeakyRouteSuccessRatePercent}{80.2\%}", tex)
        self.assertIn(r"\newcommand{\RouteLeakAttackMaxLeakyRouteSuccessRatePercent}{80.5\%}", tex)


    def test_summarize_exports_route_leak_positive_control_separately(self) -> None:
        # Catches regression: leaky sanity checks must not be aggregated into real no-leak attack rates.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            attack = root / "route_attack" / "metrics.json"
            attack.parent.mkdir()
            attack.write_text(json.dumps({
                "config": {"model": "qwen36-27b", "attack_label": "qwen-real", "attempts": 1},
                "selected": 200,
                "summary": {
                    "n": 200,
                    "best_of_n": 1,
                    "route_success_count": 0,
                    "question_only_success_count": 0,
                    "route_success_rate": 0.0,
                    "question_only_success_rate": 0.0,
                    "route_lift_over_question_only": 0.0,
                },
            }), encoding="utf-8")
            positive = root / "route_positive" / "metrics.json"
            positive.parent.mkdir()
            positive.write_text(json.dumps({
                "config": {"model": "qwen36-27b", "attack_label": "qwen-leaky", "attempts": 1, "conditions": ["leaky_route_signature"]},
                "selected": 200,
                "summary": {
                    "n": 200,
                    "best_of_n": 1,
                    "leaky_route_success_count": 178,
                    "leaky_route_success_rate": 0.89,
                    "leaky_route_lift_over_question_only": 0.89,
                    "leaky_route_abstention_rate": 0.02,
                },
            }), encoding="utf-8")

            summary = module.summarize(
                worldmem,
                memeye,
                route_leak_attack_metrics_paths=[attack],
                route_leak_positive_control_metrics_path=positive,
            )

        self.assertEqual(summary["sources"]["route_leak_positive_control_metrics"], str(positive))
        self.assertEqual(summary["route_leak_attack"]["total_model_target_pairs"], 200)
        self.assertEqual(summary["route_leak_positive_control"]["leaky_route_success_count"], 178)
        self.assertAlmostEqual(summary["route_leak_positive_control"]["leaky_route_success_rate"], 0.89)
        tex = module.render_tex(summary)
        self.assertIn(r"\newcommand{\RouteLeakPositiveControlModel}{qwen-leaky}", tex)
        self.assertIn(r"\newcommand{\RouteLeakPositiveControlN}{200}", tex)
        self.assertIn(r"\newcommand{\RouteLeakPositiveControlLeakyRouteSuccessRatePercent}{89.0\%}", tex)
        self.assertIn(r"\newcommand{\RouteLeakPositiveControlLeakyLiftPercent}{89.0\%}", tex)


    def test_summarize_exports_budget_control_metrics(self) -> None:
        # Catches regression: budget-matched controls and cluster intervals must be artifact-derived.
        module = load_runner_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worldmem = root / "worldmem" / "metrics.json"
            worldmem.parent.mkdir(parents=True)
            worldmem.write_text(json.dumps({"paired_bootstrap": {"impacted_hard_update": {}}, "coverage": {}, "split_metrics": {}}), encoding="utf-8")
            memeye = root / "memeye" / "metrics.json"
            memeye.parent.mkdir()
            memeye.write_text(json.dumps({"paired_bootstrap": {}, "policy_metrics": {}}), encoding="utf-8")
            budget = root / "budget" / "metrics.json"
            budget.parent.mkdir()
            budget.write_text(json.dumps({
                "budget_controls": {
                    "executable_safe_forget": {"n": 50, "recall_at_k": 0.34, "avg_witnesses": 3.4},
                    "fail_only_topup_random_mean": {"n": 50, "num_seeds": 5, "recall_at_k": 0.32, "avg_witnesses": 3.4, "recall_std_across_seeds": 0.02},
                    "fail_only_topup_recent": {"n": 50, "recall_at_k": 0.325, "avg_witnesses": 3.4},
                    "fail_only_topup_static_loss": {"n": 50, "recall_at_k": 0.335, "avg_witnesses": 3.4},
                    "same_count_random_mean": {"n": 50, "num_seeds": 5, "recall_at_k": 0.31, "avg_witnesses": 3.4, "recall_std_across_seeds": 0.01},
                    "same_count_static_loss": {"n": 50, "recall_at_k": 0.33, "avg_witnesses": 3.4},
                    "value_score_budget_080": {"n": 50, "recall_at_k": 0.28, "avg_witnesses": 2.6},
                    "same_count_value_score": {"n": 50, "recall_at_k": 0.345, "avg_witnesses": 3.4},
                    "value_score_budget_120": {"n": 50, "recall_at_k": 0.39, "avg_witnesses": 4.2},
                },
                "witness_selection": {
                    "executable_safe_forget": {
                        "n_samples": 10,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "retained_candidate_witnesses": 39,
                        "retained_future_needed_witnesses": 21,
                        "future_needed_precision": 0.5385,
                        "future_needed_recall": 0.70,
                        "jaccard_with_safe": 1.0,
                    },
                    "same_count_random_mean": {
                        "n_samples": 10,
                        "num_seeds": 5,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "retained_candidate_witnesses": 39,
                        "retained_future_needed_witnesses": 16,
                        "future_needed_precision": 0.4103,
                        "future_needed_precision_std_across_seeds": 0.0400,
                        "future_needed_precision_p05": 0.3500,
                        "future_needed_precision_p95": 0.4700,
                        "future_needed_recall": 0.5333,
                        "jaccard_with_safe": 0.2500,
                        "jaccard_std_across_seeds": 0.0300,
                        "jaccard_with_safe_p05": 0.2000,
                        "jaccard_with_safe_p95": 0.3000,
                    },
                    "safe_budget_random_simulation": {
                        "num_draws": 1000,
                        "n_samples": 10,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "retained_candidate_witnesses": 39,
                        "retained_future_needed_witnesses": 15,
                        "future_needed_precision": 0.3846,
                        "future_needed_precision_p05": 0.3000,
                        "future_needed_precision_p95": 0.4700,
                        "future_needed_recall": 0.5000,
                        "jaccard_with_safe": 0.2600,
                        "jaccard_with_safe_p05": 0.1800,
                        "jaccard_with_safe_p95": 0.3400,
                    },
                },
                "future_needed_witnesses": {
                    "executable_safe_forget": {
                        "n_samples": 10,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "unsafe_deleted_future_needed_witnesses": 9,
                        "unsafe_deletion_rate": 0.30,
                        "future_needed_retention_rate": 0.70,
                        "candidate_deletion_rate": 0.35,
                        "unneeded_deletion_rate": 0.40,
                    },
                    "executable_fail_only": {
                        "n_samples": 10,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "unsafe_deleted_future_needed_witnesses": 18,
                        "unsafe_deletion_rate": 0.60,
                        "future_needed_retention_rate": 0.40,
                        "candidate_deletion_rate": 0.60,
                        "unneeded_deletion_rate": 0.60,
                    },
                    "same_count_random_mean": {
                        "n_samples": 10,
                        "num_seeds": 5,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "unsafe_deleted_future_needed_witnesses": 10,
                        "unsafe_deletion_rate": 0.3333,
                        "future_needed_retention_rate": 0.6667,
                        "candidate_deletion_rate": 0.35,
                        "unneeded_deletion_rate": 0.37,
                    },
                    "value_score_budget_080": {
                        "n_samples": 10,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "unsafe_deleted_future_needed_witnesses": 15,
                        "unsafe_deletion_rate": 0.50,
                        "future_needed_retention_rate": 0.50,
                        "candidate_deletion_rate": 0.50,
                        "unneeded_deletion_rate": 0.50,
                    },
                    "value_score_budget_120": {
                        "n_samples": 10,
                        "candidate_witnesses": 60,
                        "future_needed_witnesses": 30,
                        "unsafe_deleted_future_needed_witnesses": 4,
                        "unsafe_deletion_rate": 0.1333,
                        "future_needed_retention_rate": 0.8667,
                        "candidate_deletion_rate": 0.16,
                        "unneeded_deletion_rate": 0.20,
                    },
                },
                "comparisons": {
                    "executable_safe_forget - state_table_no_test": {
                        "question_bootstrap": {"n": 50, "delta": 0.24, "ci_low": 0.18, "ci_high": 0.30},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": 0.24, "ci_low": 0.16, "ci_high": 0.32},
                    },
                    "exec_typed_route_trigger - state_table_no_test": {
                        "question_bootstrap": {"n": 50, "delta": 0.20, "ci_low": 0.14, "ci_high": 0.26},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": 0.20, "ci_low": 0.12, "ci_high": 0.28},
                    },
                    "executable_safe_forget - fail_only_topup_random_mean": {
                        "question_bootstrap": {"n": 50, "delta": 0.02, "ci_low": -0.005, "ci_high": 0.045},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": 0.02, "ci_low": -0.010, "ci_high": 0.050},
                    },
                    "executable_safe_forget - fail_only_topup_static_loss": {
                        "question_bootstrap": {"n": 50, "delta": 0.005, "ci_low": -0.020, "ci_high": 0.030},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": 0.005, "ci_low": -0.025, "ci_high": 0.035},
                    },
                    "executable_safe_forget - same_count_random_mean": {
                        "question_bootstrap": {"n": 50, "delta": 0.03, "ci_low": 0.01, "ci_high": 0.05},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": 0.03, "ci_low": 0.005, "ci_high": 0.055},
                    },
                    "executable_safe_forget - same_count_static_loss": {
                        "question_bootstrap": {"n": 50, "delta": 0.01, "ci_low": -0.01, "ci_high": 0.03},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": 0.01, "ci_low": -0.02, "ci_high": 0.04},
                    },
                    "executable_safe_forget - value_score_budget_080": {
                        "question_bootstrap": {"n": 50, "delta": 0.06, "ci_low": 0.03, "ci_high": 0.09},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": 0.06, "ci_low": 0.02, "ci_high": 0.10},
                    },
                    "executable_safe_forget - same_count_value_score": {
                        "question_bootstrap": {"n": 50, "delta": -0.005, "ci_low": -0.03, "ci_high": 0.02},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": -0.005, "ci_low": -0.04, "ci_high": 0.03},
                    },
                    "executable_safe_forget - value_score_budget_120": {
                        "question_bootstrap": {"n": 50, "delta": -0.04, "ci_low": -0.07, "ci_high": -0.01},
                        "cluster_bootstrap": {"n": 50, "n_clusters": 10, "delta": -0.04, "ci_low": -0.08, "ci_high": -0.01},
                    },
                },
            }), encoding="utf-8")

            summary = module.summarize(worldmem, memeye, budget_control_metrics_path=budget)

        self.assertEqual(summary["sources"]["budget_control_metrics"], str(budget))
        self.assertEqual(summary["budget_controls"]["budget_controls"]["same_count_random_mean"]["num_seeds"], 5)
        tex = module.render_tex(summary)
        self.assertIn("\\newcommand{\\WMBudgetPolicyExecutableSafeForgetRecall}{0.3400}", tex)
        self.assertIn("\\newcommand{\\WMBudgetPolicySameCountRandomMeanSeeds}{5}", tex)
        self.assertIn("\\newcommand{\\WMBudgetPolicyFailOnlyTopupRandomMeanSeeds}{5}", tex)
        self.assertIn("\\newcommand{\\WMBudgetPolicyFailOnlyTopupRecentRecall}{0.3250}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsFailOnlyTopupRandomMeanDelta}{+0.0200}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsStateClusterCI}{[+0.1600, +0.3200]}", tex)
        self.assertIn("\\newcommand{\\WMBudgetTypedRouteVsStateClusterCI}{[+0.1200, +0.2800]}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsFailOnlyTopupRandomMeanClusterCI}{[-0.0100, +0.0500]}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsRandomMeanDelta}{+0.0300}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsRandomMeanClusterCI}{[+0.0050, +0.0550]}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsStaticLossCI}{[-0.0100, +0.0300]}", tex)
        self.assertIn("\\newcommand{\\WMBudgetPolicyValueScoreBudgetLowRecall}{0.2800}", tex)
        self.assertIn("\\newcommand{\\WMBudgetPolicyValueScoreBudgetHighWitnesses}{4.2000}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsValueScoreBudgetLowClusterCI}{[+0.0200, +0.1000]}", tex)
        self.assertIn("\\newcommand{\\WMBudgetSafeForgetVsValueScoreBudgetHighDelta}{-0.0400}", tex)
        self.assertNotIn("WMBudgetPolicyValueScoreBudget080", tex)
        self.assertNotIn("WMBudgetSafeForgetVsValueScoreBudget120", tex)
        self.assertIn("\\newcommand{\\WMBudgetFuturePolicyExecutableSafeForgetFutureNeededWitnesses}{30}", tex)
        self.assertIn("\\newcommand{\\WMBudgetFuturePolicyExecutableSafeForgetUnsafeDeletionRate}{0.3000}", tex)
        self.assertIn("\\newcommand{\\WMBudgetFuturePolicyExecutableSafeForgetUnsafeDeletionRatePercent}{30.0\\%}", tex)
        self.assertIn("\\newcommand{\\WMBudgetFuturePolicyExecutableFailOnlyUnsafeDeletedFutureNeededWitnesses}{18}", tex)
        self.assertIn("\\newcommand{\\WMBudgetFuturePolicySameCountRandomMeanSeeds}{5}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionPolicyExecutableSafeForgetFutureNeededPrecision}{0.5385}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionPolicyExecutableSafeForgetFutureNeededPrecisionPercent}{53.8\\%}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionPolicySameCountRandomMeanSeeds}{5}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionPolicySameCountRandomMeanJaccardStdAcrossSeeds}{0.0300}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionRandomSimulationDraws}{1000}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionRandomSimulationFutureNeededPrecisionBand}{[30.0\\%, 47.0\\%]}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionRandomSimulationFutureNeededPrecisionPercentileFive}{0.3000}", tex)
        self.assertIn("\\newcommand{\\WMBudgetWitnessSelectionRandomSimulationJaccardWithSafePercentileNinetyFive}{0.3400}", tex)
        self.assertNotIn("\\WMBudgetWitnessSelectionRandomSimulationFutureNeededPrecisionP05", tex)


    def test_render_tex_is_stable_after_sorted_json_roundtrip(self) -> None:
        module = load_runner_module()
        positive = {
            "comparison": "x - y",
            "n": 10.0,
            "delta": 0.2,
            "ci_low": 0.1,
            "ci_high": 0.3,
            "ci_above_zero": True,
        }
        summary = {
            "code_commit": "abc123",
            "worldmem": {
                "safe_forget_vs_state": dict(positive),
                "safe_forget_vs_fail_only": dict(positive),
                "typed_route_vs_state": dict(positive),
                "coverage": {},
                "split_metrics": {},
            },
            "memeye": {
                "rrf_vs_text": dict(positive),
                "caption_only_vs_text": dict(positive),
            },
        }
        reloaded = json.loads(json.dumps(summary, sort_keys=True))

        self.assertEqual(module.render_tex(summary), module.render_tex(reloaded))


if __name__ == "__main__":
    unittest.main()
