# SafeForget result summary

Code commit: ``

## Sources

- `worldmem_metrics`: `<RUN_DIR>/worldmem_gate/metrics.json`
- `memeye_metrics`: `<RUN_DIR>/memeye_gemma/metrics.json`
- `worldmem_certificate_traces`: `<RUN_DIR>/worldmem_certificate/traces.jsonl`
- `worldmem_certificate_metrics`: `<RUN_DIR>/worldmem_certificate/metrics.json`
- `worldmem_sample_manifest`: `<RUN_DIR>/manifests/interactive_transition_manifest.json`
- `metamorphic_metrics`: `<RUN_DIR>/verifier_metamorphic_checks/metrics.json`
- `worldmem_answer_metrics`: `<RUN_DIR>/worldmem_answer_accuracy/metrics.json`
- `second_verifier_metrics`: `<RUN_DIR>/worldmem_second_verifier/metrics.json`
- `seed_robustness_metrics`: `<RUN_DIR>/worldmem_seed_replays/metrics.json`
- `raw_image_metrics`: `<RUN_DIR>/worldmem_raw_image_certificate/metrics.json`
- `raw_image_downstream_metrics`: `<RUN_DIR>/worldmem_raw_image_replay/metrics.json`
- `budget_control_metrics`: `<RUN_DIR>/worldmem_budget_controls/metrics.json`
- `probe_budget_metrics`: `<RUN_DIR>/worldmem_probe_budget/metrics.json`
- `semantic_audit_metrics`: `<RUN_DIR>/uncertified_audit_qwen/metrics.json`
- `semantic_committee_metrics`: `<RUN_DIR>/uncertified_audit_committee/metrics.json`
- `gpt_family_audit_metrics`: `<RUN_DIR>/uncertified_audit_gpt/metrics.json`
- `route_leak_attack_metrics`: `['<RUN_DIR>/route_leak_qwen/metrics.json', '<RUN_DIR>/route_leak_gpt4o/metrics.json', '<RUN_DIR>/route_leak_gpt4o_bestof5/metrics.json', '<RUN_DIR>/route_leak_gpt54mini/metrics.json', '<RUN_DIR>/route_leak_gpt54mini_bestof5/metrics.json']`
- `route_leak_positive_control_metrics`: `<RUN_DIR>/route_leak_qwen_positive_control/metrics.json`

## Paired differences

| Section | Key | n | Delta | 95% CI | CI above zero |
| --- | --- | ---: | ---: | ---: | --- |
| worldmem | safe_forget_vs_state | 452 | +0.2288 | [+0.2003, +0.2566] | True |
| worldmem | safe_forget_vs_fail_only | 452 | +0.0876 | [+0.0677, +0.1091] | True |
| worldmem | safe_forget_full_hard_vs_state | 1282 | +0.0712 | [+0.0588, +0.0836] | True |
| worldmem | safe_forget_full_hard_vs_fail_only | 1282 | +0.0281 | [+0.0203, +0.0359] | True |
| worldmem | typed_route_vs_transition_summary | 452 | -0.0506 | [-0.0715, -0.0299] | False |
| worldmem | typed_route_vs_static_loss | 452 | -0.0135 | [-0.0381, +0.0111] | False |
| worldmem | typed_route_vs_recent | 452 | -0.0270 | [-0.0498, -0.0038] | False |
| worldmem | typed_route_vs_state | 452 | +0.2135 | [+0.1852, +0.2407] | True |
| worldmem_answer | safe_forget_vs_state | 452 | +0.0553 | [+0.0288, +0.0841] | True |
| worldmem_answer | safe_forget_vs_fail_only | 452 | +0.0243 | [+0.0044, +0.0442] | True |
| worldmem_answer | typed_route_vs_state | 452 | +0.0465 | [+0.0199, +0.0752] | True |
| worldmem_answer | typed_route_vs_fail_only | 452 | +0.0155 | [-0.0022, +0.0354] | False |
| second_verifier | safe_forget_vs_state | 452 | +0.1899 | [+0.1631, +0.2175] | True |
| second_verifier | safe_forget_vs_fail_only | 452 | +0.0832 | [+0.0637, +0.1043] | True |
| second_verifier | typed_route_vs_state | 452 | +0.1751 | [+0.1492, +0.2021] | True |
| memeye | rrf_vs_caption | 371 | -0.0054 | [-0.0350, +0.0229] | False |
| memeye | rrf_vs_text | 371 | +0.0377 | [+0.0007, +0.0721] | True |
| memeye | caption_augmented_vs_caption | 371 | +0.0189 | [-0.0148, +0.0526] | False |
| memeye | caption_only_vs_text | 371 | +0.0431 | [+0.0020, +0.0863] | True |

## Main Comparisons

Comparisons under the shared information contract whose 95% CI lies above zero.

| Section | Key | Role | n | Delta | 95% CI |
| --- | --- | --- | ---: | ---: | ---: |
| worldmem | safe_forget_vs_state | faithful_comparison | 452 | +0.2288 | [+0.2003, +0.2566] |
| worldmem | safe_forget_vs_fail_only | faithful_comparison | 452 | +0.0876 | [+0.0677, +0.1091] |
| worldmem | typed_route_vs_state | deployable_bridge | 452 | +0.2135 | [+0.1852, +0.2407] |
| worldmem_answer | safe_forget_vs_state | behavioral_closure | 452 | +0.0553 | [+0.0288, +0.0841] |
| worldmem_answer | safe_forget_vs_fail_only | behavioral_closure | 452 | +0.0243 | [+0.0044, +0.0442] |
| worldmem_answer | typed_route_vs_state | deployable_answer_bridge | 452 | +0.0465 | [+0.0199, +0.0752] |
| second_verifier | safe_forget_vs_state | independent_verifier_robustness | 452 | +0.1899 | [+0.1631, +0.2175] |
| second_verifier | safe_forget_vs_fail_only | independent_verifier_robustness | 452 | +0.0832 | [+0.0637, +0.1043] |
| memeye | rrf_vs_text | answer_validation | 371 | +0.0377 | [+0.0007, +0.0721] |
| memeye | caption_only_vs_text | answer_validation | 371 | +0.0431 | [+0.0020, +0.0863] |

## Predefined WorldMem Slice Evidence

| Dimension | Slice | Comparison | n | Delta | 95% CI |
| --- | --- | --- | ---: | ---: | ---: |
| dataset | eb_alfred_complex_instruction | executable_safe_forget - state_table_no_test | 73 | +0.2043 | [+0.1393, +0.2728] |
| dataset | eb_alfred_complex_instruction | executable_safe_forget - executable_fail_only | 73 | +0.0765 | [+0.0320, +0.1279] |
| dataset | eb_nav_complex_instruction | executable_safe_forget - state_table_no_test | 102 | +0.2443 | [+0.1871, +0.3007] |
| dataset | eb_nav_complex_instruction | executable_safe_forget - executable_fail_only | 102 | +0.1152 | [+0.0719, +0.1634] |
| dataset | eb_nav_long_horizon | executable_safe_forget - state_table_no_test | 103 | +0.2366 | [+0.1786, +0.2968] |
| dataset | eb_nav_long_horizon | executable_safe_forget - executable_fail_only | 103 | +0.1160 | [+0.0646, +0.1715] |
| dataset | webarena_lite | executable_safe_forget - state_table_no_test | 174 | +0.2255 | [+0.1793, +0.2729] |
| dataset | webarena_lite | executable_safe_forget - executable_fail_only | 174 | +0.0594 | [+0.0335, +0.0876] |
| question_type | CMR | executable_safe_forget - state_table_no_test | 110 | +0.2098 | [+0.1659, +0.2553] |
| question_type | CMR | executable_safe_forget - executable_fail_only | 110 | +0.0841 | [+0.0485, +0.1235] |
| question_type | DU | executable_safe_forget - state_table_no_test | 122 | +0.2705 | [+0.2172, +0.3238] |
| question_type | DU | executable_safe_forget - executable_fail_only | 122 | +0.1311 | [+0.0820, +0.1803] |
| question_type | MC | executable_safe_forget - state_table_no_test | 80 | +0.4625 | [+0.3688, +0.5500] |
| question_type | MC | executable_safe_forget - executable_fail_only | 80 | +0.1313 | [+0.0688, +0.2000] |
| question_type | TTL | executable_safe_forget - state_table_no_test | 140 | +0.0739 | [+0.0492, +0.0983] |
| question_type | TTL | executable_safe_forget - executable_fail_only | 140 | +0.0276 | [+0.0125, +0.0439] |

Rows with `CI above zero=True` are written to `paper_numbers.tex` as delta and CI macros.
