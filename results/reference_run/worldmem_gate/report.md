# WorldMem Executable SafeForget Gate

This run evaluates downstream evidence retrieval after applying executable forgetting certificates. The gate preserves a retired witness only when at least one sanitized probe is FAIL or UNCERTIFIED under dual execution; PASS-only witnesses are treated as safely forgettable.

## Coverage

Certified samples: 88/88.
Certified witnesses: 439; preserved witnesses: 303 (0.690).
Impacted hard-update questions: 452/1282 (0.353).

## Metrics

### impacted_hard_update

| Policy | n | Recall@5 | NDCG@5 | Hit@5 | MRR | Avg Candidates | Avg Witnesses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| state_table_no_test | 452 | 0.1161 | 0.1074 | 0.2965 | 0.1758 | 21.7 | 0.0 |
| executable_safe_forget | 452 | 0.3449 | 0.3141 | 0.6438 | 0.4364 | 25.2 | 3.5 |
| exec_probe_key_trigger | 452 | 0.3307 | 0.3025 | 0.6217 | 0.4227 | 24.5 | 2.8 |
| exec_typed_route_trigger | 452 | 0.3296 | 0.3012 | 0.6195 | 0.4206 | 24.5 | 2.8 |
| executable_fail_only | 452 | 0.2573 | 0.2349 | 0.5111 | 0.3364 | 23.7 | 2.0 |
| fail_only_topup_recent | 452 | 0.3528 | 0.3178 | 0.6571 | 0.4390 | 25.2 | 3.5 |
| fail_only_topup_static_loss | 452 | 0.3534 | 0.3193 | 0.6593 | 0.4395 | 25.2 | 3.5 |
| same_count_recent | 452 | 0.3566 | 0.3213 | 0.6482 | 0.4365 | 25.2 | 3.5 |
| same_count_static_loss | 452 | 0.3431 | 0.3115 | 0.6394 | 0.4273 | 25.2 | 3.5 |
| same_count_transition_summary | 452 | 0.3802 | 0.3436 | 0.7035 | 0.4701 | 25.1 | 3.4 |
| witness_visible_transition_upper | 452 | 0.4053 | 0.3676 | 0.7301 | 0.4946 | 25.2 | 3.5 |
| probe_key_trigger | 452 | 0.4063 | 0.3700 | 0.7389 | 0.5034 | 25.8 | 4.2 |
| probe_key_same_count | 452 | 0.3795 | 0.3464 | 0.7013 | 0.4799 | 24.8 | 3.2 |
| all_certified_witnesses | 452 | 0.4230 | 0.3838 | 0.7544 | 0.5149 | 26.7 | 5.0 |
| value_score_budget_0.8x | 452 | 0.2759 | 0.2547 | 0.5376 | 0.3625 | 24.2 | 2.5 |
| same_count_value_score | 452 | 0.3484 | 0.3200 | 0.6504 | 0.4465 | 25.2 | 3.5 |
| value_score_budget_1.2x | 452 | 0.3920 | 0.3564 | 0.7146 | 0.4848 | 26.0 | 4.3 |
| same_count_random_seed20260730 | 452 | 0.3334 | 0.3041 | 0.6283 | 0.4223 | 25.2 | 3.5 |
| same_count_random_seed20260731 | 452 | 0.3390 | 0.3092 | 0.6482 | 0.4312 | 25.2 | 3.5 |
| same_count_random_seed20260732 | 452 | 0.3422 | 0.3044 | 0.6305 | 0.4132 | 25.2 | 3.5 |
| same_count_random_seed20260733 | 452 | 0.3315 | 0.2966 | 0.6217 | 0.4091 | 25.2 | 3.5 |
| same_count_random_seed20260734 | 452 | 0.3479 | 0.3165 | 0.6460 | 0.4360 | 25.2 | 3.5 |
| fail_only_topup_random_seed20260730 | 452 | 0.3421 | 0.3099 | 0.6372 | 0.4268 | 25.2 | 3.5 |
| fail_only_topup_random_seed20260731 | 452 | 0.3410 | 0.3097 | 0.6394 | 0.4289 | 25.2 | 3.5 |
| fail_only_topup_random_seed20260732 | 452 | 0.3423 | 0.3079 | 0.6394 | 0.4241 | 25.2 | 3.5 |
| fail_only_topup_random_seed20260733 | 452 | 0.3456 | 0.3121 | 0.6527 | 0.4332 | 25.2 | 3.5 |
| fail_only_topup_random_seed20260734 | 452 | 0.3522 | 0.3201 | 0.6504 | 0.4414 | 25.2 | 3.5 |

### certified_sample_hard_update

| Policy | n | Recall@5 | NDCG@5 | Hit@5 | MRR | Avg Candidates | Avg Witnesses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| state_table_no_test | 1282 | 0.2078 | 0.1913 | 0.3916 | 0.2635 | 22.4 | 0.0 |
| executable_safe_forget | 1282 | 0.2790 | 0.2544 | 0.4977 | 0.3416 | 25.8 | 3.4 |
| exec_probe_key_trigger | 1282 | 0.2742 | 0.2510 | 0.4899 | 0.3377 | 25.1 | 2.7 |
| exec_typed_route_trigger | 1282 | 0.2738 | 0.2506 | 0.4891 | 0.3369 | 25.1 | 2.7 |
| executable_fail_only | 1282 | 0.2509 | 0.2293 | 0.4555 | 0.3099 | 24.3 | 1.9 |
| fail_only_topup_recent | 1282 | 0.2821 | 0.2561 | 0.5023 | 0.3429 | 25.8 | 3.4 |
| fail_only_topup_static_loss | 1282 | 0.2816 | 0.2558 | 0.5031 | 0.3422 | 25.8 | 3.4 |
| same_count_recent | 1282 | 0.2839 | 0.2582 | 0.5008 | 0.3431 | 25.8 | 3.4 |
| same_count_static_loss | 1282 | 0.2780 | 0.2537 | 0.4969 | 0.3395 | 25.8 | 3.4 |
| same_count_transition_summary | 1282 | 0.2913 | 0.2645 | 0.5179 | 0.3528 | 25.7 | 3.3 |
| witness_visible_transition_upper | 1282 | 0.2984 | 0.2714 | 0.5257 | 0.3598 | 25.8 | 3.4 |
| probe_key_trigger | 1282 | 0.2986 | 0.2724 | 0.5273 | 0.3627 | 26.4 | 4.1 |
| probe_key_same_count | 1282 | 0.2913 | 0.2659 | 0.5179 | 0.3567 | 25.4 | 3.1 |
| all_certified_witnesses | 1282 | 0.3036 | 0.2761 | 0.5312 | 0.3654 | 27.3 | 5.0 |
| value_score_budget_0.8x | 1282 | 0.2559 | 0.2351 | 0.4633 | 0.3187 | 24.8 | 2.5 |
| same_count_value_score | 1282 | 0.2796 | 0.2559 | 0.5000 | 0.3446 | 25.8 | 3.4 |
| value_score_budget_1.2x | 1282 | 0.2935 | 0.2675 | 0.5195 | 0.3563 | 26.6 | 4.3 |
| same_count_random_seed20260730 | 1282 | 0.2754 | 0.2517 | 0.4930 | 0.3380 | 25.8 | 3.4 |
| same_count_random_seed20260731 | 1282 | 0.2771 | 0.2532 | 0.4984 | 0.3406 | 25.8 | 3.4 |
| same_count_random_seed20260732 | 1282 | 0.2778 | 0.2512 | 0.4922 | 0.3346 | 25.8 | 3.4 |
| same_count_random_seed20260733 | 1282 | 0.2749 | 0.2497 | 0.4906 | 0.3342 | 25.8 | 3.4 |
| same_count_random_seed20260734 | 1282 | 0.2801 | 0.2561 | 0.4992 | 0.3434 | 25.8 | 3.4 |
| fail_only_topup_random_seed20260730 | 1282 | 0.2781 | 0.2533 | 0.4945 | 0.3387 | 25.8 | 3.4 |
| fail_only_topup_random_seed20260731 | 1282 | 0.2768 | 0.2527 | 0.4945 | 0.3390 | 25.8 | 3.4 |
| fail_only_topup_random_seed20260732 | 1282 | 0.2771 | 0.2516 | 0.4953 | 0.3371 | 25.8 | 3.4 |
| fail_only_topup_random_seed20260733 | 1282 | 0.2790 | 0.2541 | 0.5008 | 0.3416 | 25.8 | 3.4 |
| fail_only_topup_random_seed20260734 | 1282 | 0.2811 | 0.2569 | 0.5000 | 0.3447 | 25.8 | 3.4 |

## Cost Frontier

| Policy | n | Recall@5 | Avg Candidates | Avg Witnesses | Avg Selected Witnesses |
| --- | ---: | ---: | ---: | ---: | ---: |
| state_table_no_test | 452 | 0.1161 | 21.7 | 0.00 | 0.00 |
| executable_safe_forget | 452 | 0.3449 | 25.2 | 3.47 | 3.47 |
| exec_probe_key_trigger | 452 | 0.3307 | 24.5 | 2.85 | 2.85 |
| exec_typed_route_trigger | 452 | 0.3296 | 24.5 | 2.81 | 2.81 |
| executable_fail_only | 452 | 0.2573 | 23.7 | 1.98 | 1.98 |
| fail_only_topup_recent | 452 | 0.3528 | 25.2 | 3.47 | 3.47 |
| fail_only_topup_static_loss | 452 | 0.3534 | 25.2 | 3.47 | 3.47 |
| same_count_recent | 452 | 0.3566 | 25.2 | 3.47 | 3.47 |
| same_count_static_loss | 452 | 0.3431 | 25.2 | 3.47 | 3.47 |
| same_count_transition_summary | 452 | 0.3802 | 25.1 | 3.40 | 3.40 |
| witness_visible_transition_upper | 452 | 0.4053 | 25.2 | 3.47 | 3.47 |
| probe_key_trigger | 452 | 0.4063 | 25.8 | 4.15 | 4.15 |
| probe_key_same_count | 452 | 0.3795 | 24.8 | 3.16 | 3.16 |
| all_certified_witnesses | 452 | 0.4230 | 26.7 | 5.00 | 5.00 |
| value_score_budget_0.8x | 452 | 0.2759 | 24.2 | 2.52 | 2.52 |
| same_count_value_score | 452 | 0.3484 | 25.2 | 3.47 | 3.47 |
| value_score_budget_1.2x | 452 | 0.3920 | 26.0 | 4.32 | 4.32 |
| same_count_random_seed20260730 | 452 | 0.3334 | 25.2 | 3.47 | 3.47 |
| same_count_random_seed20260731 | 452 | 0.3390 | 25.2 | 3.47 | 3.47 |
| same_count_random_seed20260732 | 452 | 0.3422 | 25.2 | 3.47 | 3.47 |
| same_count_random_seed20260733 | 452 | 0.3315 | 25.2 | 3.47 | 3.47 |
| same_count_random_seed20260734 | 452 | 0.3479 | 25.2 | 3.47 | 3.47 |
| fail_only_topup_random_seed20260730 | 452 | 0.3421 | 25.2 | 3.47 | 3.47 |
| fail_only_topup_random_seed20260731 | 452 | 0.3410 | 25.2 | 3.47 | 3.47 |
| fail_only_topup_random_seed20260732 | 452 | 0.3423 | 25.2 | 3.47 | 3.47 |
| fail_only_topup_random_seed20260733 | 452 | 0.3456 | 25.2 | 3.47 | 3.47 |
| fail_only_topup_random_seed20260734 | 452 | 0.3522 | 25.2 | 3.47 | 3.47 |

## Slice Metrics (impacted_hard_update)

| Dimension | Slice | Policy | n | Recall@5 | Avg Witnesses |
| --- | --- | --- | ---: | ---: | ---: |
| dataset | eb_alfred_complex_instruction | state_table_no_test | 73 | 0.0721 | 0.00 |
| dataset | eb_alfred_complex_instruction | executable_safe_forget | 73 | 0.2765 | 3.14 |
| dataset | eb_alfred_complex_instruction | exec_probe_key_trigger | 73 | 0.2696 | 2.62 |
| dataset | eb_alfred_complex_instruction | exec_typed_route_trigger | 73 | 0.2696 | 2.62 |
| dataset | eb_alfred_complex_instruction | executable_fail_only | 73 | 0.2000 | 1.40 |
| dataset | eb_alfred_complex_instruction | fail_only_topup_recent | 73 | 0.2902 | 3.14 |
| dataset | eb_alfred_complex_instruction | fail_only_topup_static_loss | 73 | 0.3043 | 3.14 |
| dataset | eb_alfred_complex_instruction | same_count_recent | 73 | 0.2651 | 3.14 |
| dataset | eb_alfred_complex_instruction | same_count_static_loss | 73 | 0.2610 | 3.14 |
| dataset | eb_alfred_complex_instruction | same_count_transition_summary | 73 | 0.2952 | 3.01 |
| dataset | eb_alfred_complex_instruction | witness_visible_transition_upper | 73 | 0.3219 | 3.14 |
| dataset | eb_alfred_complex_instruction | probe_key_trigger | 73 | 0.3500 | 4.26 |
| dataset | eb_alfred_complex_instruction | probe_key_same_count | 73 | 0.3283 | 2.86 |
| dataset | eb_alfred_complex_instruction | all_certified_witnesses | 73 | 0.3500 | 5.00 |
| dataset | eb_alfred_complex_instruction | value_score_budget_0.8x | 73 | 0.1959 | 2.22 |
| dataset | eb_alfred_complex_instruction | same_count_value_score | 73 | 0.2820 | 3.14 |
| dataset | eb_alfred_complex_instruction | value_score_budget_1.2x | 73 | 0.3112 | 4.01 |
| dataset | eb_alfred_complex_instruction | same_count_random_seed20260730 | 73 | 0.2769 | 3.14 |
| dataset | eb_alfred_complex_instruction | same_count_random_seed20260731 | 73 | 0.2808 | 3.14 |
| dataset | eb_alfred_complex_instruction | same_count_random_seed20260732 | 73 | 0.2559 | 3.14 |
| dataset | eb_alfred_complex_instruction | same_count_random_seed20260733 | 73 | 0.2564 | 3.14 |
| dataset | eb_alfred_complex_instruction | same_count_random_seed20260734 | 73 | 0.3009 | 3.14 |
| dataset | eb_alfred_complex_instruction | fail_only_topup_random_seed20260730 | 73 | 0.2895 | 3.14 |
| dataset | eb_alfred_complex_instruction | fail_only_topup_random_seed20260731 | 73 | 0.2644 | 3.14 |
| dataset | eb_alfred_complex_instruction | fail_only_topup_random_seed20260732 | 73 | 0.2913 | 3.14 |
| dataset | eb_alfred_complex_instruction | fail_only_topup_random_seed20260733 | 73 | 0.3112 | 3.14 |
| dataset | eb_alfred_complex_instruction | fail_only_topup_random_seed20260734 | 73 | 0.3249 | 3.14 |
| dataset | eb_nav_complex_instruction | state_table_no_test | 102 | 0.1332 | 0.00 |
| dataset | eb_nav_complex_instruction | executable_safe_forget | 102 | 0.3775 | 3.65 |
| dataset | eb_nav_complex_instruction | exec_probe_key_trigger | 102 | 0.3676 | 3.14 |
| dataset | eb_nav_complex_instruction | exec_typed_route_trigger | 102 | 0.3676 | 3.14 |
| dataset | eb_nav_complex_instruction | executable_fail_only | 102 | 0.2623 | 1.99 |
| dataset | eb_nav_complex_instruction | fail_only_topup_recent | 102 | 0.3627 | 3.65 |
| dataset | eb_nav_complex_instruction | fail_only_topup_static_loss | 102 | 0.3815 | 3.65 |
| dataset | eb_nav_complex_instruction | same_count_recent | 102 | 0.3750 | 3.65 |
| dataset | eb_nav_complex_instruction | same_count_static_loss | 102 | 0.3799 | 3.65 |
| dataset | eb_nav_complex_instruction | same_count_transition_summary | 102 | 0.4257 | 3.63 |
| dataset | eb_nav_complex_instruction | witness_visible_transition_upper | 102 | 0.4395 | 3.65 |
| dataset | eb_nav_complex_instruction | probe_key_trigger | 102 | 0.4518 | 4.35 |
| dataset | eb_nav_complex_instruction | probe_key_same_count | 102 | 0.4199 | 3.47 |
| dataset | eb_nav_complex_instruction | all_certified_witnesses | 102 | 0.4592 | 5.00 |
| dataset | eb_nav_complex_instruction | value_score_budget_0.8x | 102 | 0.2770 | 2.65 |
| dataset | eb_nav_complex_instruction | same_count_value_score | 102 | 0.3472 | 3.65 |
| dataset | eb_nav_complex_instruction | value_score_budget_1.2x | 102 | 0.4036 | 4.48 |
| dataset | eb_nav_complex_instruction | same_count_random_seed20260730 | 102 | 0.3480 | 3.65 |
| dataset | eb_nav_complex_instruction | same_count_random_seed20260731 | 102 | 0.4011 | 3.65 |
| dataset | eb_nav_complex_instruction | same_count_random_seed20260732 | 102 | 0.3791 | 3.65 |
| dataset | eb_nav_complex_instruction | same_count_random_seed20260733 | 102 | 0.3350 | 3.65 |
| dataset | eb_nav_complex_instruction | same_count_random_seed20260734 | 102 | 0.3546 | 3.65 |
| dataset | eb_nav_complex_instruction | fail_only_topup_random_seed20260730 | 102 | 0.3456 | 3.65 |
| dataset | eb_nav_complex_instruction | fail_only_topup_random_seed20260731 | 102 | 0.3766 | 3.65 |
| dataset | eb_nav_complex_instruction | fail_only_topup_random_seed20260732 | 102 | 0.3742 | 3.65 |
| dataset | eb_nav_complex_instruction | fail_only_topup_random_seed20260733 | 102 | 0.3407 | 3.65 |
| dataset | eb_nav_complex_instruction | fail_only_topup_random_seed20260734 | 102 | 0.3497 | 3.65 |
| dataset | eb_nav_long_horizon | state_table_no_test | 103 | 0.1155 | 0.00 |
| dataset | eb_nav_long_horizon | executable_safe_forget | 103 | 0.3521 | 3.38 |
| dataset | eb_nav_long_horizon | exec_probe_key_trigger | 103 | 0.3351 | 2.63 |
| dataset | eb_nav_long_horizon | exec_typed_route_trigger | 103 | 0.3351 | 2.59 |
| dataset | eb_nav_long_horizon | executable_fail_only | 103 | 0.2361 | 1.82 |
| dataset | eb_nav_long_horizon | fail_only_topup_recent | 103 | 0.3526 | 3.38 |
| dataset | eb_nav_long_horizon | fail_only_topup_static_loss | 103 | 0.3405 | 3.38 |
| dataset | eb_nav_long_horizon | same_count_recent | 103 | 0.3683 | 3.38 |
| dataset | eb_nav_long_horizon | same_count_static_loss | 103 | 0.3553 | 3.38 |
| dataset | eb_nav_long_horizon | same_count_transition_summary | 103 | 0.3885 | 3.32 |
| dataset | eb_nav_long_horizon | witness_visible_transition_upper | 103 | 0.4201 | 3.38 |
| dataset | eb_nav_long_horizon | probe_key_trigger | 103 | 0.4172 | 4.02 |
| dataset | eb_nav_long_horizon | probe_key_same_count | 103 | 0.3982 | 2.94 |
| dataset | eb_nav_long_horizon | all_certified_witnesses | 103 | 0.4358 | 5.00 |
| dataset | eb_nav_long_horizon | value_score_budget_0.8x | 103 | 0.2963 | 2.46 |
| dataset | eb_nav_long_horizon | same_count_value_score | 103 | 0.3731 | 3.38 |
| dataset | eb_nav_long_horizon | value_score_budget_1.2x | 103 | 0.4087 | 4.19 |
| dataset | eb_nav_long_horizon | same_count_random_seed20260730 | 103 | 0.3214 | 3.38 |
| dataset | eb_nav_long_horizon | same_count_random_seed20260731 | 103 | 0.3456 | 3.38 |
| dataset | eb_nav_long_horizon | same_count_random_seed20260732 | 103 | 0.3686 | 3.38 |
| dataset | eb_nav_long_horizon | same_count_random_seed20260733 | 103 | 0.3531 | 3.38 |
| dataset | eb_nav_long_horizon | same_count_random_seed20260734 | 103 | 0.3707 | 3.38 |
| dataset | eb_nav_long_horizon | fail_only_topup_random_seed20260730 | 103 | 0.3227 | 3.38 |
| dataset | eb_nav_long_horizon | fail_only_topup_random_seed20260731 | 103 | 0.3186 | 3.38 |
| dataset | eb_nav_long_horizon | fail_only_topup_random_seed20260732 | 103 | 0.3278 | 3.38 |
| dataset | eb_nav_long_horizon | fail_only_topup_random_seed20260733 | 103 | 0.3583 | 3.38 |
| dataset | eb_nav_long_horizon | fail_only_topup_random_seed20260734 | 103 | 0.3675 | 3.38 |
| dataset | webarena_lite | state_table_no_test | 174 | 0.1248 | 0.00 |
| dataset | webarena_lite | executable_safe_forget | 174 | 0.3503 | 3.56 |
| dataset | webarena_lite | exec_probe_key_trigger | 174 | 0.3321 | 2.91 |
| dataset | webarena_lite | exec_typed_route_trigger | 174 | 0.3292 | 2.83 |
| dataset | webarena_lite | executable_fail_only | 174 | 0.2909 | 2.31 |
| dataset | webarena_lite | fail_only_topup_recent | 174 | 0.3733 | 3.56 |
| dataset | webarena_lite | fail_only_topup_static_loss | 174 | 0.3651 | 3.56 |
| dataset | webarena_lite | same_count_recent | 174 | 0.3774 | 3.56 |
| dataset | webarena_lite | same_count_static_loss | 174 | 0.3489 | 3.56 |
| dataset | webarena_lite | same_count_transition_summary | 174 | 0.3843 | 3.47 |
| dataset | webarena_lite | witness_visible_transition_upper | 174 | 0.4116 | 3.56 |
| dataset | webarena_lite | probe_key_trigger | 174 | 0.3967 | 4.07 |
| dataset | webarena_lite | probe_key_same_count | 174 | 0.3661 | 3.22 |
| dataset | webarena_lite | all_certified_witnesses | 174 | 0.4250 | 4.99 |
| dataset | webarena_lite | value_score_budget_0.8x | 174 | 0.2967 | 2.61 |
| dataset | webarena_lite | same_count_value_score | 174 | 0.3624 | 3.56 |
| dataset | webarena_lite | value_score_budget_1.2x | 174 | 0.4092 | 4.43 |
| dataset | webarena_lite | same_count_random_seed20260730 | 174 | 0.3556 | 3.56 |
| dataset | webarena_lite | same_count_random_seed20260731 | 174 | 0.3230 | 3.56 |
| dataset | webarena_lite | same_count_random_seed20260732 | 174 | 0.3412 | 3.56 |
| dataset | webarena_lite | same_count_random_seed20260733 | 174 | 0.3482 | 3.56 |
| dataset | webarena_lite | same_count_random_seed20260734 | 174 | 0.3503 | 3.56 |
| dataset | webarena_lite | fail_only_topup_random_seed20260730 | 174 | 0.3738 | 3.56 |
| dataset | webarena_lite | fail_only_topup_random_seed20260731 | 174 | 0.3656 | 3.56 |
| dataset | webarena_lite | fail_only_topup_random_seed20260732 | 174 | 0.3536 | 3.56 |
| dataset | webarena_lite | fail_only_topup_random_seed20260733 | 174 | 0.3556 | 3.56 |
| dataset | webarena_lite | fail_only_topup_random_seed20260734 | 174 | 0.3560 | 3.56 |
| question_type | CMR | state_table_no_test | 110 | 0.1636 | 0.00 |
| question_type | CMR | executable_safe_forget | 110 | 0.3735 | 3.49 |
| question_type | CMR | exec_probe_key_trigger | 110 | 0.3659 | 2.83 |
| question_type | CMR | exec_typed_route_trigger | 110 | 0.3659 | 2.76 |
| question_type | CMR | executable_fail_only | 110 | 0.2894 | 2.03 |
| question_type | CMR | fail_only_topup_recent | 110 | 0.3644 | 3.49 |
| question_type | CMR | fail_only_topup_static_loss | 110 | 0.3780 | 3.49 |
| question_type | CMR | same_count_recent | 110 | 0.3470 | 3.49 |
| question_type | CMR | same_count_static_loss | 110 | 0.3598 | 3.49 |
| question_type | CMR | same_count_transition_summary | 110 | 0.3758 | 3.44 |
| question_type | CMR | witness_visible_transition_upper | 110 | 0.4008 | 3.49 |
| question_type | CMR | probe_key_trigger | 110 | 0.4030 | 4.11 |
| question_type | CMR | probe_key_same_count | 110 | 0.3795 | 3.18 |
| question_type | CMR | all_certified_witnesses | 110 | 0.4106 | 4.99 |
| question_type | CMR | value_score_budget_0.8x | 110 | 0.2848 | 2.52 |
| question_type | CMR | same_count_value_score | 110 | 0.3545 | 3.49 |
| question_type | CMR | value_score_budget_1.2x | 110 | 0.3924 | 4.35 |
| question_type | CMR | same_count_random_seed20260730 | 110 | 0.3523 | 3.49 |
| question_type | CMR | same_count_random_seed20260731 | 110 | 0.3568 | 3.49 |
| question_type | CMR | same_count_random_seed20260732 | 110 | 0.3591 | 3.49 |
| question_type | CMR | same_count_random_seed20260733 | 110 | 0.3364 | 3.49 |
| question_type | CMR | same_count_random_seed20260734 | 110 | 0.3568 | 3.49 |
| question_type | CMR | fail_only_topup_random_seed20260730 | 110 | 0.3561 | 3.49 |
| question_type | CMR | fail_only_topup_random_seed20260731 | 110 | 0.3689 | 3.49 |
| question_type | CMR | fail_only_topup_random_seed20260732 | 110 | 0.3652 | 3.49 |
| question_type | CMR | fail_only_topup_random_seed20260733 | 110 | 0.3538 | 3.49 |
| question_type | CMR | fail_only_topup_random_seed20260734 | 110 | 0.3659 | 3.49 |
| question_type | DU | state_table_no_test | 122 | 0.0738 | 0.00 |
| question_type | DU | executable_safe_forget | 122 | 0.3443 | 3.38 |
| question_type | DU | exec_probe_key_trigger | 122 | 0.3197 | 3.00 |
| question_type | DU | exec_typed_route_trigger | 122 | 0.3156 | 2.93 |
| question_type | DU | executable_fail_only | 122 | 0.2131 | 1.78 |
| question_type | DU | fail_only_topup_recent | 122 | 0.3811 | 3.38 |
| question_type | DU | fail_only_topup_static_loss | 122 | 0.3525 | 3.38 |
| question_type | DU | same_count_recent | 122 | 0.3975 | 3.38 |
| question_type | DU | same_count_static_loss | 122 | 0.3361 | 3.38 |
| question_type | DU | same_count_transition_summary | 122 | 0.4057 | 3.36 |
| question_type | DU | witness_visible_transition_upper | 122 | 0.4262 | 3.38 |
| question_type | DU | probe_key_trigger | 122 | 0.4303 | 4.45 |
| question_type | DU | probe_key_same_count | 122 | 0.3975 | 3.23 |
| question_type | DU | all_certified_witnesses | 122 | 0.4631 | 4.99 |
| question_type | DU | value_score_budget_0.8x | 122 | 0.2664 | 2.45 |
| question_type | DU | same_count_value_score | 122 | 0.3648 | 3.38 |
| question_type | DU | value_score_budget_1.2x | 122 | 0.4303 | 4.24 |
| question_type | DU | same_count_random_seed20260730 | 122 | 0.3443 | 3.38 |
| question_type | DU | same_count_random_seed20260731 | 122 | 0.3402 | 3.38 |
| question_type | DU | same_count_random_seed20260732 | 122 | 0.3566 | 3.38 |
| question_type | DU | same_count_random_seed20260733 | 122 | 0.3402 | 3.38 |
| question_type | DU | same_count_random_seed20260734 | 122 | 0.3484 | 3.38 |
| question_type | DU | fail_only_topup_random_seed20260730 | 122 | 0.3484 | 3.38 |
| question_type | DU | fail_only_topup_random_seed20260731 | 122 | 0.3361 | 3.38 |
| question_type | DU | fail_only_topup_random_seed20260732 | 122 | 0.3361 | 3.38 |
| question_type | DU | fail_only_topup_random_seed20260733 | 122 | 0.3525 | 3.38 |
| question_type | DU | fail_only_topup_random_seed20260734 | 122 | 0.3525 | 3.38 |
| question_type | MC | state_table_no_test | 80 | 0.1187 | 0.00 |
| question_type | MC | executable_safe_forget | 80 | 0.5813 | 3.54 |
| question_type | MC | exec_probe_key_trigger | 80 | 0.5563 | 2.73 |
| question_type | MC | exec_typed_route_trigger | 80 | 0.5563 | 2.73 |
| question_type | MC | executable_fail_only | 80 | 0.4500 | 2.19 |
| question_type | MC | fail_only_topup_recent | 80 | 0.5750 | 3.54 |
| question_type | MC | fail_only_topup_static_loss | 80 | 0.5938 | 3.54 |
| question_type | MC | same_count_recent | 80 | 0.6062 | 3.54 |
| question_type | MC | same_count_static_loss | 80 | 0.5813 | 3.54 |
| question_type | MC | same_count_transition_summary | 80 | 0.6438 | 3.44 |
| question_type | MC | witness_visible_transition_upper | 80 | 0.7188 | 3.54 |
| question_type | MC | probe_key_trigger | 80 | 0.7000 | 3.92 |
| question_type | MC | probe_key_same_count | 80 | 0.6438 | 3.04 |
| question_type | MC | all_certified_witnesses | 80 | 0.7312 | 5.00 |
| question_type | MC | value_score_budget_0.8x | 80 | 0.4562 | 2.59 |
| question_type | MC | same_count_value_score | 80 | 0.5687 | 3.54 |
| question_type | MC | value_score_budget_1.2x | 80 | 0.6438 | 4.36 |
| question_type | MC | same_count_random_seed20260730 | 80 | 0.5312 | 3.54 |
| question_type | MC | same_count_random_seed20260731 | 80 | 0.5312 | 3.54 |
| question_type | MC | same_count_random_seed20260732 | 80 | 0.5750 | 3.54 |
| question_type | MC | same_count_random_seed20260733 | 80 | 0.5500 | 3.54 |
| question_type | MC | same_count_random_seed20260734 | 80 | 0.6000 | 3.54 |
| question_type | MC | fail_only_topup_random_seed20260730 | 80 | 0.5750 | 3.54 |
| question_type | MC | fail_only_topup_random_seed20260731 | 80 | 0.5563 | 3.54 |
| question_type | MC | fail_only_topup_random_seed20260732 | 80 | 0.5875 | 3.54 |
| question_type | MC | fail_only_topup_random_seed20260733 | 80 | 0.5625 | 3.54 |
| question_type | MC | fail_only_topup_random_seed20260734 | 80 | 0.6000 | 3.54 |
| question_type | TTL | state_table_no_test | 140 | 0.1140 | 0.00 |
| question_type | TTL | executable_safe_forget | 140 | 0.1880 | 3.50 |
| question_type | TTL | exec_probe_key_trigger | 140 | 0.1838 | 2.81 |
| question_type | TTL | exec_typed_route_trigger | 140 | 0.1838 | 2.79 |
| question_type | TTL | executable_fail_only | 140 | 0.1604 | 1.99 |
| question_type | TTL | fail_only_topup_recent | 140 | 0.1919 | 3.50 |
| question_type | TTL | fail_only_topup_static_loss | 140 | 0.1975 | 3.50 |
| question_type | TTL | same_count_recent | 140 | 0.1860 | 3.50 |
| question_type | TTL | same_count_static_loss | 140 | 0.2001 | 3.50 |
| question_type | TTL | same_count_transition_summary | 140 | 0.2108 | 3.38 |
| question_type | TTL | witness_visible_transition_upper | 140 | 0.2117 | 3.50 |
| question_type | TTL | probe_key_trigger | 140 | 0.2200 | 4.06 |
| question_type | TTL | probe_key_same_count | 140 | 0.2126 | 3.14 |
| question_type | TTL | all_certified_witnesses | 140 | 0.2218 | 5.00 |
| question_type | TTL | value_score_budget_0.8x | 140 | 0.1740 | 2.55 |
| question_type | TTL | same_count_value_score | 140 | 0.2035 | 3.50 |
| question_type | TTL | value_score_budget_1.2x | 140 | 0.2144 | 4.34 |
| question_type | TTL | same_count_random_seed20260730 | 140 | 0.1960 | 3.50 |
| question_type | TTL | same_count_random_seed20260731 | 140 | 0.2140 | 3.50 |
| question_type | TTL | same_count_random_seed20260732 | 140 | 0.1835 | 3.50 |
| question_type | TTL | same_count_random_seed20260733 | 140 | 0.1952 | 3.50 |
| question_type | TTL | same_count_random_seed20260734 | 140 | 0.1965 | 3.50 |
| question_type | TTL | fail_only_topup_random_seed20260730 | 140 | 0.1927 | 3.50 |
| question_type | TTL | fail_only_topup_random_seed20260731 | 140 | 0.2005 | 3.50 |
| question_type | TTL | fail_only_topup_random_seed20260732 | 140 | 0.1898 | 3.50 |
| question_type | TTL | fail_only_topup_random_seed20260733 | 140 | 0.2094 | 3.50 |
| question_type | TTL | fail_only_topup_random_seed20260734 | 140 | 0.1995 | 3.50 |

## Paired Bootstrap

| Split | Comparison | n | Delta Recall@5 | 95% CI |
| --- | --- | ---: | ---: | ---: |
| impacted_hard_update | executable_safe_forget - state_table_no_test | 452 | +0.2288 | [+0.2003, +0.2566] |
| impacted_hard_update | executable_safe_forget - executable_fail_only | 452 | +0.0876 | [+0.0677, +0.1091] |
| impacted_hard_update | exec_typed_route_trigger - state_table_no_test | 452 | +0.2135 | [+0.1852, +0.2407] |
| impacted_hard_update | exec_typed_route_trigger - same_count_recent | 452 | -0.0270 | [-0.0498, -0.0038] |
| impacted_hard_update | exec_typed_route_trigger - same_count_static_loss | 452 | -0.0135 | [-0.0381, +0.0111] |
| impacted_hard_update | exec_typed_route_trigger - same_count_transition_summary | 452 | -0.0506 | [-0.0715, -0.0299] |
| impacted_hard_update | exec_typed_route_trigger - witness_visible_transition_upper | 452 | -0.0757 | [-0.0983, -0.0533] |
| impacted_hard_update | exec_probe_key_trigger - state_table_no_test | 452 | +0.2146 | [+0.1861, +0.2422] |
| impacted_hard_update | exec_probe_key_trigger - same_count_static_loss | 452 | -0.0124 | [-0.0365, +0.0115] |
| impacted_hard_update | executable_safe_forget - same_count_transition_summary | 452 | -0.0353 | [-0.0554, -0.0157] |
| impacted_hard_update | all_certified_witnesses - executable_safe_forget | 452 | +0.0781 | [+0.0590, +0.0983] |
| impacted_hard_update | executable_safe_forget - value_score_budget_0.8x | 452 | +0.0690 | [+0.0436, +0.0946] |
| impacted_hard_update | executable_safe_forget - same_count_value_score | 452 | -0.0035 | [-0.0252, +0.0177] |
| impacted_hard_update | executable_safe_forget - value_score_budget_1.2x | 452 | -0.0471 | [-0.0684, -0.0264] |
| impacted_hard_update | executable_safe_forget - same_count_random_seed20260730 | 452 | +0.0115 | [-0.0119, +0.0344] |
| impacted_hard_update | executable_safe_forget - same_count_random_seed20260731 | 452 | +0.0059 | [-0.0211, +0.0335] |
| impacted_hard_update | executable_safe_forget - same_count_random_seed20260732 | 452 | +0.0027 | [-0.0197, +0.0256] |
| impacted_hard_update | executable_safe_forget - same_count_random_seed20260733 | 452 | +0.0134 | [-0.0080, +0.0351] |
| impacted_hard_update | executable_safe_forget - same_count_random_seed20260734 | 452 | -0.0030 | [-0.0252, +0.0195] |
| certified_sample_hard_update | executable_safe_forget - state_table_no_test | 1282 | +0.0712 | [+0.0588, +0.0836] |
| certified_sample_hard_update | executable_safe_forget - executable_fail_only | 1282 | +0.0281 | [+0.0203, +0.0359] |
| certified_sample_hard_update | exec_typed_route_trigger - state_table_no_test | 1282 | +0.0660 | [+0.0537, +0.0781] |
| certified_sample_hard_update | exec_typed_route_trigger - same_count_recent | 1282 | -0.0101 | [-0.0186, -0.0019] |
| certified_sample_hard_update | exec_typed_route_trigger - same_count_static_loss | 1282 | -0.0042 | [-0.0130, +0.0046] |
| certified_sample_hard_update | exec_typed_route_trigger - same_count_transition_summary | 1282 | -0.0174 | [-0.0252, -0.0100] |
| certified_sample_hard_update | exec_typed_route_trigger - witness_visible_transition_upper | 1282 | -0.0246 | [-0.0331, -0.0166] |
| certified_sample_hard_update | exec_probe_key_trigger - state_table_no_test | 1282 | +0.0664 | [+0.0540, +0.0785] |
| certified_sample_hard_update | exec_probe_key_trigger - same_count_static_loss | 1282 | -0.0038 | [-0.0125, +0.0049] |
| certified_sample_hard_update | executable_safe_forget - same_count_transition_summary | 1282 | -0.0122 | [-0.0197, -0.0053] |
| certified_sample_hard_update | all_certified_witnesses - executable_safe_forget | 1282 | +0.0245 | [+0.0172, +0.0321] |
| certified_sample_hard_update | executable_safe_forget - value_score_budget_0.8x | 1282 | +0.0232 | [+0.0138, +0.0327] |
| certified_sample_hard_update | executable_safe_forget - same_count_value_score | 1282 | -0.0006 | [-0.0083, +0.0069] |
| certified_sample_hard_update | executable_safe_forget - value_score_budget_1.2x | 1282 | -0.0145 | [-0.0223, -0.0071] |
| certified_sample_hard_update | executable_safe_forget - same_count_random_seed20260730 | 1282 | +0.0037 | [-0.0047, +0.0121] |
| certified_sample_hard_update | executable_safe_forget - same_count_random_seed20260731 | 1282 | +0.0020 | [-0.0079, +0.0119] |
| certified_sample_hard_update | executable_safe_forget - same_count_random_seed20260732 | 1282 | +0.0013 | [-0.0072, +0.0094] |
| certified_sample_hard_update | executable_safe_forget - same_count_random_seed20260733 | 1282 | +0.0041 | [-0.0038, +0.0121] |
| certified_sample_hard_update | executable_safe_forget - same_count_random_seed20260734 | 1282 | -0.0011 | [-0.0096, +0.0070] |

## Leakage Boundary

Query-time retrieval uses only sanitized probe keys and aggregate execution status. Raw witness text, old answer values, raw generated questions, and raw LLM answers remain in the offline audit artifact and are not used by the downstream gate.
