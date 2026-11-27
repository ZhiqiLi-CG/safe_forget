# SafeForget Budget-Matched Controls

This offline analysis reuses executable-gate retrieval traces. Random controls are averaged per question across the cached same-count random seeds; cluster intervals resample WorldMem samples.

| Policy | n | Recall@5 | Avg witnesses |
| --- | ---: | ---: | ---: |
| state_table_no_test | 452 | 0.1161 | 0.0000 |
| executable_safe_forget | 452 | 0.3449 | 3.4712 |
| executable_fail_only | 452 | 0.2573 | 1.9779 |
| fail_only_topup_random_mean | 452 | 0.3447 | 3.4712 |
| fail_only_topup_recent | 452 | 0.3528 | 3.4712 |
| fail_only_topup_static_loss | 452 | 0.3534 | 3.4712 |
| same_count_random_mean | 452 | 0.3388 | 3.4712 |
| same_count_recent | 452 | 0.3566 | 3.4712 |
| same_count_static_loss | 452 | 0.3431 | 3.4712 |
| value_score_budget_080 | 452 | 0.2759 | 2.5221 |
| same_count_value_score | 452 | 0.3484 | 3.4712 |
| value_score_budget_120 | 452 | 0.3920 | 4.3186 |
| same_count_transition_summary | 452 | 0.3802 | 3.3982 |
| exec_typed_route_trigger | 452 | 0.3296 | 2.8119 |

## Future-Needed Witness Deletion

This witness-level analysis uses downstream gold evidence only after policy construction. Unsafe deletion means a policy failed to retain a certified witness that later appears in at least one impacted question's gold evidence.

| Policy | Samples | Candidate witnesses | Future-needed witnesses | Unsafe deletion rate | Future-needed retention | Candidate deletion rate | Unneeded deletion rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| state_table_no_test | 86 | 429.0 | 272.0 | 1.000 | 0.000 | 1.000 | 1.000 |
| executable_fail_only | 86 | 429.0 | 272.0 | 0.588 | 0.412 | 0.613 | 0.656 |
| executable_safe_forget | 86 | 429.0 | 272.0 | 0.327 | 0.673 | 0.317 | 0.299 |
| fail_only_topup_random_mean | 86 | 429.0 | 272.0 | 0.303 | 0.697 | 0.317 | 0.341 |
| fail_only_topup_recent | 86 | 429.0 | 272.0 | 0.305 | 0.695 | 0.317 | 0.338 |
| fail_only_topup_static_loss | 86 | 429.0 | 272.0 | 0.287 | 0.713 | 0.317 | 0.369 |
| same_count_random_mean | 86 | 429.0 | 272.0 | 0.317 | 0.683 | 0.317 | 0.317 |
| same_count_recent | 86 | 429.0 | 272.0 | 0.298 | 0.702 | 0.317 | 0.350 |
| same_count_static_loss | 86 | 429.0 | 272.0 | 0.316 | 0.684 | 0.317 | 0.318 |
| value_score_budget_080 | 86 | 429.0 | 272.0 | 0.493 | 0.507 | 0.506 | 0.529 |
| same_count_value_score | 86 | 429.0 | 272.0 | 0.287 | 0.713 | 0.317 | 0.369 |
| value_score_budget_120 | 86 | 429.0 | 272.0 | 0.118 | 0.882 | 0.147 | 0.197 |
| all_certified_witnesses | 86 | 429.0 | 272.0 | 0.000 | 1.000 | 0.000 | 0.000 |


## Witness-Level Selection Precision

Precision is the fraction of retained candidate witnesses that later appear in impacted-question gold evidence. Jaccard is computed against the SafeForget retained set at the same sample level.

| Policy | Retained | Future-needed retained | Precision | Future-needed recall | Jaccard vs SafeForget |
| --- | ---: | ---: | ---: | ---: | ---: |
| executable_fail_only | 166.0 | 112.0 | 0.675 | 0.412 | 0.567 |
| executable_safe_forget | 293.0 | 183.0 | 0.625 | 0.673 | 1.000 |
| fail_only_topup_random_mean | 293.0 | 189.6 | 0.647 | 0.697 | 0.724 |
| fail_only_topup_recent | 293.0 | 189.0 | 0.645 | 0.695 | 0.776 |
| fail_only_topup_static_loss | 293.0 | 194.0 | 0.662 | 0.713 | 0.770 |
| same_count_random_mean | 293.0 | 185.8 | 0.634 | 0.683 | 0.594 |
| same_count_recent | 293.0 | 191.0 | 0.652 | 0.702 | 0.619 |
| same_count_static_loss | 293.0 | 186.0 | 0.635 | 0.684 | 0.610 |
| value_score_budget_080 | 212.0 | 138.0 | 0.651 | 0.507 | 0.507 |
| same_count_value_score | 293.0 | 194.0 | 0.662 | 0.713 | 0.665 |
| value_score_budget_120 | 366.0 | 240.0 | 0.656 | 0.882 | 0.698 |
| all_certified_witnesses | 429.0 | 272.0 | 0.634 | 1.000 | 0.683 |
| safe_budget_random_simulation (1000 draws) | 293.0 | 187.1 | 0.639 [0.618, 0.662] | 0.688 | 0.600 [0.571, 0.632] |

## SafeForget vs. Score-Only Difference Sets

Each row compares witnesses kept only by SafeForget against witnesses kept only by the score-only policy. Precision is the fraction of that difference set that later appears in impacted-question gold evidence.

| Pair | Safe-only | Safe-only precision | Score-only | Score-only precision | Shared | Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| executable_safe_forget vs same_count_value_score | 59.0 | 0.559 | 59.0 | 0.746 | 234.0 | 0.665 |
| executable_safe_forget vs value_score_budget_080 | 123.0 | 0.634 | 42.0 | 0.786 | 170.0 | 0.507 |
| executable_safe_forget vs value_score_budget_120 | 22.0 | 0.500 | 95.0 | 0.716 | 271.0 | 0.698 |
| executable_safe_forget vs same_count_recent | 69.0 | 0.623 | 69.0 | 0.739 | 224.0 | 0.619 |

| Comparison | Question delta | Question 95% CI | Sample-cluster 95% CI |
| --- | ---: | ---: | ---: |
| executable_safe_forget - state_table_no_test | +0.2288 | [+0.2003, +0.2566] | [+0.1936, +0.2632] |
| executable_safe_forget - executable_fail_only | +0.0876 | [+0.0677, +0.1091] | [+0.0623, +0.1156] |
| executable_safe_forget - fail_only_topup_random_mean | +0.0002 | [-0.0141, +0.0152] | [-0.0150, +0.0157] |
| executable_safe_forget - fail_only_topup_recent | -0.0079 | [-0.0242, +0.0081] | [-0.0213, +0.0057] |
| executable_safe_forget - fail_only_topup_static_loss | -0.0085 | [-0.0256, +0.0085] | [-0.0250, +0.0076] |
| executable_safe_forget - same_count_random_mean | +0.0061 | [-0.0123, +0.0238] | [-0.0126, +0.0246] |
| executable_safe_forget - same_count_recent | -0.0117 | [-0.0337, +0.0098] | [-0.0316, +0.0082] |
| executable_safe_forget - same_count_static_loss | +0.0018 | [-0.0219, +0.0252] | [-0.0214, +0.0245] |
| executable_safe_forget - value_score_budget_080 | +0.0690 | [+0.0436, +0.0946] | [+0.0430, +0.0949] |
| executable_safe_forget - same_count_value_score | -0.0035 | [-0.0252, +0.0177] | [-0.0249, +0.0192] |
| executable_safe_forget - value_score_budget_120 | -0.0471 | [-0.0684, -0.0264] | [-0.0700, -0.0241] |
| executable_safe_forget - same_count_transition_summary | -0.0353 | [-0.0554, -0.0157] | [-0.0567, -0.0140] |
| executable_safe_forget - exec_typed_route_trigger | +0.0153 | [+0.0074, +0.0242] | [+0.0076, +0.0244] |
| exec_typed_route_trigger - state_table_no_test | +0.2135 | [+0.1852, +0.2407] | [+0.1790, +0.2472] |
