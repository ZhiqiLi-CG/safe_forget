# WorldMem Raw-Image Downstream Replay

This offline replay rebuilds the WorldMem gate twice from the same cached raw-image validation rows: once with text-witness statuses and once with image-witness statuses. It copies only certificate identifiers and statuses, never witness text, branch answers, image paths, or route keys.

## Text Status Replay

Certified witnesses: 439; preserved witnesses: 384.

| Split | Policy | n | Recall@5 | Avg witnesses |
| --- | --- | ---: | ---: | ---: |
| impacted_hard_update | state_table_no_test | 452 | 0.1161 | 0.00 |
| impacted_hard_update | executable_fail_only | 452 | 0.2810 | 2.28 |
| impacted_hard_update | executable_safe_forget | 452 | 0.3971 | 4.37 |
| impacted_hard_update | all_certified_witnesses | 452 | 0.4230 | 5.00 |
| certified_sample_hard_update | state_table_no_test | 1282 | 0.2078 | 0.00 |
| certified_sample_hard_update | executable_fail_only | 1282 | 0.2594 | 2.20 |
| certified_sample_hard_update | executable_safe_forget | 1282 | 0.2960 | 4.35 |
| certified_sample_hard_update | all_certified_witnesses | 1282 | 0.3036 | 4.99 |

| Split | Comparison | n | Delta Recall@5 | 95% CI |
| --- | --- | ---: | ---: | ---: |
| impacted_hard_update | executable_safe_forget - state_table_no_test | 452 | +0.2810 | [+0.2525, +0.3105] |
| impacted_hard_update | executable_safe_forget - executable_fail_only | 452 | +0.1160 | [+0.0926, +0.1409] |
| impacted_hard_update | all_certified_witnesses - executable_safe_forget | 452 | +0.0260 | [+0.0155, +0.0378] |
| certified_sample_hard_update | executable_safe_forget - state_table_no_test | 1282 | +0.0881 | [+0.0745, +0.1014] |
| certified_sample_hard_update | executable_safe_forget - executable_fail_only | 1282 | +0.0366 | [+0.0272, +0.0462] |
| certified_sample_hard_update | all_certified_witnesses - executable_safe_forget | 1282 | +0.0076 | [+0.0035, +0.0120] |

## Image Status Replay

Certified witnesses: 439; preserved witnesses: 383.

| Split | Policy | n | Recall@5 | Avg witnesses |
| --- | --- | ---: | ---: | ---: |
| impacted_hard_update | state_table_no_test | 452 | 0.1161 | 0.00 |
| impacted_hard_update | executable_fail_only | 452 | 0.3117 | 3.05 |
| impacted_hard_update | executable_safe_forget | 452 | 0.3896 | 4.38 |
| impacted_hard_update | all_certified_witnesses | 452 | 0.4230 | 5.00 |
| certified_sample_hard_update | state_table_no_test | 1282 | 0.2078 | 0.00 |
| certified_sample_hard_update | executable_fail_only | 1282 | 0.2681 | 3.00 |
| certified_sample_hard_update | executable_safe_forget | 1282 | 0.2937 | 4.35 |
| certified_sample_hard_update | all_certified_witnesses | 1282 | 0.3036 | 4.99 |

| Split | Comparison | n | Delta Recall@5 | 95% CI |
| --- | --- | ---: | ---: | ---: |
| impacted_hard_update | executable_safe_forget - state_table_no_test | 452 | +0.2735 | [+0.2442, +0.3024] |
| impacted_hard_update | executable_safe_forget - executable_fail_only | 452 | +0.0779 | [+0.0577, +0.0985] |
| impacted_hard_update | all_certified_witnesses - executable_safe_forget | 452 | +0.0334 | [+0.0208, +0.0468] |
| certified_sample_hard_update | executable_safe_forget - state_table_no_test | 1282 | +0.0859 | [+0.0725, +0.0992] |
| certified_sample_hard_update | executable_safe_forget - executable_fail_only | 1282 | +0.0257 | [+0.0180, +0.0336] |
| certified_sample_hard_update | all_certified_witnesses - executable_safe_forget | 1282 | +0.0098 | [+0.0052, +0.0150] |

## Image vs. Text Status Replay

| Policy | Split | n | Image - Text Delta Recall@5 | 95% CI |
| --- | --- | ---: | ---: | ---: |
| state_table_no_test | impacted_hard_update | 452 | +0.0000 | [+0.0000, +0.0000] |
| state_table_no_test | certified_sample_hard_update | 1282 | +0.0000 | [+0.0000, +0.0000] |
| executable_fail_only | impacted_hard_update | 452 | +0.0307 | [+0.0045, +0.0567] |
| executable_fail_only | certified_sample_hard_update | 1282 | +0.0087 | [-0.0009, +0.0186] |
| executable_safe_forget | impacted_hard_update | 452 | -0.0074 | [-0.0196, +0.0044] |
| executable_safe_forget | certified_sample_hard_update | 1282 | -0.0022 | [-0.0069, +0.0021] |
| all_certified_witnesses | impacted_hard_update | 452 | +0.0000 | [+0.0000, +0.0000] |
| all_certified_witnesses | certified_sample_hard_update | 1282 | +0.0000 | [+0.0000, +0.0000] |
