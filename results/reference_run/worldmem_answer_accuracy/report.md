# WorldMem Answer E2E Evaluation

Split: `impacted_hard_update`; answerer: `gemma-4-31b-it`; judge: `qwen36-27b`.

## Policy Metrics

| Policy | n | Accuracy | Judge parse | Retrieval R@5 | Active witnesses |
| --- | ---: | ---: | ---: | ---: | ---: |
| all_certified_witnesses | 452 | 0.1504 | 1.0000 | 0.4230 | 5.00 |
| exec_typed_route_trigger | 452 | 0.1173 | 1.0000 | 0.3296 | 2.81 |
| executable_fail_only | 452 | 0.1018 | 1.0000 | 0.2573 | 1.98 |
| executable_safe_forget | 452 | 0.1261 | 1.0000 | 0.3449 | 3.47 |
| state_table_no_test | 452 | 0.0708 | 1.0000 | 0.1161 | 0.00 |

## Paired Accuracy Deltas

| Comparison | n | Delta Accuracy | 95% CI |
| --- | ---: | ---: | ---: |
| executable_safe_forget - state_table_no_test | 452 | +0.0553 | [+0.0288, +0.0841] |
| executable_safe_forget - executable_fail_only | 452 | +0.0243 | [+0.0044, +0.0442] |
| exec_typed_route_trigger - state_table_no_test | 452 | +0.0465 | [+0.0199, +0.0752] |
| exec_typed_route_trigger - executable_fail_only | 452 | +0.0155 | [-0.0022, +0.0354] |
