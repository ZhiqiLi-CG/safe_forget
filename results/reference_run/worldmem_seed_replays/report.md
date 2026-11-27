# WorldMem Probe-Seed Robustness

Seeds: 20260730, 20260731, 20260732.

## Delta Summary

| Comparison | Mean delta | Std | Min | Max | Positive seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| executable_safe_forget - state_table_no_test | +0.2251 | 0.0013 | +0.2240 | +0.2266 | 3/3 |
| executable_safe_forget - executable_fail_only | +0.0891 | 0.0013 | +0.0876 | +0.0899 | 3/3 |
| exec_typed_route_trigger - state_table_no_test | +0.2059 | 0.0037 | +0.2034 | +0.2102 | 3/3 |

## Policy Summary

| Policy | Mean Recall@5 | Std | Mean active witnesses |
| --- | ---: | ---: | ---: |
| state_table_no_test | 0.1161 | 0.0000 | 0.0000 |
| executable_fail_only | 0.2521 | 0.0026 | 1.9004 |
| executable_safe_forget | 0.3412 | 0.0013 | 3.4248 |
| exec_typed_route_trigger | 0.3220 | 0.0037 | 2.7058 |
| all_certified_witnesses | 0.4230 | 0.0000 | 4.9956 |
