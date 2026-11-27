# WorldMem UNCERTIFIED Reason Ablation

This offline ablation reuses cached certificate traces. For each reason, FAIL rows are kept, UNCERTIFIED rows of that reason are kept, and all other UNCERTIFIED rows are demoted to PASS before rebuilding the retrieval gate.

## Inventory

| Reason | UNCERTIFIED rows | UNCERTIFIED-only witnesses |
| --- | ---: | ---: |
| malformed_or_no_valid_probe | 59 | 0 |
| other_valid_uncertified | 3 | 1 |
| unanswerable_witness | 458 | 98 |
| unsafe_key | 169 | 7 |

## Impacted Hard-Update Results

| Reason kept | Recall@5 | Avg witnesses | Delta vs FAIL-retain | 95% CI |
| --- | ---: | ---: | ---: | ---: |
| unanswerable_witness | 0.3250 | 3.16 | +0.0677 | [+0.0497, +0.0875] |
| unsafe_key | 0.2807 | 2.31 | +0.0234 | [+0.0138, +0.0339] |
| malformed_or_no_valid_probe | 0.2713 | 2.20 | +0.0140 | [+0.0063, +0.0229] |
| other_valid_uncertified | 0.2573 | 1.99 | +0.0000 | [+0.0000, +0.0000] |
