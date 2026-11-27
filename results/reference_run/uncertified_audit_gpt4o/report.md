# WorldMem UNCERTIFIED Semantic Audit

This model-based audit checks whether sampled UNCERTIFIED retention decisions are semantically defensible. It is not an expert reference set; it is an independent rubric-based robustness audit over cached certificate rows.

## Summary

- Selected rows: 255
- Model-judged rows: 166
- Protocol-boundary rows: 89
- Semantic-risk majority rate: 0.8313
- Fleiss kappa over model votes: -0.2709

## Majority Labels

| Label | Rows |
| --- | ---: |
| PROBE_OR_CONTEXT_BAD | 28 |
| PROTOCOL_BOUNDARY | 89 |
| SEMANTIC_RISK | 138 |

## Reason Breakdown

| Reason | Selected | Majority labels |
| --- | ---: | --- |
| malformed_or_no_valid_probe | 22 | PROTOCOL_BOUNDARY:22 |
| other_valid_uncertified | 1 | PROBE_OR_CONTEXT_BAD:1 |
| unanswerable_witness | 165 | PROBE_OR_CONTEXT_BAD:27, SEMANTIC_RISK:138 |
| unsafe_key | 67 | PROTOCOL_BOUNDARY:67 |
