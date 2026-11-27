# WorldMem UNCERTIFIED Semantic Audit

This model-based audit checks whether sampled UNCERTIFIED retention decisions are semantically defensible. It is not an expert reference set; it is an independent rubric-based robustness audit over cached certificate rows.

## Summary

- Selected rows: 255
- Model-judged rows: 166
- Protocol-boundary rows: 89
- Semantic-risk majority rate: 0.6747
- Fleiss kappa over model votes: 0.2922

## Majority Labels

| Label | Rows |
| --- | ---: |
| PROBE_OR_CONTEXT_BAD | 54 |
| PROTOCOL_BOUNDARY | 89 |
| SEMANTIC_RISK | 112 |

## Reason Breakdown

| Reason | Selected | Majority labels |
| --- | ---: | --- |
| malformed_or_no_valid_probe | 22 | PROTOCOL_BOUNDARY:22 |
| other_valid_uncertified | 1 | PROBE_OR_CONTEXT_BAD:1 |
| unanswerable_witness | 165 | PROBE_OR_CONTEXT_BAD:53, SEMANTIC_RISK:112 |
| unsafe_key | 67 | PROTOCOL_BOUNDARY:67 |
