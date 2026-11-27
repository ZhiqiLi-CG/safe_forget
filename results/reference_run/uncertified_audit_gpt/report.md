# WorldMem GPT-Family High-Confidence UNCERTIFIED Audit

GPT-family decisions are derived from structured subquestions, collapsed within model across prompt variants, then intersected across GPT-4o and GPT-5.4-mini. This is a model-based audit, not an expert reference set.

## Summary

- Models: gpt-4o-2024-11-20, gpt-5.4-mini-2026-03-17
- Rows: 255
- Cross-model agreement rows: 209 (0.8196)
- High-confidence semantic-risk rows: 109
- High-confidence probe/context-bad rows: 11
- High-confidence semantic-risk rate: 0.9083
- Model-judged Cohen kappa: 0.1596
- Binary subjudgment Cohen kappa: 0.7860
- Synthetic calibration accuracy: 0.8333 over 60 rows

## Policy: semantic_only

- Recall@5: 0.3091
- Active witnesses: 2.7743
- Delta vs fail-only: +0.0518

## Policy: semantic_plus_unresolved

- Recall@5: 0.3184
- Active witnesses: 3.1018
- Delta vs fail-only: +0.0611

## Semantic-label Noise Sensitivity

- 10% demotion noise: mean Recall@5 0.3038, mean delta vs fail-only +0.0466 (min +0.0450)
- 20% demotion noise: mean Recall@5 0.2965, mean delta vs fail-only +0.0392 (min +0.0352)
- 30% demotion noise: mean Recall@5 0.2917, mean delta vs fail-only +0.0344 (min +0.0277)
