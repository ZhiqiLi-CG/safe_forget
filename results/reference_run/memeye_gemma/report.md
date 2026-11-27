# MemEye MCQ Answer-Level Evaluation

Scenes: 8; questions: 371; model: `gemma-4-31b-it`.

## Policy Metrics

| Policy | Predictions | Questions | Accuracy | Parse Rate | Clue Recall@5 | Avg Latency ms | Avg Context Chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text_only | 1484 | 371 | 0.3585 | 1.0000 | 0.3151 | 62.2 | 1648.7 |
| caption_only | 1484 | 371 | 0.4016 | 1.0000 | 0.4895 | 63.2 | 1815.1 |
| caption_augmented | 1484 | 371 | 0.4205 | 1.0000 | 0.4583 | 60.1 | 1714.7 |
| channel_rrf | 1484 | 371 | 0.3962 | 1.0000 | 0.5194 | 61.3 | 1767.1 |

## Paired Accuracy Deltas

| Comparison | n | Delta Accuracy | 95% CI |
| --- | ---: | ---: | ---: |
| channel_rrf - caption_only accuracy | 371 | -0.0054 | [-0.0350, +0.0229] |
| channel_rrf - text_only accuracy | 371 | +0.0377 | [+0.0007, +0.0721] |
| channel_rrf - caption_augmented accuracy | 371 | -0.0243 | [-0.0512, +0.0020] |
| caption_augmented - caption_only accuracy | 371 | +0.0189 | [-0.0148, +0.0526] |
| caption_only - text_only accuracy | 371 | +0.0431 | [+0.0020, +0.0863] |
