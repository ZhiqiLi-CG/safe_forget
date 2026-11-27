# MemEye Clue-Retrieval Diagnostic

Scenes: 8; rounds: 848; human-annotated MCQ questions with clues: 371.

## Policy Metrics

| Policy | n | hit@k | recall@k | precision@k | mrr | avg candidates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| text_only | 371 | 0.5094 | 0.3151 | 0.1364 | 0.3641 | 126.5 |
| caption_only | 371 | 0.6765 | 0.4895 | 0.2194 | 0.4458 | 126.5 |
| caption_augmented | 371 | 0.6712 | 0.4583 | 0.1941 | 0.4695 | 126.5 |
| channel_rrf | 371 | 0.7332 | 0.5194 | 0.2253 | 0.5039 | 126.5 |
| recent_rounds | 371 | 0.1375 | 0.0662 | 0.0410 | 0.0507 | 126.5 |

## Paired Recall Deltas

| Comparison | Delta | 95% CI |
| --- | ---: | ---: |
| caption_augmented - text_only recall@k | +0.1432 | [+0.1053, +0.1813] |
| caption_augmented - caption_only recall@k | -0.0312 | [-0.0709, +0.0059] |
| caption_augmented - recent_rounds recall@k | +0.3921 | [+0.3452, +0.4394] |
| caption_only - text_only recall@k | +0.1743 | [+0.1231, +0.2264] |
| channel_rrf - caption_only recall@k | +0.0300 | [+0.0010, +0.0592] |
| channel_rrf - caption_augmented recall@k | +0.0611 | [+0.0382, +0.0859] |
| channel_rrf - text_only recall@k | +0.2043 | [+0.1632, +0.2467] |
| channel_rrf - recent_rounds recall@k | +0.4532 | [+0.4065, +0.5007] |

## Tag Slices

| Policy | Tag | n | hit@k | recall@k | mrr |
| --- | ---: | ---: | ---: | ---: | ---: |
| text_only | X1 | 48 | 0.4792 | 0.1455 | 0.3007 |
| text_only | X2 | 48 | 0.2500 | 0.1304 | 0.1667 |
| text_only | X3 | 142 | 0.4930 | 0.4096 | 0.3863 |
| text_only | X4 | 133 | 0.6316 | 0.3421 | 0.4345 |
| text_only | Y1 | 119 | 0.4958 | 0.4706 | 0.3941 |
| text_only | Y2 | 204 | 0.5343 | 0.2597 | 0.3813 |
| text_only | Y3 | 48 | 0.4375 | 0.1653 | 0.2163 |
| caption_only | X1 | 48 | 0.7292 | 0.4878 | 0.6302 |
| caption_only | X2 | 48 | 0.6875 | 0.4509 | 0.4635 |
| caption_only | X3 | 142 | 0.7042 | 0.6053 | 0.4671 |
| caption_only | X4 | 133 | 0.6241 | 0.3803 | 0.3500 |
| caption_only | Y1 | 119 | 0.7395 | 0.6933 | 0.4752 |
| caption_only | Y2 | 204 | 0.6275 | 0.3759 | 0.4225 |
| caption_only | Y3 | 48 | 0.7292 | 0.4667 | 0.4719 |
| caption_augmented | X1 | 48 | 0.5833 | 0.2799 | 0.3854 |
| caption_augmented | X2 | 48 | 0.6875 | 0.4335 | 0.4392 |
| caption_augmented | X3 | 142 | 0.6761 | 0.5816 | 0.5440 |
| caption_augmented | X4 | 133 | 0.6917 | 0.4000 | 0.4313 |
| caption_augmented | Y1 | 119 | 0.7143 | 0.6807 | 0.5612 |
| caption_augmented | Y2 | 204 | 0.6716 | 0.3595 | 0.4392 |
| caption_augmented | Y3 | 48 | 0.5625 | 0.3267 | 0.3712 |
| channel_rrf | X1 | 48 | 0.6875 | 0.4253 | 0.5580 |
| channel_rrf | X2 | 48 | 0.7292 | 0.4634 | 0.4875 |
| channel_rrf | X3 | 142 | 0.7465 | 0.6614 | 0.5165 |
| channel_rrf | X4 | 133 | 0.7368 | 0.4221 | 0.4767 |
| channel_rrf | Y1 | 119 | 0.7899 | 0.7563 | 0.5616 |
| channel_rrf | Y2 | 204 | 0.7255 | 0.4129 | 0.4846 |
| channel_rrf | Y3 | 48 | 0.6250 | 0.3851 | 0.4424 |

## Scope

This diagnostic tests clue retrieval from MemEye annotations. It does not run a VLM, solve MCQs, or evaluate final answer accuracy.
