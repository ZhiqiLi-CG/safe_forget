# WorldMem Independent Second-Verifier Run

Model: `qwen36-27b`.
Rows: 2693 source, 2465 rejudgeable, 2465 rejudged.
Tri-state agreement: 0.9079; Cohen's kappa: 0.8319.
Witness preservation Jaccard: 0.8515 (258 preserved by second verifier).

## Status Counts

| Source | PASS | FAIL | UNCERTIFIED |
| --- | ---: | ---: | ---: |
| Original verifier | 1431 | 573 | 689 |
| Independent second verifier | 1610 | 439 | 644 |

## Retrieval With Second-Verifier Certificates

SafeForget impacted Recall@5: 0.3059.
Delta vs. state table: +0.1899 [+0.1631, +0.2175].
