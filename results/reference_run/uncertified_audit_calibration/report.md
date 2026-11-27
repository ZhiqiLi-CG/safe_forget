# GPT Audit Synthetic Calibration

Synthetic cases calibrate the model-based UNCERTIFIED auditor on known probe/context-bad and semantic-risk examples. They are sanity checks for the auditor, not WorldMem reference annotations.

- Models: gpt-4o-2024-11-20, gpt-5.4-mini-2026-03-17
- Gold rows: 60
- Cross-model label accuracy: 0.8333
- compressed_gap accuracy: 0.8167
- probe_valid accuracy: 0.9500
- witness_supported accuracy: 0.6667
