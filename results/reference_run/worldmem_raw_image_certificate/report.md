# WorldMem Raw-Image Validation

Rows evaluated: 2634.
Status agreement: 0.6602 (95% Wilson CI [0.6419, 0.6781]).
Preservation agreement: 0.8189 (95% Wilson CI [0.8037, 0.8331]).
Certificate-level preservation agreement: 0.8793 over 439 witnesses.
Text witness support rate: 0.5866.
Raw-image witness support rate: 0.6815.

## Status Confusion

Rows are text-witness Qwen3-VL statuses; columns are raw-image Qwen3-VL statuses.

| Text \ image | PASS | FAIL | UNCERTIFIED |
| --- | ---: | ---: | ---: |
| PASS | 624 | 231 | 10 |
| FAIL | 162 | 399 | 116 |
| UNCERTIFIED | 74 | 302 | 716 |

## Family Slices

| Family | n | Preserve agreement | Status agreement |
| --- | ---: | ---: | ---: |
| agent/embodied/eb_alfred_complex_instruction | 420 | 0.8167 | 0.5905 |
| agent/embodied/eb_nav_complex_instruction | 510 | 0.8059 | 0.6961 |
| agent/embodied/eb_nav_long_horizon | 540 | 0.8185 | 0.6963 |
| agent/gui/webarena_lite | 1164 | 0.8256 | 0.6529 |
