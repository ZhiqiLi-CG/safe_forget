# Experiments

`scripts/run_all.sh` runs every experiment of the paper with the arguments listed here and writes one directory per
experiment under the output directory `$OUT`. Each experiment is one command of `python -m safeforget`; add `--help`
to a command for its options. Paths use `$SF_DATA` (datasets, see `scripts/env.sh`) and `$OUT`.

## Data

- WorldMemArena: `$SF_DATA/WorldMemArena_json`, 461 sample files, 15,595 referenced images.
- MemEye: `$SF_DATA/MemEye/data/dialog` and `data/image`; the 8 closed-form scenes with 371 questions.
- Sample manifests (`safeforget manifests`, written to `$OUT/manifests`):
  - `interactive_transition_manifest.json`, the manifest used by all WorldMemArena experiments: all samples of the
    four interactive-transition families (`eb_nav_complex_instruction`, `eb_alfred_complex_instruction`,
    `webarena_lite`, `eb_nav_long_horizon`), 88 samples.
  - `broad_grouped_manifest.json`: 120 evenly spaced samples over all families.

## Models

| Role | Model | Endpoint |
| --- | --- | --- |
| Probe generator, executor, WorldMemArena answerer, MemEye answerer, audit of UNCERTIFIED rows | `gemma-4-31b-it` | `:8002` |
| Value score, second verifier, answer judge, audit of UNCERTIFIED rows, route-leak attacker | `qwen36-27b`, thinking mode off | `:8000` |
| Executor on the original images | `qwen3-vl-2b-instruct` | `:8012` |
| Audit of UNCERTIFIED rows, audit calibration, route-leak attacker | `gpt-4o-2024-11-20`, `gpt-5.4-mini-2026-03-17` | OpenAI API |

Temperature 0 everywhere except the best-of-5 route-leak attacks (temperature 0.7, 5 attempts). No decoding seed is
set, so two runs can differ slightly.

## Steps

An experiment writes `traces.jsonl` (per-example rows), `metrics.json` and `report.md` into its directory.

| Step of `run_all.sh` | Command | Output directory | Needs |
| --- | --- | --- | --- |
| `manifests` | `safeforget manifests` | `manifests` | data |
| `cert` | `safeforget certify` | `worldmem_certificate` | Gemma |
| `value_score` | `safeforget value-score` | `worldmem_value_score` | Qwen |
| `gate` | `safeforget gate` | `worldmem_gate` | offline |
| `budget_controls` | `safeforget budget-controls` | `worldmem_budget_controls` | offline |
| `probe_budget` | `safeforget probe-budget` | `worldmem_probe_budget` | offline |
| `metamorphic` | `safeforget metamorphic` | `verifier_metamorphic_checks` | offline |
| `answer_accuracy` | `safeforget answer-accuracy` | `worldmem_answer_accuracy` | Gemma, Qwen |
| `seed_replays` | `safeforget seed-replays` | `worldmem_seed_replays` | offline |
| `second_verifier` | `safeforget second-verifier` | `worldmem_second_verifier` | Qwen |
| `raw_image` | `safeforget raw-image` | `worldmem_raw_image_certificate` | Qwen3-VL |
| `raw_image_replay` | `safeforget raw-image-replay` | `worldmem_raw_image_replay` | offline |
| `uncertified_audit_{qwen,gemma,gpt4o,gpt54mini}` | `safeforget uncertified-audit` | `uncertified_audit_*` | Qwen / Gemma / OpenAI |
| `audit_committee` | `safeforget audit-committee` | `uncertified_audit_committee` | offline (after the four audits) |
| `audit_calibration` | `safeforget audit-calibration` | `uncertified_audit_calibration` | OpenAI |
| `audit_gpt` | `safeforget audit-gpt` | `uncertified_audit_gpt` | offline (after the GPT audits) |
| `route_leak_{qwen,gpt4o,gpt4o_bestof5,gpt54mini,gpt54mini_bestof5}` | `safeforget route-leak` | `route_leak_*` | Qwen / OpenAI |
| `route_leak_qwen_positive` | `safeforget route-leak` | `route_leak_qwen_positive_control` | Qwen |
| `uncertified_reason_ablation` | `safeforget reason-ablation` | `uncertified_reason_ablation` | offline |
| `memeye_clue_recall` | `safeforget memeye-clue-recall` | `memeye_clue_recall` | offline |
| `memeye_answers` | `safeforget memeye` | `memeye_gemma` | Gemma |
| `summary` | `safeforget summarize` | `summary` | offline |
| `compare` | `safeforget compare` | printed, `_logs/compare.log` | offline |

"Offline" steps replay stored rows of earlier steps and call no model. The OpenAI steps run only when the key file
`SF_OPENAI_KEY_FILE` exists.

### Certificate and gate

The certificate run uses the interactive-transition manifest with `--selection sample_grouped --limit-samples 120
--pairs-per-sample 5 --limit-updates -1 --max-probes 2 --probe-seeds 20260730 20260731 20260732`, Gemma as generator
and executor. It writes one row per probe to `traces.jsonl`: the sanitized question, the route, both branch answers
and the status `PASS`, `FAIL` or `UNCERTIFIED`. The gate replays these rows with random seeds 20260730 to 20260734
and 5,000 paired-bootstrap resamples; the budget controls add 1,000 random draws; the probe-budget replay uses the
first 1, 2 and 3 probes per witness and all probes.

### Policies

Policy names as they appear in `metrics.json`:

| Name in the paper | Policy key |
| --- | --- |
| Compressed state | `state_table_no_test` |
| FAIL-retain | `executable_fail_only` |
| SafeForget | `executable_safe_forget` |
| SafeForget with routing | `exec_typed_route_trigger` |
| Keep-all | `all_certified_witnesses` |
| Matched budget: random, recent, static loss | `same_count_random_seed<seed>`, `same_count_recent`, `same_count_static_loss` |
| Matched budget: value score at 0.8x, 1x, 1.2x | `value_score_budget_080`, `same_count_value_score`, `value_score_budget_120` |
| FAIL-retain top-ups | `fail_only_topup_random_seed<seed>`, `fail_only_topup_recent`, `fail_only_topup_static_loss` |
| Query-conditioned references | `same_count_transition_summary`, `same_count_transition_verifier`, `probe_key_trigger`, `probe_key_same_count`, `exec_probe_key_trigger` |

A top-up keeps the FAIL-retain witness set and fills it to the per-sample witness count of SafeForget; the
same-count policies spend that budget over all candidate witnesses of the sample.

Question splits: `hard_update` (update question types), `certified_sample_hard_update` (hard-update questions of the
samples that have a certificate), `impacted_hard_update` (gold evidence contains a candidate witness).

### Replay on the original images

The certificate uses the witness text exported by the benchmark. `safeforget raw-image` executes the probes of all
439 candidate witnesses against the original images with Qwen3-VL (`--limit 439 --selection-mode
complete_witnesses --max-tokens 64`); `safeforget raw-image-replay` rebuilds the gate from the row statuses. It
copies only sample, update, witness and probe identifiers and the selected status field.

### Route-leak attack and Qwen thinking mode

`safeforget route-leak` allows 32 completion tokens and sends no thinking switch. The Qwen server must therefore run
with thinking mode off (`--default-chat-template-kwargs '{"enable_thinking": false}'`, set by
`scripts/serve_models.sh`). With thinking on, the token budget is used up before any answer is produced, and the
positive control (a route that deliberately contains the answer) recovers 0 of 200 targets instead of 200 of 200.
The other Qwen steps send `enable_thinking=false` with each request. `run_all.sh` checks the server before the two
Qwen route-leak steps.

### Metamorphic checks

`safeforget metamorphic` is deterministic. It tests contradiction injection, identical answers, answer swaps,
witness removal, unanswerable probes and leakage injection; a leaked term in the stored text must force
`UNCERTIFIED`.

### MemEye

`safeforget memeye-clue-recall` scores clue retrieval of five retrieval policies (text-only, caption-only,
caption-augmented, channel-RRF, recent rounds) against the annotated clue rounds, scene by scene; it calls no model.
`safeforget memeye` gives the retrieved context of the first four policies to the same Gemma answerer under the same
option protocol, over all four option orders per question.

## Summary files

`safeforget summarize` reads the `metrics.json` files and writes into `$OUT/summary`:

- `paper_numbers.tex`: every number as a LaTeX macro (`\newcommand{\WMCoverageCandidateWitnesses}{439}`, ...).
  A paired difference is written as `...Delta`, `...CI` and `...N` macros when the difference and the lower end of
  its 95% paired-bootstrap interval are positive (`ci_above_zero` in `summary.json`).
- `summary.json`: the same content as structured data, with the path of every input.
- `main_slices.tex`, `positive_slices.tex`: the slice tables.
- `report.md`: a readable overview.

`safeforget compare $OUT` prints `paper_numbers.tex` of the run next to `results/paper_numbers.tex`.
