# SafeForget

Code for the paper **"Test Before You Forget: Executable Certificates for Multimodal Agent Memory"**
(Zhiqi Li, Jinjiang You, Yihang Chen, Bo Zhu; Findings of EACL 2027).

A multimodal agent compresses what it sees into text, and every raw screenshot or image crop (a *witness*) becomes a
candidate for deletion. SafeForget tests the compressed memory before the witness is deleted:

1. **Probes.** A generator writes questions about the witness that omit their answers.
2. **Two answers per probe.** Each probe is answered twice: from the compressed memory alone, and with the witness added.
   The probe gets the status `PASS` (the answers agree), `FAIL` (the compressed memory cannot answer or answers
   differently) or `UNCERTIFIED` (the test is inconclusive).
3. **Retention rule.** A witness is deleted only if every probe passes.
4. **Routes.** A retained witness stays reachable through a route of sanitized terms that excludes the
   old answer; a later question whose terms overlap the route activates the witness.

On WorldMemArena questions that need overwritten visual evidence, SafeForget raises Recall@5 from 0.116 (compressed
memory only) and 0.255 (retain on `FAIL` only) to 0.345, and deletes 34% instead of 61% of the witnesses that later
questions need.

## Repository layout

| Path | Content |
| --- | --- |
| `safeforget/` | the method: `probes`, `sanitization`, `routes`, `verifier`, `certificate`, `policies`, `gate`, `retrieval`, `stats`, and the benchmark loaders `worldmem`, `memeye` |
| `safeforget/experiments/` | one module per experiment of the paper, run as `python -m safeforget <command>` |
| `scripts/` | fetch data and models, serve the models, run everything (`run_all.sh`) |
| `docs/experiments.md` | every experiment with its arguments, models, policy names and output files |
| `results/paper_numbers.tex` | the numbers of the paper as LaTeX macros |
| `results/reference_run/` | metrics and tables of one complete run of this code |
| `tests/` | offline unit tests |

## Installation

Python >= 3.12. The method and all experiments use the standard library only.

```bash
git clone https://github.com/ZhiqiLi-CG/safe_forget && cd safe_forget
python3 -m unittest discover -s tests -p 'test_*.py'   # 157 tests, no GPU, no network
pip install -e .                                        # optional: installs the `safeforget` command
pip install -r requirements.txt                         # only for fetching assets and serving local models
```

`python -m safeforget` lists the commands; `python -m safeforget <command> --help` lists the options of one.

## Data and models

```bash
bash scripts/fetch_assets.sh data verify          # WorldMemArena and MemEye into data/, about 10 GB
bash scripts/fetch_assets.sh models               # the three local models into models/, about 120 GB
```

| Asset | Source | Revision |
| --- | --- | --- |
| WorldMemArena | Hugging Face dataset `LCZZZZ/WorldMemArena` | `e2148757` |
| MemEye | Hugging Face dataset `MemEyeBench/MemEye` | `f139f89d` |
| Qwen3.6-27B | `Qwen/Qwen3.6-27B` | `6a9e13bd` (pin it: later upstream commits changed the chat template) |
| Gemma 4 31B-it | `google/gemma-4-31B-it` | `842da379` |
| Qwen3-VL-2B-Instruct | `Qwen/Qwen3-VL-2B-Instruct` | `89644892` |
| OpenAI | `gpt-4o-2024-11-20`, `gpt-5.4-mini-2026-03-17` | dated snapshots |

Full revisions, the sha256 of every dataset and weight file, and the serving settings are in `scripts/assets.json`
and `scripts/asset_hashes/`. `verify` checks the dataset JSON files and the MemEye images; `VERIFY_IMAGES=1` and
`VERIFY_WEIGHTS=1` add the WorldMemArena images and the model weights. No benchmark data is stored in this
repository.

## Quick start: certify and gate one sample

Any OpenAI-compatible chat endpoint works as generator and executor; the example uses the local Gemma endpoint of
the next section. The certificate command sends no API key.

```bash
W=data/WorldMemArena_json; OUT=runs/quickstart
python -m safeforget manifests --data-root $W --out-dir $OUT/manifests
M=$OUT/manifests/interactive_transition_manifest.json

# write-time: generate probes, run both branches, assign PASS / FAIL / UNCERTIFIED
python -m safeforget certify --data-root $W --sample-manifest $M --out-dir $OUT/certificate \
  --selection sample_grouped --limit-samples 1 --pairs-per-sample 5 --limit-updates -1 \
  --max-probes 2 --probe-seeds 20260730 \
  --generator-endpoint http://127.0.0.1:8002/v1 --generator-model gemma-4-31b-it \
  --executor-endpoint http://127.0.0.1:8002/v1 --executor-model gemma-4-31b-it

# query-time: retrieval under every retention policy, from the certificate rows alone (no model call)
python -m safeforget gate --data-root $W --sample-manifest $M \
  --certificate-traces $OUT/certificate/traces.jsonl --out-dir $OUT/gate
```

`$OUT/certificate/traces.jsonl` holds one row per probe (sanitized question, route, both answers, status);
`$OUT/gate/report.md` compares the policies. To use the pieces from Python:

```python
from safeforget.verifier import classify_dual_execution
classify_dual_execution("UNKNOWN", "The serial was 987.")   # 'FAIL'
```

## Reproducing the paper

### 1. Serve the local models

```bash
CMD='bash scripts/run_all.sh runs/run1' bash scripts/serve_models.sh
```

`serve_models.sh` starts three vLLM 0.34.0 servers on one node with four 80 GB GPUs (bfloat16, `--max-num-seqs 64`),
waits until they answer, then runs `CMD`; without `CMD` the servers stay up.

| Model | Served name | Port | Context | GPUs |
| --- | --- | --- | --- | --- |
| Qwen3.6-27B | `qwen36-27b` | 8000 | 32k | 1 |
| Qwen3-VL-2B-Instruct | `qwen3-vl-2b-instruct` | 8012 | 16k | 1 |
| Gemma 4 31B-it | `gemma-4-31b-it` | 8002 | 32k | 2 (tensor-parallel) |

To use other endpoints, set `SF_QWEN_ENDPOINT`, `SF_GEMMA_ENDPOINT` and `SF_VL_ENDPOINT` (see `scripts/env.sh`).

**Qwen must be served with thinking disabled by default**:
`--default-chat-template-kwargs '{"enable_thinking": false}'` (set by `serve_models.sh`). The route-leak attack
allows 32 completion tokens and has no per-request thinking switch. With thinking on, Qwen spends the 32 tokens on
its reasoning and never answers, so the positive control recovers 0 of 200 targets instead of 200 of 200.
`run_all.sh` checks the server before the two Qwen route-leak steps.

### 2. Run every experiment

```bash
bash scripts/run_all.sh runs/run1
```

About 2 hours for 30 resumable steps: the certificate (45 min), the gate and the offline replays, answer accuracy,
seed replays, second verifier, replay on the original images, audits of `UNCERTIFIED` rows, route-leak attacks, MemEye, then the
summary and the comparison with the paper. The OpenAI steps (about 12 min) run when the one-line key file
`SF_OPENAI_KEY_FILE` (default `openai_api_key`, git-ignored) exists; the key is passed through the environment and
never written anywhere. `ONLY=<regex>` restricts the run to matching steps; rerunning the same command resumes.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SF_DATA` | `data/` | `WorldMemArena_json/` and `MemEye/` |
| `SF_MODELS` | `models/` | model directories (`SF_{QWEN,GEMMA,VL}_DIR` for a model stored elsewhere) |
| `SF_OPENAI_KEY_FILE` | `openai_api_key` | one-line key file, only for the GPT steps |
| `SF_{QWEN,GEMMA,VL}_ENDPOINT` | `http://127.0.0.1:{8000,8002,8012}/v1` | OpenAI-compatible endpoints |
| `PYTHON` | `python3` | interpreter used by the scripts |

### 3. Numbers, tables and comparison

```bash
python -m safeforget compare runs/run1          # metric | paper | run | diff, headline metrics
python -m safeforget compare runs/run1 --all    # every macro of the paper
python -m safeforget compare results/reference_run   # the stored run, no GPU needed
```

`runs/run1/summary/paper_numbers.tex` holds every number of the paper as a LaTeX macro. Decoding is temperature 0
without a seed, so a fresh run can differ slightly from the paper; `python -m safeforget compare <RUN_DIR>` prints
a run next to the paper's numbers.

### Paper tables and figures

Output files are relative to the run directory. Every number also appears in `summary/paper_numbers.tex`.

| Paper | Command (`python -m safeforget ...`) | Output file |
| --- | --- | --- |
| Table 2, evaluation counts | `certify`, `gate`, `budget-controls` | `worldmem_gate/metrics.json` (`coverage`), `worldmem_certificate/metrics.json` |
| Table 3, impacted hard-update results | `gate`, `answer-accuracy` | `worldmem_gate/metrics.json`, `worldmem_answer_accuracy/metrics.json` |
| Table 4, paired Recall@5 differences | `gate`, `budget-controls` | `worldmem_gate/paired_bootstrap.json`, `worldmem_budget_controls/metrics.json` |
| Table 5, matched-budget controls | `value-score`, `gate`, `budget-controls` | `worldmem_budget_controls/metrics.json` |
| Figure 2, recall against active witnesses | `gate` | `worldmem_gate/metrics.json` |
| Table 6, replay with text and image statuses | `raw-image`, `raw-image-replay` | `worldmem_raw_image_replay/metrics.json` |
| Figure 3, MemEye clue recall | `memeye-clue-recall` | `memeye_clue_recall/metrics.json` |
| Table 9, metamorphic checks | `metamorphic` | `verifier_metamorphic_checks/metrics.json` |
| Table 10, write-time cost | `certify` | `worldmem_certificate/metrics.json` |
| Table 11, probe-budget replay | `probe-budget` | `worldmem_probe_budget/metrics.json` |
| Table 12, certificate counts | `certify`, `summarize` | `summary/summary.json` (`certificate_inventory`) |
| Table 13, full hard-update split | `gate` | `worldmem_gate/metrics.json` |
| Tables 14-15, single-seed replays | `seed-replays` | `worldmem_seed_replays/metrics.json` |
| Tables 16-17, independent verifier | `second-verifier` | `worldmem_second_verifier/metrics.json`, `gate_metrics.json` |
| Table 18, answer accuracy by evidence hit | `answer-accuracy` | `worldmem_answer_accuracy/metrics.json` |
| Table 19, replay on the original images | `raw-image` | `worldmem_raw_image_certificate/metrics.json` |
| Tables 20-21, selected witness sets | `budget-controls` | `worldmem_budget_controls/metrics.json` |
| Table 22, `UNCERTIFIED` reason ablation | `reason-ablation` | `uncertified_reason_ablation/metrics.json`, `reason_ablation.tex` |
| Table 23, audits of `UNCERTIFIED` rows | `uncertified-audit`, `audit-committee`, `audit-calibration`, `audit-gpt` | `uncertified_audit_*/metrics.json` |
| Table 24, predefined slices | `gate`, `summarize` | `summary/positive_slices.tex`, `summary/main_slices.tex` |
| Table 25, route-leak attack | `route-leak` | `route_leak_*/metrics.json` |
| Table 26, MemEye answer validation | `memeye` | `memeye_gemma/metrics.json` |

Tables 1, 7 and 8 and Figure 1 are explanatory and contain no computed numbers. The exact arguments of every step
are in `scripts/run_all.sh` and `docs/experiments.md`.

### Headline numbers

WorldMemArena, 88 samples, 439 candidate witnesses, 452 impacted hard-update questions:

| Policy | Recall@5 | Answer accuracy | Future-needed witnesses deleted |
| --- | ---: | ---: | ---: |
| Compressed state | 0.1161 | 0.0708 | |
| FAIL-retain | 0.2546 | 0.1018 | 61.0% |
| SafeForget with routing | 0.3279 | 0.1195 | |
| **SafeForget** | **0.3453** | **0.1283** | **33.8%** |
| Keep-all (reference) | 0.4230 | 0.1527 | |

- SafeForget - FAIL-retain: +0.0907 Recall@5, 95% CI [+0.0697, +0.1129].
- SafeForget - compressed state: +0.2292, 95% CI [+0.2002, +0.2573].
- 2,691 probe rows: 1,446 `PASS`, 578 `FAIL`, 667 `UNCERTIFIED`; 301 witnesses retained, 138 deleted.
- Route-leak attack: 0 recoveries over five attack configurations; positive control 200 of 200.
- MemEye, 371 questions: clue recall 0.3151 (text only) and 0.5194 (channel RRF); answer accuracy 0.3585 and 0.3969.

## Tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Citation

```bibtex
@inproceedings{li2027safeforget,
  title     = {Test Before You Forget: Executable Certificates for Multimodal Agent Memory},
  author    = {Li, Zhiqi and You, Jinjiang and Chen, Yihang and Zhu, Bo},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027}
}
```

## License and data attribution

The code is released under the MIT License (see `LICENSE`). The benchmarks are not part of this repository and
keep their own terms; `scripts/fetch_assets.sh` downloads them from their publishers.

- **WorldMemArena** (Liu et al., 2026, [arXiv:2605.29341](https://arxiv.org/abs/2605.29341)), dataset
  `LCZZZZ/WorldMemArena`: its dataset card states CC BY-NC 4.0 (non-commercial use).
- **MemEye** (Guo et al., 2026, [arXiv:2605.15128](https://arxiv.org/abs/2605.15128)), dataset `MemEyeBench/MemEye`:
  its dataset card states Apache License 2.0.

The models (Qwen3.6-27B, Qwen3-VL-2B-Instruct, Gemma 4 31B-it) are used under the licences given on their model
pages. Please cite the benchmarks when you use them.
