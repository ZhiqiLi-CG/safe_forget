# Results

- `paper_numbers.tex`: the numbers of the paper, one LaTeX macro per number (1,249 macros). `python -m safeforget
  compare <RUN_DIR>` prints a run next to this file.
- `reference_run/`: one complete run of `scripts/run_all.sh` with all 30 steps, including the OpenAI steps. Each
  directory holds the `metrics.json` and `report.md` of one experiment (names as in `docs/experiments.md`);
  `summary/` holds the output of `safeforget summarize`. Per-example traces are not stored. Paths inside the
  files are written as `<RUN_DIR>` and `$SF_DATA`, and the code-commit fields are empty.

Decoding is temperature 0 without a seed, so the run and the paper differ slightly in the model-dependent numbers.
