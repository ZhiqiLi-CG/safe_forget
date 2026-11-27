#!/usr/bin/env bash
# Run every experiment of the paper from raw data into OUT_DIR, then print the numbers next to those of the paper.
#   bash scripts/run_all.sh <OUT_DIR>      (on the node that serves the local models, see scripts/serve_models.sh)
# Layout:  OUT/<name>/    one directory per experiment: traces.jsonl, metrics.json, report.md
#          OUT/summary/   summary.json, paper_numbers.tex (LaTeX macros), slice tables, report.md
#          OUT/_logs/<step>.log, OUT/_status/<step>.ok (resume markers), OUT/_status/failures
# Resumable: finished steps are skipped and the runners --resume inside a step; a failed step does not stop
# independent steps. Env: scripts/env.sh variables; ONLY=<regex> runs matching steps only.
# The OpenAI steps run when SF_OPENAI_KEY_FILE exists; the key is passed through the environment only.
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <OUT_DIR>"; exit 2; }
ART=$(realpath -m "$1")
source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/env.sh"
DATA=$(realpath -m "$SF_DATA"); PY=$PYTHON; ONLY=${ONLY:-.}
QWEN=$SF_QWEN_ENDPOINT;   QWEN_M=$SF_QWEN_MODEL
GEMMA=$SF_GEMMA_ENDPOINT; GEMMA_M=$SF_GEMMA_MODEL
VL=$SF_VL_ENDPOINT;       VL_M=$SF_VL_MODEL
WORLD=$DATA/WorldMemArena_json; MEMEYE=$DATA/MemEye/data/dialog
ST=$ART/_status; LOG=$ART/_logs; MAN=$ART/manifests
IMAN=$MAN/interactive_transition_manifest.json
CERT=$ART/worldmem_certificate
GATE=$ART/worldmem_gate
RAW=$ART/worldmem_raw_image_certificate
SEEDS5="20260730 20260731 20260732 20260733 20260734"

mkdir -p "$ST" "$LOG"; : > "$ST/failures"
OPENAI=https://api.openai.com/v1; GPT4O=gpt-4o-2024-11-20; GPT54=gpt-5.4-mini-2026-03-17
KEYFILE=$SF_OPENAI_KEY_FILE  # the experiments read OPENAI_API_KEY from the environment; it is never printed or stored
[[ -r $KEYFILE ]] && { OPENAI_API_KEY=$(tr -d '[:space:]' < "$KEYFILE"); export OPENAI_API_KEY; }
cd "$SF_ROOT"; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
git rev-parse HEAD > "$ART/CODE_COMMIT" 2>/dev/null || echo unknown > "$ART/CODE_COMMIT"
sf() { "$PY" -m safeforget "$@"; }

up() { curl -s -m 10 "$1/models" 2>/dev/null | grep -q "\"$2\""; }
# step <name> <cmd...>; env: NEED="url|model ..." endpoints, OPTIONAL=1 (missing endpoint = skip), ALWAYS=1 (no cache)
step() {
  local name=$1 n t0=$SECONDS rc; shift
  [[ $name =~ $ONLY ]] || return 0
  if [[ -f $ST/$name.ok && -z ${ALWAYS:-} ]]; then echo "STEP_OK $name (cached)"; return 0; fi
  for n in ${NEED:-}; do
    up "${n%%|*}" "${n##*|}" && continue
    if [[ -n ${OPTIONAL:-} ]]; then echo "STEP_SKIP $name (endpoint $n not served)"; else
      echo "STEP_FAIL $name (endpoint $n not serving)"; echo "$name" >> "$ST/failures"; fi
    return 1
  done
  "$@" > "$LOG/$name.log" 2>&1; rc=$?
  if (( rc == 0 )); then touch "$ST/$name.ok"; echo "STEP_OK $name $((SECONDS - t0))s"
  else echo "STEP_FAIL $name rc=$rc log=$LOG/$name.log"; tail -n 4 "$LOG/$name.log" | cut -c1-300; echo "$name" >> "$ST/failures"; fi
  return $rc
}
# The runners store transport errors (server down / timeout) as finished rows and exit 0: drop those units before
# a run so --resume redoes them, and fail the step (CHECK=1) if any are left after it.
purge() { # purge <dir> <comma key fields> <jsonl files...>
  "$PY" - "$@" <<'EOF'
import json, os, re, sys
from pathlib import Path
d, keys, files = Path(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
bad_re = re.compile(r"URLError|Connection|RemoteDisconnected|timed out|Timeout|HTTP Error 5")
key = lambda r: tuple(str(r.get(k, 0 if k in ("generation_seed", "option_variant") else "")) for k in keys)
rows = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
bad = {key(r) for r in rows(d / files[0]) if bad_re.search(str(r.get("error", "")))}
if os.environ.get("CHECK"):
    sys.exit(f"{len(bad)} transport-error units left in {d.name}; rerun the driver" if bad else 0)
for f in files if bad else []:
    keep = [r for r in rows(d / f) if key(r) not in bad]
    (d / f).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in keep), encoding="utf-8")
print(f"purged {len(bad)} transport-error units from {d.name}")
EOF
}
memeye_mcq() {
  local d=$1 k=scene_id,question_id,policy,option_variant; shift
  purge "$d" $k traces.jsonl; sf memeye --data-root "$MEMEYE" "$@" && CHECK=1 purge "$d" $k traces.jsonl
}
cert() {
  purge "$CERT" sample_id,update_memory_id,witness_memory_id,generation_seed traces.jsonl probes.jsonl raw_generations.jsonl
  sf certify --data-root "$WORLD" --sample-manifest "$IMAN" --out-dir "$CERT" \
    --selection sample_grouped --limit-samples 120 --pairs-per-sample 5 --limit-updates -1 --max-probes 2 \
    --probe-seeds 20260730 20260731 20260732 \
    --generator-endpoint "$GEMMA" --generator-model $GEMMA_M --executor-endpoint "$GEMMA" --executor-model $GEMMA_M \
    --temperature 0 --timeout 120 --resume && CHECK=1 purge "$CERT" sample_id,update_memory_id,witness_memory_id,generation_seed traces.jsonl
}
raw_image() {
  purge "$RAW" probe_id traces.jsonl
  sf raw-image --data-root "$WORLD" --certificate-traces "$CERT/traces.jsonl" \
    --sample-manifest "$IMAN" --out-dir "$RAW" --endpoint "$VL" --model $VL_M \
    --limit 439 --selection-mode complete_witnesses --max-tokens 64 --timeout 120 --resume && CHECK=1 purge "$RAW" probe_id traces.jsonl
}
sem_audit() { # sem_audit <out> <endpoint> <model> [extra flags]
  local out=$1 ep=$2 model=$3; shift 3
  sf uncertified-audit --data-root "$WORLD" --certificate-traces "$CERT/traces.jsonl" \
    --sample-manifest "$IMAN" --out-dir "$out" --endpoint "$ep" --model "$model" \
    --limit 300 --max-workers 6 --max-tokens 384 --timeout 120 --retries 1 --keep-going "$@"
}
leak() { # leak <out> <endpoint> <model> <workers> [extra flags]
  local out=$1 ep=$2 model=$3 workers=$4; shift 4
  sf route-leak --certificate-traces "$CERT/traces.jsonl" --out-dir "$out" \
    --endpoint "$ep" --model "$model" --limit 200 --max-workers "$workers" --max-tokens 32 --timeout 120 --resume "$@"
}
# The route-leak attack has no thinking switch and a 32-token budget: the Qwen server itself must run with
# thinking off (scripts/serve_models.sh does this). Checked before the two Qwen route-leak steps.
qwen_thinking_off() {
  "$PY" - "$QWEN" $QWEN_M <<'EOF'
import json, sys, urllib.request
body = {"model": sys.argv[2], "messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 32, "temperature": 0}
request = urllib.request.Request(sys.argv[1] + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
message = json.load(urllib.request.urlopen(request, timeout=120))["choices"][0]["message"]
text = (message.get("content") or "").strip()
reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
print("reply:", repr(text[:80]), "reasoning chars:", len(reasoning))
if reasoning or not text or "Thinking Process" in text or "<think>" in text:
    sys.exit("Qwen answers with thinking mode on. Serve it with --default-chat-template-kwargs '{\"enable_thinking\": false}' (scripts/serve_models.sh).")
EOF
}
qwen_leak() { qwen_thinking_off && leak "$@"; }
gstep() { # step that needs the OpenAI key
  [[ $1 =~ $ONLY ]] || return 0
  if [[ -z ${OPENAI_API_KEY:-} ]]; then echo "STEP_SKIP $1 (no OpenAI key file $KEYFILE)"; return 1; fi
  step "$@"
}

step manifests sf manifests --data-root "$WORLD" --out-dir "$MAN"

step memeye_clue_recall sf memeye-clue-recall --data-root "$MEMEYE" --out-dir "$ART/memeye_clue_recall"

# The MemEye answerer does not depend on the WorldMem certificate: run it in the background meanwhile.
(
  M=$ART/memeye_gemma
  NEED="$GEMMA|$GEMMA_M" step memeye_answers memeye_mcq "$M" --out-dir "$M" --endpoint "$GEMMA" --model $GEMMA_M \
    --all-option-variants --resume --progress-interval 100
) &

# ---- WorldMem certificate, value score, gate, offline budget analyses ----
NEED="$GEMMA|$GEMMA_M" step cert cert
NEED="$QWEN|$QWEN_M" step value_score sf value-score --data-root "$WORLD" --sample-manifest "$IMAN" \
  --certificate-traces "$CERT/traces.jsonl" --out-dir "$ART/worldmem_value_score" \
  --endpoint "$QWEN" --model $QWEN_M --max-workers 8 --max-tokens 512 --temperature 0 --timeout 120 --disable-thinking
step gate sf gate --data-root "$WORLD" --sample-manifest "$IMAN" \
  --certificate-traces "$CERT/traces.jsonl" --value-score-metrics "$ART/worldmem_value_score/metrics.json" \
  --out-dir "$GATE" --random-seeds $SEEDS5 --resamples 5000
step budget_controls sf budget-controls --traces "$GATE/traces.jsonl" \
  --out-dir "$ART/worldmem_budget_controls" --resamples 5000 --random-draws 1000
step probe_budget sf probe-budget --data-root "$WORLD" --sample-manifest "$IMAN" \
  --certificate-traces "$CERT/traces.jsonl" --out-dir "$ART/worldmem_probe_budget" \
  --probe-limits 1 2 3 0 --random-seeds $SEEDS5 --resamples 5000

# ---- remaining local-model experiments ----
step metamorphic sf metamorphic --out-dir "$ART/verifier_metamorphic_checks"
NEED="$GEMMA|$GEMMA_M $QWEN|$QWEN_M" step answer_accuracy sf answer-accuracy --data-root "$WORLD" \
  --gate-traces "$GATE/traces.jsonl" --sample-manifest "$IMAN" --out-dir "$ART/worldmem_answer_accuracy" \
  --answer-endpoint "$GEMMA" --judge-endpoint "$QWEN" --judge-disable-thinking --resamples 5000 --resume --workers 4 \
  --policy state_table_no_test --policy executable_fail_only --policy executable_safe_forget \
  --policy exec_typed_route_trigger --policy all_certified_witnesses
step seed_replays sf seed-replays --data-root "$WORLD" --certificate-traces "$CERT/traces.jsonl" \
  --sample-manifest "$IMAN" --out-dir "$ART/worldmem_seed_replays" --resamples 5000
NEED="$QWEN|$QWEN_M" step second_verifier sf second-verifier --certificate-traces "$CERT/traces.jsonl" \
  --out-dir "$ART/worldmem_second_verifier" --endpoint "$QWEN" --model $QWEN_M \
  --allow-empty-api-key --disable-thinking --resume --data-root "$WORLD" --sample-manifest "$IMAN" --resamples 5000
OPTIONAL=1 NEED="$VL|$VL_M" step raw_image raw_image
[[ -f $RAW/traces.jsonl && -f $ST/raw_image.ok ]] && step raw_image_replay sf raw-image-replay \
  --data-root "$WORLD" --sample-manifest "$IMAN" --raw-image-traces "$RAW/traces.jsonl" \
  --out-dir "$ART/worldmem_raw_image_replay" --random-seeds $SEEDS5 --resamples 5000
NEED="$QWEN|$QWEN_M" step uncertified_audit_qwen sem_audit "$ART/uncertified_audit_qwen" "$QWEN" $QWEN_M --disable-thinking
NEED="$GEMMA|$GEMMA_M" step uncertified_audit_gemma sem_audit "$ART/uncertified_audit_gemma" "$GEMMA" $GEMMA_M
NEED="$QWEN|$QWEN_M" step route_leak_qwen qwen_leak "$ART/route_leak_qwen" "$QWEN" $QWEN_M 6
NEED="$QWEN|$QWEN_M" step route_leak_qwen_positive qwen_leak "$ART/route_leak_qwen_positive_control" "$QWEN" $QWEN_M 6 \
  --attack-label qwen-positive-leaky200 --conditions leaky_route_signature question_only
step uncertified_reason_ablation sf reason-ablation --data-root "$WORLD" \
  --certificate-traces "$CERT/traces.jsonl" --sample-manifest "$IMAN" --out-dir "$ART/uncertified_reason_ablation" --resamples 5000

# ---- OpenAI steps ----
SA=$ART/uncertified_audit; RL=$ART/route_leak
CAL=$ART/uncertified_audit_calibration
gstep uncertified_audit_gpt4o sem_audit "${SA}_gpt4o" $OPENAI $GPT4O
gstep uncertified_audit_gpt54mini sem_audit "${SA}_gpt54mini" $OPENAI $GPT54
gstep audit_committee sf audit-committee \
  --audit-dirs "${SA}_qwen" "${SA}_gemma" "${SA}_gpt4o" "${SA}_gpt54mini" \
  --certificate-traces "$CERT/traces.jsonl" --data-root "$WORLD" --sample-manifest "$IMAN" \
  --out-dir "${SA}_committee" --resamples 5000
gstep audit_calibration sf audit-calibration --out-dir "$CAL" --endpoint $OPENAI \
  --models $GPT4O $GPT54 --prompt-variants strict skeptical grounding_first --repeats 10 --max-workers 10 --max-tokens 192 --timeout 180
gstep audit_gpt sf audit-gpt \
  --audit-dirs "${SA}_gpt4o" "${SA}_gpt54mini" --required-model $GPT4O --required-model $GPT54 \
  --calibration-metrics "$CAL/metrics.json" --out-dir "${SA}_gpt" \
  --data-root "$WORLD" --certificate-traces "$CERT/traces.jsonl" --sample-manifest "$IMAN" \
  --k 5 --random-seeds 20260730 --resamples 5000 --label-noise-rates 0.1 0.2 0.3 --label-noise-seeds 17 18 19 20 21
gstep route_leak_gpt4o leak "${RL}_gpt4o" $OPENAI $GPT4O 6
gstep route_leak_gpt4o_bestof5 leak "${RL}_gpt4o_bestof5" $OPENAI $GPT4O 8 --attack-label gpt4o-bestof5 --temperature 0.7 --attempts 5
gstep route_leak_gpt54mini leak "${RL}_gpt54mini" $OPENAI $GPT54 6
gstep route_leak_gpt54mini_bestof5 leak "${RL}_gpt54mini_bestof5" $OPENAI $GPT54 8 --attack-label gpt54mini-bestof5 --temperature 0.7 --attempts 5

wait  # MemEye background step
# ---- summary: optional inputs are passed only when they exist ----
SUM=(--worldmem-metrics "$GATE/metrics.json" --memeye-metrics "$ART/memeye_gemma/metrics.json" --out-dir "$ART/summary")
opt() { [[ -f $2 ]] && SUM+=("$1" "$2"); }
opt --metamorphic-metrics "$ART/verifier_metamorphic_checks/metrics.json"
opt --worldmem-answer-metrics "$ART/worldmem_answer_accuracy/metrics.json"
opt --second-verifier-metrics "$ART/worldmem_second_verifier/metrics.json"
opt --seed-robustness-metrics "$ART/worldmem_seed_replays/metrics.json"
opt --budget-control-metrics "$ART/worldmem_budget_controls/metrics.json"
opt --probe-budget-metrics "$ART/worldmem_probe_budget/metrics.json"
[[ -f $ST/raw_image.ok ]] && opt --raw-image-metrics "$RAW/metrics.json"
opt --raw-image-downstream-metrics "$ART/worldmem_raw_image_replay/metrics.json"
opt --semantic-audit-metrics "${SA}_qwen/metrics.json"
opt --semantic-committee-metrics "${SA}_committee/metrics.json"
opt --gpt-family-audit-metrics "${SA}_gpt/metrics.json"
for a in qwen gpt4o gpt4o_bestof5 gpt54mini gpt54mini_bestof5; do opt --route-leak-attack-metrics "${RL}_$a/metrics.json"; done
opt --route-leak-positive-control-metrics "${RL}_qwen_positive_control/metrics.json"
ALWAYS=1 step summary sf summarize "${SUM[@]}"
ALWAYS=1 step compare sf compare "$ART"
[[ -f $LOG/compare.log ]] && cat "$LOG/compare.log"

if [[ -s $ST/failures ]]; then echo "RUN_DONE with failures: $(sort -u "$ST/failures" | tr '\n' ' ')"; exit 1; fi
echo "RUN_DONE all steps ok -> $ART/summary"
