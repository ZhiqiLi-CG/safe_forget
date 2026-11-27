#!/usr/bin/env bash
# Serve the three local models with vLLM on one node (4 GPUs of >= 80 GB: Qwen 1, Qwen3-VL 1, Gemma 2), wait until
# all endpoints answer, then run CMD (if set) or stay up.
#   CMD='bash scripts/run_all.sh runs/run1' bash scripts/serve_models.sh
# Env: scripts/env.sh variables, LOG_DIR (default serve_logs), QW_LEN / GM_LEN / VL_LEN context limits.
# vLLM 0.34.0, bfloat16, --max-num-seqs 64 (see scripts/assets.json).
#
# Qwen is served with thinking mode off as the server default. The route-leak attack (`safeforget route-leak`)
# sends no thinking switch and allows 32 completion tokens; with thinking on, Qwen spends them on its reasoning
# preamble and returns no answer, so the positive control recovers 0 of 200 targets instead of 200 of 200. All
# other Qwen steps request enable_thinking=false themselves, so the default changes nothing for them.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
L=${LOG_DIR:-serve_logs}; mkdir -p "$L"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
QW_LEN=${QW_LEN:-32768}; GM_LEN=${GM_LEN:-32768}; VL_LEN=${VL_LEN:-16384}

serve() {  # gpus port served-name path max-len [extra vllm args...]
  local gpus=$1 port=$2 name=$3 path=$4 len=$5; shift 5
  CUDA_VISIBLE_DEVICES=$gpus vllm serve "$path" --host 127.0.0.1 --port "$port" --served-model-name "$name" \
    --max-model-len "$len" --max-num-seqs 64 --dtype bfloat16 --gpu-memory-utilization 0.95 "$@" > "$L/$name.log" 2>&1 &
}
serve 0 8000 $SF_QWEN_MODEL "$SF_QWEN_DIR" $QW_LEN --default-chat-template-kwargs '{"enable_thinking": false}'
serve 1 8012 $SF_VL_MODEL "$SF_VL_DIR" $VL_LEN
serve 2,3 8002 $SF_GEMMA_MODEL "$SF_GEMMA_DIR" $GM_LEN --tensor-parallel-size 2
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

for port in 8000 8012 8002; do
  for i in $(seq 1 240); do
    curl -sf -m 5 http://127.0.0.1:$port/v1/models > /dev/null && { echo "READY :$port after $((i*10))s"; break; }
    [ "$(jobs -pr | wc -l)" -lt 3 ] && { echo "SERVER DIED before :$port was ready"; tail -n 30 "$L"/*.log; exit 1; }
    sleep 10
  done
done
echo "$(hostname) ALL_READY"
if [ -n "${CMD:-}" ]; then bash -c "$CMD"; echo "CMD_EXIT $?"; else wait; fi
