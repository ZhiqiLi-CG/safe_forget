# Locations and endpoints shared by the scripts in this directory (sourced, not executed).
# Every value has an environment override; the defaults keep everything inside the checkout.
#   SF_DATA              data/            WorldMemArena_json/ and MemEye/           (scripts/fetch_assets.sh)
#   SF_MODELS            models/          Qwen3.6-27B/, gemma-4-31B-it/, Qwen3-VL-2B-Instruct/
#   SF_{QWEN,GEMMA,VL}_DIR                a model directory stored elsewhere
#   SF_OPENAI_KEY_FILE   openai_api_key   one-line OpenAI key file, only for the GPT steps
#   SF_{QWEN,GEMMA,VL}_ENDPOINT           OpenAI-compatible endpoints, default 127.0.0.1:8000 / 8002 / 8012
#   PYTHON               python3          Python >= 3.12, standard library only
SF_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SF_DATA=${SF_DATA:-$SF_ROOT/data}
SF_MODELS=${SF_MODELS:-$SF_ROOT/models}
SF_QWEN_DIR=${SF_QWEN_DIR:-$SF_MODELS/Qwen3.6-27B}
SF_GEMMA_DIR=${SF_GEMMA_DIR:-$SF_MODELS/gemma-4-31B-it}
SF_VL_DIR=${SF_VL_DIR:-$SF_MODELS/Qwen3-VL-2B-Instruct}
SF_OPENAI_KEY_FILE=${SF_OPENAI_KEY_FILE:-$SF_ROOT/openai_api_key}
SF_QWEN_ENDPOINT=${SF_QWEN_ENDPOINT:-http://127.0.0.1:8000/v1}
SF_GEMMA_ENDPOINT=${SF_GEMMA_ENDPOINT:-http://127.0.0.1:8002/v1}
SF_VL_ENDPOINT=${SF_VL_ENDPOINT:-http://127.0.0.1:8012/v1}
SF_QWEN_MODEL=qwen36-27b; SF_GEMMA_MODEL=gemma-4-31b-it; SF_VL_MODEL=qwen3-vl-2b-instruct
PYTHON=${PYTHON:-python3}
