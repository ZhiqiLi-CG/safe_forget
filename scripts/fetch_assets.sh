#!/usr/bin/env bash
# Fetch the pinned datasets and local models listed in scripts/assets.json and verify their hashes.
#   bash scripts/fetch_assets.sh [data|models|verify]...        (default: data verify)
# Locations: SF_DATA (default <repo>/data, ~10 GB), SF_MODELS (default <repo>/models, ~120 GB); see scripts/env.sh.
# verify checks every dataset JSON file and the MemEye images; VERIFY_IMAGES=1 adds the 15,595 WorldMemArena
# images, VERIFY_WEIGHTS=1 the model directories that are present.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/env.sh"; A=$HERE/assets.json
q() { "$PYTHON" -c "import json,sys; d=json.load(open('$A')); [print(*r) for r in eval(sys.argv[1])]" "$1"; }

fetch_data() {
  q '[(v["hf_dataset"], v["revision"], v["dir"]) for v in d["datasets"].values()]' | while read -r repo rev dir; do
    huggingface-cli download "$repo" --repo-type dataset --revision "$rev" --local-dir "$SF_DATA/$dir"
  done
}
fetch_models() {
  q '[(v["hf_repo"], v["revision"], v["dir"]) for v in d["local_models"].values()]' | while read -r repo rev dir; do
    huggingface-cli download "$repo" --revision "$rev" --local-dir "$SF_MODELS/$dir"
  done
}
check() {  # check LABEL DIR MANIFEST
  ( cd "$2" && sha256sum -c --quiet "$SF_ROOT/$3" ) && echo "HASH_OK $1 ($(wc -l < "$SF_ROOT/$3") files)" || { echo "HASH_MISMATCH $1"; exit 1; }
}
verify() {
  check WorldMemArena_json "$SF_DATA/WorldMemArena_json" scripts/asset_hashes/WorldMemArena_json.sha256
  check MemEye "$SF_DATA/MemEye" scripts/asset_hashes/MemEye.sha256
  if [ "${VERIFY_IMAGES:-0}" = 1 ]; then
    want=$(q '[(d["datasets"]["WorldMemArena"]["png_manifest_sha256"],)]')
    got=$(cd "$SF_DATA/WorldMemArena_json" && find . -name '*.png' -not -path './.cache/*' | sed 's#^\./##' | LC_ALL=C sort \
      | xargs -P 8 -n 200 sha256sum | LC_ALL=C sort -k2 | sha256sum | cut -d' ' -f1)
    [ "$got" = "$want" ] && echo "HASH_OK WorldMemArena images" || { echo "HASH_MISMATCH WorldMemArena images"; exit 1; }
  fi
  if [ "${VERIFY_WEIGHTS:-0}" = 1 ]; then
    for pair in "$SF_QWEN_DIR|Qwen3.6-27B" "$SF_GEMMA_DIR|gemma-4-31B-it" "$SF_VL_DIR|Qwen3-VL-2B-Instruct"; do
      [ -d "${pair%%|*}" ] && check "${pair##*|}" "${pair%%|*}" "scripts/asset_hashes/${pair##*|}.sha256"
    done
  fi
  return 0
}
for what in ${@:-data verify}; do
  case $what in data) fetch_data ;; models) fetch_models ;; verify) verify ;; *) echo "unknown: $what"; exit 2 ;; esac
done
