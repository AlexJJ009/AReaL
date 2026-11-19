#!/usr/bin/env bash
# bench-tps.sh: output-token throughput of one serve.sh profile over a concurrency sweep.
#
# Usage: bench-tps.sh <profile> <label> [CONCURRENCY...]      (default sweep: 1 16 64 128 256)
#
# The endpoint, the weights and the tokenizer all come from the profile the service itself reads
# (serve.env + profiles/<profile>.env), so a measurement cannot drift from what is being served.
# It drives SGLang's native /generate on loopback, bypassing the gateway, so no key is involved.
# Per concurrency level: one JSONL record from --output-file and the full client log.
#
# Dataset: random-ids, not random. In sglang 0.5.23 `random` samples its token ids out of ShareGPT
# and downloads it from the Hub on first use (benchmark/datasets/random.py: random_sample is set
# from `dataset_name == "random"`), which a private-machine GPU worker with no egress cannot do.
# random-ids draws the ids locally; decode speed does not depend on what the tokens say, and
# ignore_eos (on unless --disable-ignore-eos) makes every request emit exactly OUT_LEN tokens.
set -euo pipefail
SERVE_BIN=${SERVE_BIN:-/root/phai-data/lgx/sglang-qwen38-serve/bin}
BIN=$(cd "$(dirname "$0")" && pwd)
# The scripts live in the repository; the run directory is where the outputs go and must be
# outside it (the workspace convention: $AREAL_WORKSPACE_ROOT/eval-runs/<date>-<name>).
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run output directory, e.g. \$D/eval-runs/<date>-<name>}
[ $# -ge 2 ] || { sed -n '2,10p' "$0"; exit 2; }
PROFILE=$1 LABEL=$2
shift 2
CONCS=${*:-1 16 64 128 256}
IN_LEN=${IN_LEN:-1024} OUT_LEN=${OUT_LEN:-512}

. "$SERVE_BIN/serve.env"   # MODEL_PATH, SGLANG_PORT, STACK for this profile
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

OUT=$RUN_DIR/bench/$PROFILE-$LABEL
mkdir -p "$OUT"
echo "[$(date -Is)] profile=$PROFILE label=$LABEL model=$MODEL_PATH port=$SGLANG_PORT in=$IN_LEN out=$OUT_LEN"
for c in $CONCS; do
  # Enough requests that the steady state, not the ramp, dominates; capped so one level stays under a minute.
  n=$(( c * 4 )); [ "$n" -ge 16 ] || n=16; [ "$n" -le 1024 ] || n=1024
  echo "[$(date -Is)] concurrency=$c prompts=$n"
  "$STACK/venv/bin/python" -m sglang.bench_serving \
    --backend sglang --host 127.0.0.1 --port "$SGLANG_PORT" \
    --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
    --dataset-name random-ids --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
    --random-range-ratio 1 --num-prompts "$n" --max-concurrency "$c" \
    --output-file "$OUT/c$c.jsonl" > "$OUT/c$c.log" 2>&1 \
    || echo "    FAILED at concurrency $c; see $OUT/c$c.log"
  grep -E "Successful requests|Benchmark duration|Request throughput|Output token throughput|Total token throughput|Mean TTFT|Mean TPOT|Median E2E" \
    "$OUT/c$c.log" | sed 's/^/    /'
done
echo "[$(date -Is)] done; records under $OUT"
