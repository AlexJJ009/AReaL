#!/usr/bin/env bash
# chain-rest.sh: finish the benchmark matrix and leave the evaluation model serving.
#   1. wait for the qwen35-4b FP8 sweep already running
#   2. qwen35-4b in bfloat16 (the FP8-versus-bf16 question, at the levels where it is decided)
#   3. qwen35-4b with NEXTN speculative decoding on its own mtp.* layer
#   4. hand GPUs 0-3 back to qwen3-4b in its default FP8 configuration, ready for the evaluation
# Progress goes to chain-rest.out; the last line is CHAIN DONE.
set -u
R=/root/phai-data/lgx/eval-runs/20261118-qwen3-4b-bench-eval
B=/root/phai-data/lgx/sglang-qwen38-serve/bin

wait_marker() {  # wait_marker <file> <seconds>
  local end=$(( $(date +%s) + $2 ))
  until grep -qE "done; records under|NOT READY in time" "$1" 2>/dev/null; do
    [ "$(date +%s)" -lt "$end" ] || { echo "[$(date -Is)] gave up waiting for $1"; return 3; }
    sleep 10
  done
}

echo "[$(date -Is)] step 1: waiting for the qwen35-4b FP8 sweep"
wait_marker "$R/bench/qwen35-4b-fp8.out" 900

echo "[$(date -Is)] step 2: qwen35-4b bfloat16"
QUANTIZATION=none bash "$R/bin/restart-and-bench.sh" qwen35-4b bf16 64 128 256 \
  > "$R/bench/qwen35-4b-bf16.out" 2>&1 || echo "[$(date -Is)] bf16 run returned $?"

echo "[$(date -Is)] step 3: qwen35-4b FP8 + NEXTN speculative decoding"
SPECULATIVE=mtp bash "$R/bin/restart-and-bench.sh" qwen35-4b fp8-mtp 1 64 256 \
  > "$R/bench/qwen35-4b-fp8-mtp.out" 2>&1 || echo "[$(date -Is)] mtp run returned $?"

echo "[$(date -Is)] step 4: GPUs 0-3 back to qwen3-4b (FP8) for the evaluation"
"$B/serve.sh" stop qwen35-4b || true
sleep 8
"$B/serve.sh" start qwen3-4b
deadline=$(( $(date +%s) + 900 ))
until curl -s -o /dev/null --noproxy '*' http://127.0.0.1:30001/health; do
  [ "$(date +%s)" -lt "$deadline" ] || { echo "[$(date -Is)] qwen3-4b NOT READY"; break; }
  sleep 10
done
echo "[$(date -Is)] CHAIN DONE"
