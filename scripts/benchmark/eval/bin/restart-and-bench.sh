#!/usr/bin/env bash
# restart-and-bench.sh: serve one profile in a named configuration and measure its throughput.
#
# Usage: [QUANTIZATION=... KV_CACHE_DTYPE=... SPECULATIVE=...] restart-and-bench.sh <profile> <label> [CONC...]
#
# Stops the profile, starts it again with whatever profile variables are in the environment, waits for
# /health, then runs bench-tps.sh. One label is one configuration, so the bench records and the server
# that produced them cannot drift apart. Run it detached; it takes minutes.
set -euo pipefail
SERVE_BIN=${SERVE_BIN:-/root/phai-data/lgx/sglang-qwen38-serve/bin}
BIN=$(cd "$(dirname "$0")" && pwd)
# The scripts live in the repository; the run directory is where the outputs go and must be
# outside it (the workspace convention: $AREAL_WORKSPACE_ROOT/eval-runs/<date>-<name>).
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run output directory, e.g. \$D/eval-runs/<date>-<name>}
PROFILE=$1 LABEL=$2
shift 2

"$SERVE_BIN/serve.sh" stop "$PROFILE" || true
sleep 5
"$SERVE_BIN/serve.sh" start "$PROFILE"

# Read the port and state root the profile declares, after the start, so the wait cannot test a
# different server than the one just launched.
read -r SGLANG_PORT STATE_ROOT <<<"$(PROFILE=$PROFILE bash -c '. "$0/serve.env"; echo "$SGLANG_PORT $STATE_ROOT"' "$SERVE_BIN")"
LOG=$STATE_ROOT/run/$(hostname -s)/$PROFILE/sglang.log
deadline=$(( $(date +%s) + 900 ))
echo "[$(date -Is)] waiting for $PROFILE on :$SGLANG_PORT"
until curl -s -o /dev/null --noproxy '*' "http://127.0.0.1:$SGLANG_PORT/health"; do
  [ "$(date +%s)" -lt "$deadline" ] || { echo "[$(date -Is)] NOT READY in time"; tail -40 "$LOG" 2>/dev/null; exit 3; }
  sleep 10
done
served_args=$(grep -o "quantization='[^']*'\|kv_cache_dtype='[^']*'\|speculative_algorithm=[^,]*" "$LOG" 2>/dev/null | head -3 | tr '\n' ' ' || true)
echo "[$(date -Is)] ready; server reports: $served_args"
exec bash "$BIN/bench-tps.sh" "$PROFILE" "$LABEL" "$@"
