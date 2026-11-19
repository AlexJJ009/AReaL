#!/usr/bin/env bash
# launch-eval.sh: wait for the evaluation model to answer, then run both benchmarks.
# Started detached (pueue or nohup) on the worker; progress goes to $RUN_DIR/eval.out.
#
# Usage: RUN_DIR=$D/eval-runs/<date>-<name> launch-eval.sh <profile> [alias]
# Env: HEALTH_URL (default the SGLang health endpoint), HEALTH_TIMEOUT seconds,
#      and every knob run-all.sh reads (TAU2_*, NB_*).
set -u
BIN=$(cd "$(dirname "$0")" && pwd)
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run output directory, e.g. \$D/eval-runs/<date>-<name>}
PROFILE=${1:?usage: launch-eval.sh <profile> [alias]}
ALIAS=${2:-$PROFILE}
HEALTH_URL=${HEALTH_URL:-http://127.0.0.1:30001/health}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-900}

mkdir -p "$RUN_DIR"
end=$(( $(date +%s) + HEALTH_TIMEOUT ))
until curl -s -o /dev/null --noproxy '*' "$HEALTH_URL"; do
  [ "$(date +%s)" -lt "$end" ] || { echo "$PROFILE never became healthy at $HEALTH_URL"; exit 3; }
  sleep 10
done
echo "[$(date -Is)] endpoint healthy; starting the evaluation"
exec env RUN_DIR="$RUN_DIR" bash "$BIN/run-all.sh" "$PROFILE" "$ALIAS"
