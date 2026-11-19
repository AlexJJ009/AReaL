#!/usr/bin/env bash
# Official τ²-bench (tau2 1.0.1, sierra-research@b7ea907 -- the revision AReaL pins in
# examples/tau2/contracts.py) against an existing OpenAI-compatible endpoint. Agent, user simulator
# and the NL-assertions judge all talk to $SGLANG_ENDPOINT through litellm's openai provider;
# nothing is served locally and no paid API is reachable from here.
#
# Usage: run-taubench.sh <domain> <label> [NUM_TASKS|all] [TRIALS]
# Env: SGLANG_ENDPOINT, SGLANG_MODEL, CONCURRENCY, MAX_STEPS, TAU2_DATA_DIR, RUN_DIR
set -euo pipefail

BIN=$(cd "$(dirname "$0")" && pwd)
# The scripts live in the repository; the run directory is where the outputs go and must be
# outside it (the workspace convention: $AREAL_WORKSPACE_ROOT/eval-runs/<date>-<name>).
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run output directory, e.g. \$D/eval-runs/<date>-<name>}
OFFICIAL=${OFFICIAL:-/root/phai-data/lgx/benchmark/tau2-bench}
VENV=$OFFICIAL/.venv
KEY_FILE=${SGLANG_KEY_FILE:-/root/phai-dev/home/.config/phai-keys/sglang-gateway.key}
ENDPOINT=${SGLANG_ENDPOINT:?set SGLANG_ENDPOINT}
SERVED=${SGLANG_MODEL:?set SGLANG_MODEL}
# litellm routes "openai/<name>" through its OpenAI-compatible client; it splits on the
# first slash, so the served name may itself contain one.
LLM=openai/$SERVED

DOMAIN=${1:-airline}
LABEL=${2:-smoke}
NUM_TASKS=${3:-5}
TRIALS=${4:-1}
CONCURRENCY=${CONCURRENCY:-64}
MAX_STEPS=${MAX_STEPS:-50}

KEY=$(tr -d '\r\n' < "$KEY_FILE")
OUT=$RUN_DIR/taubench
mkdir -p "$OUT/logs"

export TAU2_DATA_DIR=${TAU2_DATA_DIR:-/root/phai-data/lgx/datasets/tau2-data}
# litellm picks up base url and key from the environment, so the token stays out of argv.
export OPENAI_API_KEY=$KEY
export OPENAI_API_BASE=$ENDPOINT/v1
export OPENAI_BASE_URL=$ENDPOINT/v1
# No egress from this worker: do not let litellm stall on its remote cost map / telemetry.
export LITELLM_LOCAL_MODEL_COST_MAP=True
export TAU2_JUDGE_MODEL=$LLM
export TAU2_JUDGE_ARGS='{"temperature": 0.0}'

LLM_ARGS='{"temperature": 0.0, "max_tokens": 8192, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'

# --num-tasks defaults to None in the CLI, which means every task in the domain; "all" omits it.
TASK_ARGS=()
[ "$NUM_TASKS" = all ] || TASK_ARGS=(--num-tasks "$NUM_TASKS")

SAVE=$OUT/${DOMAIN}_${LABEL}
LOG=$OUT/logs/${DOMAIN}_${LABEL}.log
rm -f "$SAVE.json"

echo "[$(date -Is)] START endpoint=$ENDPOINT model=$LLM domain=$DOMAIN tasks=$NUM_TASKS trials=$TRIALS conc=$CONCURRENCY"
set +e
"$VENV/bin/python" "$BIN/tau2_cli_sglang.py" run \
  --domain "$DOMAIN" \
  "${TASK_ARGS[@]}" --num-trials "$TRIALS" \
  --max-concurrency "$CONCURRENCY" \
  --agent-llm "$LLM" --agent-llm-args "$LLM_ARGS" \
  --user-llm "$LLM" --user-llm-args "$LLM_ARGS" \
  --max-steps "$MAX_STEPS" --seed 300 \
  --save-to "$SAVE" \
  --log-level WARNING > "$LOG" 2>&1 < /dev/null
EC=$?
set -e
echo "[$(date -Is)] END tau2 exit=$EC log=$LOG result=$SAVE.json"
exit $EC
