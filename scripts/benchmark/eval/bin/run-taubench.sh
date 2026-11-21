#!/usr/bin/env bash
# Official τ²-bench (tau2 1.0.1, sierra-research@b7ea907 -- the revision AReaL pins in
# examples/tau2/contracts.py) against an existing OpenAI-compatible endpoint. By default the
# agent, the user simulator and the NL-assertions judge all talk to $SGLANG_ENDPOINT through
# litellm's openai provider; nothing is served locally and no paid API is reachable from here.
#
# Optionally, the user simulator alone can be pointed at a second, remote OpenAI-compatible
# model (e.g. DeepSeek/GLM/Kimi on Volcano Ark) while the agent and the judge keep talking to the
# local endpoint. See USER_SIM_* below and README.md. The split uses litellm's own
# `"os.environ/<VAR>"` kwarg resolution (litellm/utils.py, the `client` decorator around
# `completion()`) so the remote key is exported to the environment and never appears in argv.
#
# Usage: run-taubench.sh <domain> <label> [NUM_TASKS|all] [TRIALS]
# Env: SGLANG_ENDPOINT, SGLANG_MODEL, CONCURRENCY, MAX_STEPS, TAU2_DATA_DIR, RUN_DIR
#      TASK_SPLIT (optional, e.g. `base` for the domain's official split; see below)
#      USER_SIM_ALIAS, USER_SIM_MODEL, USER_SIM_BASE_URL, USER_SIM_KEY_ENV_FILE, USER_SIM_KEY_ENV,
#      USER_SIM_MAX_TOKENS, USER_SIM_TEMPERATURE (optional, see README.md)
#      DRY_RUN=1 prints the resolved tau2 argv (no secret ever appears in it) and exits without
#      invoking tau2.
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

# Optional split user simulator: a remote model takes --user-llm/--user-llm-args while the agent
# (above) and TAU2_JUDGE_MODEL (above, untouched) stay on the local endpoint. Unset USER_SIM_ALIAS
# and USER_SIM_LLM/USER_SIM_LLM_ARGS fall back to $LLM/$LLM_ARGS -- the resolved argv is
# byte-identical to before this feature existed.
USER_SIM_ALIAS=${USER_SIM_ALIAS:-}
if [ -n "$USER_SIM_ALIAS" ]; then
  USER_SIM_MODEL=${USER_SIM_MODEL:?set USER_SIM_MODEL, the provider model id, when USER_SIM_ALIAS is set}
  USER_SIM_BASE_URL=${USER_SIM_BASE_URL:?set USER_SIM_BASE_URL (plain base, as you would set OPENAI_API_BASE) when USER_SIM_ALIAS is set}
  USER_SIM_KEY_ENV_FILE=${USER_SIM_KEY_ENV_FILE:?set USER_SIM_KEY_ENV_FILE (a dotenv file holding the key) when USER_SIM_ALIAS is set}
  USER_SIM_KEY_ENV=${USER_SIM_KEY_ENV:?set USER_SIM_KEY_ENV (the variable name inside USER_SIM_KEY_ENV_FILE) when USER_SIM_ALIAS is set}
  USER_SIM_MAX_TOKENS=${USER_SIM_MAX_TOKENS:-8192}
  USER_SIM_TEMPERATURE=${USER_SIM_TEMPERATURE:-0.0}
  # Source in a subshell so only the one named variable escapes, never the rest of the file's env.
  USER_SIM_KEY=$(set -a; . "$USER_SIM_KEY_ENV_FILE"; set +a; printf '%s' "${!USER_SIM_KEY_ENV:-}")
  if [ -z "$USER_SIM_KEY" ]; then
    echo "USER_SIM_KEY_ENV=$USER_SIM_KEY_ENV not found (or empty) in USER_SIM_KEY_ENV_FILE=$USER_SIM_KEY_ENV_FILE" >&2
    exit 1
  fi
  # Exported for litellm's own "os.environ/<VAR>" resolution inside completion() -- the value
  # referenced in --user-llm-args below is the variable name, never the secret itself.
  export USER_SIM_API_KEY=$USER_SIM_KEY
  USER_SIM_LLM=$USER_SIM_ALIAS
  USER_SIM_LLM_ARGS=$(printf '{"temperature": %s, "max_tokens": %s, "api_base": "%s", "api_key": "os.environ/USER_SIM_API_KEY"}' \
    "$USER_SIM_TEMPERATURE" "$USER_SIM_MAX_TOKENS" "$USER_SIM_BASE_URL")
else
  USER_SIM_LLM=$LLM
  USER_SIM_LLM_ARGS=$LLM_ARGS
fi

# --num-tasks defaults to None in the CLI, which means every task in the domain; "all" omits it.
# Optional official split: TASK_SPLIT=<key> restricts the run to the task ids the domain's
# split_tasks.json lists under that key. It is a no-op for airline (default task set 50 ==
# base 50) and retail (114 == 114), and only bites on telecom, whose default task set is the
# 2285-task pool rather than the 114-task official base. Composes with NUM_TASKS: tau2 filters
# to these ids first and then takes the first NUM_TASKS of them.
TASK_SPLIT=${TASK_SPLIT:-}
TASK_ARGS=()
if [ -n "$TASK_SPLIT" ]; then
  SPLIT_FILE=$TAU2_DATA_DIR/tau2/domains/${DOMAIN%%_*}/split_tasks.json
  mapfile -t SPLIT_IDS < <("$VENV/bin/python" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))[sys.argv[2]]))' "$SPLIT_FILE" "$TASK_SPLIT")
  # Process substitution hides the reader'"'"'s exit status from set -e, so an unreadable file or
  # an unknown key surfaces here as an empty array rather than as a failed command.
  if [ "${#SPLIT_IDS[@]}" -eq 0 ]; then
    echo "TASK_SPLIT=$TASK_SPLIT resolved to no task ids in $SPLIT_FILE" >&2
    exit 1
  fi
  TASK_ARGS=(--task-ids "${SPLIT_IDS[@]}")
fi
[ "$NUM_TASKS" = all ] || TASK_ARGS+=(--num-tasks "$NUM_TASKS")

SAVE=$OUT/${DOMAIN}_${LABEL}
LOG=$OUT/logs/${DOMAIN}_${LABEL}.log
rm -f "$SAVE.json"

CMD=(
  "$VENV/bin/python" "$BIN/tau2_cli_sglang.py" run
  --domain "$DOMAIN"
  "${TASK_ARGS[@]}" --num-trials "$TRIALS"
  --max-concurrency "$CONCURRENCY"
  --agent-llm "$LLM" --agent-llm-args "$LLM_ARGS"
  --user-llm "$USER_SIM_LLM" --user-llm-args "$USER_SIM_LLM_ARGS"
  --max-steps "$MAX_STEPS" --seed 300
  --save-to "$SAVE"
  --log-level WARNING
)

if [ "${DRY_RUN:-0}" != 0 ]; then
  echo "[dry-run] agent-llm=$LLM user-llm=$USER_SIM_LLM"
  echo "[dry-run] tau2 argv (no secret value ever appears here; a real key is only reachable"
  echo "[dry-run] via the USER_SIM_API_KEY env var, resolved by litellm's completion() call):"
  printf '  %q\n' "${CMD[@]}"
  exit 0
fi

echo "[$(date -Is)] START endpoint=$ENDPOINT model=$LLM domain=$DOMAIN tasks=$NUM_TASKS trials=$TRIALS conc=$CONCURRENCY user_llm=$USER_SIM_LLM"
set +e
"${CMD[@]}" > "$LOG" 2>&1 < /dev/null
EC=$?
set -e
echo "[$(date -Is)] END tau2 exit=$EC log=$LOG result=$SAVE.json"
exit $EC
