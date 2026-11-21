#!/usr/bin/env bash
# run-all.sh: the whole evaluation against one locally served profile, τ²-bench and AgentNoiseBench
# in parallel, with per-job timings and a wall-clock total.
#
# Usage: run-all.sh <profile> [alias]
# Env knobs (defaults in brackets):
#   TAU2_DOMAINS [airline retail telecom]  TAU2_TASKS [all]  TAU2_TRIALS [4]  TAU2_CONC [64]
#   NB_DOMAINS   [airline retail telecom]  NB_TASKS   [15]   NB_TRIALS   [1]  NB_CONC   [15]
#   NB_PARALLEL [8]   the number of noise conditions in flight at once
#   TASK_SPLIT  [base]  the split_tasks.json key each domain is restricted to; empty = whole set
#
# A domain may carry its own task count as <domain>:<n>, which overrides TAU2_TASKS/NB_TASKS for it.
# TASK_SPLIT defaults to the official `base` split. It is a no-op for airline and retail, whose
# default task sets already are their base splits (50 and 114). It matters for telecom: this data
# package ships the full generated pool (2285 tasks), whose first 114 -- what the old
# `telecom:114` default took -- are all [mobile_data_issue] and overlap the official 114-task base
# by 16, so no telecom number taken that way is comparable to a published one.
#
# The endpoint and the served name come from the serve profile itself (serve.env + profiles/<p>.env),
# so the evaluation cannot be pointed at a different model than the one running. Every model call --
# agent, user simulator, NL judge, noise generator, deviation audit -- goes to that endpoint; no
# external API is contacted, and the worker has no egress anyway.
set -euo pipefail
SERVE_BIN=${SERVE_BIN:-/root/phai-data/lgx/sglang-qwen38-serve/bin}
BIN=$(cd "$(dirname "$0")" && pwd)
# The scripts live in the repository; the run directory is where the outputs go and must be
# outside it (the workspace convention: $AREAL_WORKSPACE_ROOT/eval-runs/<date>-<name>).
RUN_DIR=${RUN_DIR:?set RUN_DIR to the run output directory, e.g. \$D/eval-runs/<date>-<name>}
PROFILE=${1:?usage: run-all.sh <profile> [alias]}
ALIAS=${2:-$PROFILE}

eval "$(PROFILE=$PROFILE bash -c '. "$0/serve.env"; printf "SGLANG_MODEL=%q\nGATEWAY_PORT=%q\n" "$SERVED_MODEL_NAME" "$GATEWAY_PORT"' "$SERVE_BIN")"
export SGLANG_MODEL MODEL_ALIAS=$ALIAS
export SGLANG_ENDPOINT=${SGLANG_ENDPOINT:-http://127.0.0.1:$GATEWAY_PORT}

export TASK_SPLIT=${TASK_SPLIT-base}
TAU2_DOMAINS=${TAU2_DOMAINS:-airline retail telecom}
TAU2_TASKS=${TAU2_TASKS:-all} TAU2_TRIALS=${TAU2_TRIALS:-4} TAU2_CONC=${TAU2_CONC:-64}
NB_DOMAINS=${NB_DOMAINS:-airline retail telecom}
NB_TASKS=${NB_TASKS:-15} NB_TRIALS=${NB_TRIALS:-1} NB_CONC=${NB_CONC:-15}
NB_PARALLEL=${NB_PARALLEL:-8}

split_domain() {  # split_domain <entry> <default tasks>; sets DOM and DOM_TASKS
  DOM=${1%%:*}
  DOM_TASKS=${1#*:}
  [ "$DOM_TASKS" != "$1" ] || DOM_TASKS=$2
}

# The 12 conditions of the NoiseBench matrix, one noise axis at a time: the clean baseline, the five
# tool-response injectors, and the six user-simulator noise branches. 'others'/'original' are the
# no-noise values of each axis (tau2 cli.py: --noise_category, --user-noise).
CONDITIONS=(
  "clean:others:original"
  "tool_wrong:wrong:original"
  "tool_fault:fault:original"
  "tool_induce:induce:original"
  "tool_redundant:redundant:original"
  "tool_incomplete:incomplete:original"
  "user_ambiguity:others:ambiguity"
  "user_topic_shift:others:topic_shift"
  "user_conflict:others:conflict"
  "user_redundancy:others:redundancy"
  "user_boundary:others:boundary"
  "user_cognition:others:cognition"
)

TIMING=$RUN_DIR/timings.tsv
mkdir -p "$RUN_DIR/taubench/logs" "$RUN_DIR/noisebench/logs"
[ -s "$TIMING" ] || printf 'bench\tjob\tstart\tend\tseconds\texit\n' > "$TIMING"
START=$(date +%s)
echo "[$(date -Is)] evaluation START profile=$PROFILE model=$SGLANG_MODEL endpoint=$SGLANG_ENDPOINT"

record() {  # record <bench> <job> <start-epoch> <exit>
  local s=$3 e; e=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$(date -Is -d "@$s")" "$(date -Is -d "@$e")" "$((e - s))" "$4" >> "$TIMING"
}

run_tau2() {  # run_tau2 <domain> <tasks>
  local s; s=$(date +%s); local ec=0
  CONCURRENCY=$TAU2_CONC bash "$BIN/run-taubench.sh" "$1" "official_t${TAU2_TRIALS}" "$2" "$TAU2_TRIALS" || ec=$?
  record taubench "$1(n=$2,t=$TAU2_TRIALS)" "$s" "$ec"
}

run_nb() {  # run_nb <domain> <name> <noise_category> <user_noise> <tasks>
  local s; s=$(date +%s); local ec=0
  CONCURRENCY=$NB_CONC bash "$BIN/run-noisebench.sh" "$1" "$2" "$3" "$4" "$5" "$NB_TRIALS" || ec=$?
  record noisebench "$1/$2" "$s" "$ec"
}

# τ²-bench: one process per domain, all at once.
tau2_count=0
for d in $TAU2_DOMAINS; do
  split_domain "$d" "$TAU2_TASKS"
  run_tau2 "$DOM" "$DOM_TASKS" &
  tau2_count=$((tau2_count + 1))
done

# NoiseBench: the full 12-condition matrix per domain, NB_PARALLEL conditions in flight.
for d in $NB_DOMAINS; do
  split_domain "$d" "$NB_TASKS"
  for c in "${CONDITIONS[@]}"; do
    IFS=: read -r name cat usr <<<"$c"
    while [ "$(jobs -rp | wc -l)" -ge "$((NB_PARALLEL + tau2_count))" ]; do wait -n || true; done
    run_nb "$DOM" "$name" "$cat" "$usr" "$DOM_TASKS" &
  done
done

wait || true
END=$(date +%s)
echo "[$(date -Is)] evaluation END wall_clock=$((END - START))s ($(( (END - START) / 60 ))m)"
record total all "$START" 0
column -t -s $'\t' "$TIMING"
