#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: check.sh <kind> <args...>   Non-blocking: exit 0 = finished (prints the result), 1 = still running
# (prints one status line), 2 = cannot tell (prints why). WSL `areal-wait` polls it; nothing here sleeps.
#   codex <branch> <task>       Codex task finished: dispatch gone and logs/codex-last.txt present
#   job <branch> <task>         a detached job wrote EXIT= to <task>/logs/job.txt (see bin/run-job.sh)
#   pueue <id>                  a pueue task left Queued/Running (prints its final status)
. "$(dirname "$0")/lib.sh"
kind=${1:-}; shift || true
case $kind in
  codex)
    resolve "$1" 2>/dev/null || { echo "no worktree for $1"; exit 2; }
    TD=$ART/$2; log=$TD/logs/codex
    pid=$(cat "$TD/logs/dispatch.pid" 2>/dev/null)
    # The pid file is written by areal-codex; the cmdline check keeps a reused pid from reading as running.
    if [ -n "$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "dispatch.sh $1 $2 "; then
      echo "running; events $(( $(date +%s) - $(stat -c %Y "$log-events.jsonl" 2>/dev/null || echo 0) ))s ago"; exit 1
    fi
    [ -s "$log-last.txt" ] || { echo "exited without last.txt"; tail -n 5 "$log-stderr.txt" "$TD/logs/dispatch.txt" 2>/dev/null; exit 2; }
    cat "$log-last.txt"; exit 0 ;;
  job)
    resolve "$1" 2>/dev/null || { echo "no worktree for $1"; exit 2; }
    out=$ART/$2/logs/job.txt
    [ -f "$out" ] || { echo "no $out"; exit 2; }
    grep -q '^EXIT=' "$out" 2>/dev/null || { echo "running; last: $(tail -n 1 "$out" | cut -c1-160)"; exit 1; }
    tail -n 20 "$out"; exit 0 ;;
  pueue)
    # Every heavy job in this workspace is queued, but areal-wait had no kind for
    # one, so each session hand-rolled a poller. `pueue wait` cannot be used over
    # areal-ssh either: the session is capped at 100s.
    # Exit 2, not the 1 that `${1:?}` would give: areal-wait reads 1 as "still
    # running" and would poll a usage error until its timeout.
    id=${1:-}
    [ -n "$id" ] || { echo "usage: check.sh pueue <id>"; exit 2; }
    command -v pueue >/dev/null 2>&1 || { echo "pueue is not installed (new pod needs bootstrap.sh)"; exit 2; }
    st=$(pueue status --group default 2>/dev/null | awk -v id="$id" '$1 == id {print $2; found=1} END {exit !found}') \
      || { echo "no pueue task $id"; exit 2; }
    case $st in
      Queued|Running|Paused) echo "$st"; exit 1 ;;
      *) echo "$st"; exit 0 ;;
    esac ;;
  *) sed -n 3,7p "$0"; exit 2 ;;
esac
