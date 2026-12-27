#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: check.sh <kind> <args...>   Non-blocking: exit 0 = finished (prints the result), 1 = still running
# (prints one status line), 2 = cannot tell (prints why). WSL `areal-wait` polls it; nothing here sleeps.
#   job <branch> <task>         a detached job wrote EXIT= to <task>/logs/job.txt (see bin/run-job.sh)
#   pueue <id>                  a pueue task left Queued/Running (prints its final status)
. "$(dirname "$0")/lib.sh"
kind=${1:-}; shift || true
case $kind in
  job)
    resolve "$1" 2>/dev/null || { echo "no worktree for $1"; exit 2; }
    out=$ART/$2/logs/job.txt
    [ -f "$out" ] || { echo "no $out"; exit 2; }
    grep -q '^EXIT=' "$out" 2>/dev/null || { echo "running; last: $(tail -n 1 "$out" | cut -c1-160)"; exit 1; }
    tail -n 20 "$out"; exit 0 ;;
  pueue)
    # Query `pueue status --json` across all groups (default, cpu, g0..g7, g01, etc.).
    # Exit 2 on usage/daemon/missing-task errors so areal-wait counts them as "unknown".
    id=${1:-}
    [ -n "$id" ] || { echo "usage: check.sh pueue <id>"; exit 2; }
    command -v pueue >/dev/null 2>&1 || { echo "pueue is not installed"; exit 2; }
    python3 - "$id" <<'PY'
import json, subprocess, sys

tid = sys.argv[1]
proc = subprocess.run(["pueue", "status", "--json"], capture_output=True, text=True)
if proc.returncode != 0:
    print((proc.stderr or proc.stdout).strip() or f"pueue status exit {proc.returncode}")
    sys.exit(2)
try:
    tasks = json.loads(proc.stdout).get("tasks") or {}
except ValueError as exc:
    print(f"invalid pueue json: {exc}")
    sys.exit(2)
task = tasks.get(tid)
if not task:
    print(f"no pueue task {tid}")
    sys.exit(2)
st = task.get("status")
if isinstance(st, dict):
    if "Done" in st:
        res = st["Done"].get("result") if isinstance(st["Done"], dict) else st["Done"]
        print(f"Done:{res}")
        sys.exit(0)
    key = next(iter(st.keys()), "Unknown")
    print(key)
    sys.exit(1 if key in ("Queued", "Running", "Paused", "Stashed", "Locked") else 2)
print(st)
sys.exit(1 if st in ("Queued", "Running", "Paused", "Stashed", "Locked") else 0)
PY
    exit $? ;;
  *) sed -n 3,6p "$0"; exit 2 ;;
esac
