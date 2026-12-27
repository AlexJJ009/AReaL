#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: doctor.sh [--role dev|gpu]   Checks the workspace before a long job: one line per item,
# non-zero exit if any FAIL. Role defaults to `dev` when hostname matches $AREAL_DEV_HOSTNAME, else
# `gpu`.
set -u
. "$(dirname "$0")/lib.sh"
rc=0
role=auto
while [ $# -gt 0 ]; do
  case $1 in
    --role) role=$2; shift 2 ;;
    *) echo "usage: doctor.sh [--role dev|gpu]" >&2; exit 2 ;;
  esac
done
if [ "$role" = auto ]; then
  if [ "$(hostname)" = "${AREAL_DEV_HOSTNAME:-}" ]; then role=dev; else role=gpu; fi
fi
say() { printf '%-6s %s\n' "$1" "$2"; [ "$1" = FAIL ] && rc=1; return 0; }

say OK "host $(hostname) (role=$role)"

[ -d "$REPO/.git" ] && say OK "checkout $REPO" || say FAIL "checkout missing: $REPO"
if [ -d "$REPO/.git" ]; then
  say OK "HEAD $(git -C "$REPO" rev-parse --short=8 HEAD) on $(git -C "$REPO" rev-parse --abbrev-ref HEAD), $(git -C "$REPO" status --porcelain | wc -l) uncommitted files"
fi
files="bin/lib.sh bin/check.sh bin/run-job.sh bin/new-worktree.sh AGENTS.md"
for f in $files; do
  [ -s "$D/$f" ] && say OK "$f" || say FAIL "missing $f"
done
tools="uv git python3 pueue"
for t in $tools; do
  command -v "$t" > /dev/null && say OK "tool $t -> $(command -v "$t")" || say FAIL "tool $t not on PATH"
done
if [ "$role" != dev ] && command -v pueue > /dev/null; then
  if pueue status > /dev/null 2>&1; then
    say OK "pueued reachable"
  else
    say WARN "pueued not reachable (check PUEUE_CONFIG_PATH/XDG_DATA_HOME or run bootstrap.sh)"
  fi
fi
# The real driver is at /usr/lib/x86_64-linux-gnu; /bin/nvidia-smi in the worker's rootfs is a 0-byte stub.
if [ "$role" = dev ]; then
  say SKIP "GPUs (role=dev; training and evaluation run on the GPU worker)"
  relay_port=${AREAL_EGRESS_RELAY_PORT:-23787}
  if ss -tln 2>/dev/null | grep -q ":${relay_port}\b"; then
    say OK "dev egress relay listening on :${relay_port}"
  else
    say WARN "dev egress relay :${relay_port} not listening (owned by phai-relay; GPU workers cannot reach external APIs until started)"
  fi
else
  gpus=$(/usr/bin/nvidia-smi --query-gpu=name,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')
  [ -n "$gpus" ] && say OK "gpus: $gpus" || say FAIL "/usr/bin/nvidia-smi shows no GPU"
fi
free=$(df -BG --output=avail "$D" | tail -1 | tr -dc 0-9)
[ "$free" -ge 40 ] && say OK "free space ${free}G" || say FAIL "free space ${free}G below the 40G floor"
exit $rc
