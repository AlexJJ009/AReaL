#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: doctor.sh [--role dev|gpu]   Checks the workspace before a long job: one line per item,
# non-zero exit if any FAIL. Role defaults to `dev` when hostname matches $AREAL_DEV_HOSTNAME, else
# `gpu`. AREAL_SKIP_CODEX=1 drops the Codex items (config, model endpoint, code-mode host) on a
# machine that does not run remote Codex; everything else is still checked.
# The model endpoint is whatever $CODEX_HOME/config.toml declares: the CPA runs on the dev machine, so a job
# on the GPU worker must point at the dev machine's DNS name, not loopback (see scripts/ailab/README.md).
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
skip_codex=${AREAL_SKIP_CODEX:-0}
say() { printf '%-6s %s\n' "$1" "$2"; [ "$1" = FAIL ] && rc=1; return 0; }

say OK "host $(hostname) (role=$role)"

[ -d "$REPO/.git" ] && say OK "checkout $REPO" || say FAIL "checkout missing: $REPO"
if [ -d "$REPO/.git" ]; then
  say OK "HEAD $(git -C "$REPO" rev-parse --short=8 HEAD) on $(git -C "$REPO" rev-parse --abbrev-ref HEAD), $(git -C "$REPO" status --porcelain | wc -l) uncommitted files"
fi
files="bin/lib.sh bin/dispatch.sh bin/check.sh bin/run-job.sh bin/new-worktree.sh bin/codex-hooks/guard.py AGENTS.md"
[ "$skip_codex" = 1 ] || files="$files home/.codex-cpa/config.toml home/.codex-cpa/hooks.json"
for f in $files; do
  [ -s "$D/$f" ] && say OK "$f" || say FAIL "missing $f"
done
tools="uv git python3"; [ "$skip_codex" = 1 ] || tools="$tools codex"
for t in $tools; do
  command -v "$t" > /dev/null && say OK "tool $t -> $(command -v "$t")" || say FAIL "tool $t not on PATH"
done
# The model endpoint is declared once, in the Codex config; doctor reads it instead of carrying a copy.
if [ "$skip_codex" = 1 ]; then say SKIP "Codex config, model endpoint and code-mode host (AREAL_SKIP_CODEX=1)"; else
base=$(sed -n 's/^ *base_url *= *"\(.*\)" *$/\1/p' "$CODEX_HOME/config.toml" 2>/dev/null | head -1)
if [ -z "$base" ]; then
  say FAIL "no base_url in $CODEX_HOME/config.toml"
else
  code=$(curl -s -o /dev/null -m 10 --noproxy '*' -w '%{http_code}' "$base/models" || true)
  [ "$code" = 401 ] && say OK "model endpoint $base enforces auth (401 without key)" \
    || say FAIL "model endpoint $base returned $code (expected 401)"
fi
# codex 0.169 spawns codex-code-mode-host from its own release directory; a lone copied binary runs but every
# tool call fails ("host executable was not found", 2026-11-14).
if command -v codex > /dev/null; then
  host=$(dirname "$(readlink -f "$(command -v codex)")")/codex-code-mode-host
  [ -x "$host" ] && say OK "codex code-mode host $host" || say FAIL "missing $host: install the whole codex release dir"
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
