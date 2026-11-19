#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bootstrap.sh [--no-codex]   Brings a freshly allocated AiLab worker (or the dev machine) up to a
# working AReaL workspace, then hands over to install.sh + doctor.sh. Idempotent: safe to re-run.
#
# Run it after every pod change. The GPFS workspace itself survives -- checkout, binaries, caches, data all
# live under AREAL_WORKSPACE_ROOT -- but the pod's own state does not: no process survives, so the pueue
# daemon is gone, and /root is a fresh rootfs.
#
#   areal-ssh --raw 'cd /root/phai-data/lgx/Areal && scripts/ailab/bootstrap.sh --no-codex'
#
# --no-codex skips the Codex provider config and its guard hook (passed to install.sh): use it on a worker
# that only runs evaluation or training.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -r "$HERE/workspace.env" ]; then . "$HERE/workspace.env"; fi
: "${AREAL_WORKSPACE_ROOT:?Set AREAL_WORKSPACE_ROOT in workspace.env or environment}"
D="$AREAL_WORKSPACE_ROOT"
rc=0
say() { printf '%-6s %s\n' "$1" "$2"; [ "$1" = FAIL ] && rc=1; return 0; }

echo "== bootstrap $(hostname) =="

# 1. The workspace must be the GPFS one. A pod without the mount looks identical to a wrong landing.
if [ -d "$D/Areal/.git" ]; then
  say OK "workspace $D ($(df -BG --output=avail "$D" | tail -1 | tr -dc 0-9)G free)"
else
  say FAIL "no checkout at $D/Areal: is the GPFS mount present on this pod?"
  exit 1
fi

# 2. The real NVIDIA driver. In the worker's shared rootfs /bin/nvidia-smi and the libnvidia*/libcuda* files
# under /lib/x86_64-linux-gnu are 0-byte placeholders: `nvidia-smi -L` then exits 0 printing nothing, which
# reads as "no GPUs" and is the single most misleading state on a fresh pod. The real driver is at
# /usr/lib/x86_64-linux-gnu, and --query-gpu needs it on LD_LIBRARY_PATH (it is not enough to call
# /usr/bin/nvidia-smi by its full path -- this check reported "no GPU" on a 4-GPU worker until it did).
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
if gpus=$(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) && [ -n "$gpus" ]; then
  say OK "$(printf '%s\n' "$gpus" | wc -l) GPU(s): $(printf '%s\n' "$gpus" | sort -u | tr '\n' ' ')"
else
  say WARN "/usr/bin/nvidia-smi lists no GPU (fine on the dev machine, a problem on a worker)"
fi

# 3. The binaries live in $D/bin on GPFS, so they survive the pod; only their absence is news.
missing=
for t in uv uvx pueue pueued; do [ -x "$D/bin/$t" ] || missing="$missing $t"; done
if [ -z "$missing" ]; then
  say OK "binaries in $D/bin: uv uvx pueue pueued"
else
  say FAIL "missing from $D/bin:$missing -- copy them from another machine; this worker has no egress"
fi

# 4. pueued is a process, so a new pod always starts without one. Its config and state live under
# $D/home on GPFS and survive; the socket is pod-local (see pueue.yml).
export HOME="$D/home" XDG_CONFIG_HOME="$D/home/.config" XDG_DATA_HOME="$D/home/.local/share"
if [ -x "$D/bin/pueued" ]; then
  mkdir -p "$XDG_CONFIG_HOME/pueue" "$XDG_DATA_HOME/pueue" /run/areal-pueue
  if [ -s "$XDG_CONFIG_HOME/pueue/pueue.yml" ]; then
    say OK "pueue config $XDG_CONFIG_HOME/pueue/pueue.yml (kept)"
  else
    install -m 644 "$HERE/pueue.yml" "$XDG_CONFIG_HOME/pueue/pueue.yml"
    say OK "pueue config installed from $HERE/pueue.yml"
  fi
  if "$D/bin/pueue" status > /dev/null 2>&1; then
    say OK "pueued already running"
  else
    "$D/bin/pueued" --daemonize > /dev/null 2>&1 || true
    sleep 2
    if "$D/bin/pueue" status > /dev/null 2>&1; then
      say OK "pueued started ($("$D/bin/pueue" status 2>/dev/null | head -1))"
    else
      say FAIL "pueued did not come up; run $D/bin/pueued in the foreground to see why"
    fi
  fi
fi

[ "$rc" = 0 ] || { echo "bootstrap: stopping, fix the FAIL lines above" >&2; exit "$rc"; }
echo "== install =="
exec "$HERE/install.sh" "$@"
