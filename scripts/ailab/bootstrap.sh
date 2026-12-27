#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bootstrap.sh   Brings a freshly allocated AiLab worker (or the dev machine) up to a
# working AReaL workspace, then hands over to install.sh + doctor.sh. Idempotent: safe to re-run.
#
# Run it after every pod change. The GPFS workspace itself survives -- checkout, binaries, caches, data all
# live under AREAL_WORKSPACE_ROOT -- but the pod's own state does not: no process survives, so the pueue
# daemon is gone, and /root is a fresh rootfs.
#
#   areal-ssh --raw 'cd /root/phai-data/lgx/Areal && scripts/ailab/bootstrap.sh'
set -euo pipefail
if [ $# -gt 0 ]; then
  echo "bootstrap.sh takes no arguments; got: $*" >&2
  exit 2
fi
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

# 3. Ensure required tools exist either on PATH (e.g. /usr/local/bin on Lium H200 Pods) or in $D/bin.
export PATH="$D/home/.local/bin:$D/bin:$PATH"
missing=
for t in uv uvx pueue pueued; do command -v "$t" >/dev/null 2>&1 || missing="$missing $t"; done
if [ -z "$missing" ]; then
  say OK "tools available: uv uvx pueue pueued"
else
  say FAIL "missing tools:$missing (not in PATH or $D/bin)"
fi

# 4. Verify pueued. On shared DinD Pods (e.g. phai-h200), pod-bootstrap runs a system pueued under
# /root/.local/share/pueue; reuse it instead of starting a conflicting second daemon. On disposable
# AiLab pods, fall back to $D/home/.config/pueue and start $D/bin/pueued.
if [ -S /root/.local/share/pueue/pueue_root.socket ] && [ ! -f "$D/home/.local/share/pueue/shared_secret" ]; then
  if PUEUE_CONFIG_PATH=/root/.config/pueue/pueue.yml XDG_DATA_HOME=/root/.local/share pueue status > /dev/null 2>&1; then
    say OK "system pueued already running (/root/.local/share/pueue)"
  else
    say FAIL "system pueue socket exists at /root/.local/share/pueue but pueue status failed"
  fi
else
  export HOME="$D/home" XDG_CONFIG_HOME="$D/home/.config" XDG_DATA_HOME="$D/home/.local/share"
  if command -v pueued >/dev/null 2>&1; then
    mkdir -p "$XDG_CONFIG_HOME/pueue" "$XDG_DATA_HOME/pueue" /run/areal-pueue
    if [ -s "$XDG_CONFIG_HOME/pueue/pueue.yml" ]; then
      say OK "pueue config $XDG_CONFIG_HOME/pueue/pueue.yml (kept)"
    else
      install -m 644 "$HERE/pueue.yml" "$XDG_CONFIG_HOME/pueue/pueue.yml"
      say OK "pueue config installed from $HERE/pueue.yml"
    fi
    if pueue status > /dev/null 2>&1; then
      say OK "pueued already running"
    else
      pueued --daemonize > /dev/null 2>&1 || true
      sleep 2
      if pueue status > /dev/null 2>&1; then
        say OK "pueued started ($(pueue status 2>/dev/null | head -1))"
      else
        say FAIL "pueued did not come up; run pueued in the foreground to see why"
      fi
    fi
  fi
fi

[ "$rc" = 0 ] || { echo "bootstrap: stopping, fix the FAIL lines above" >&2; exit "$rc"; }
echo "== install =="
exec "$HERE/install.sh"
