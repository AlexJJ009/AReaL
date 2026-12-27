# SPDX-License-Identifier: Apache-2.0
# Sourced by bin/*. Environment of the AReaL workspace, and resolve <branch> -> WT / ART.
#
# Layout under D=$AREAL_WORKSPACE_ROOT: Areal/ (primary checkout), _worktrees/<slug>,
# _artifacts/<slug>, _notes/, bin/ (this tooling, installed by scripts/ailab/install.sh),
# home/ (HOME for our jobs: caches), tmp/, and the workspace data: benchmark/,
# datasets/, models/, eval-runs/, sglang-qwen38-serve/ (the serving stack, off limits).
_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -r "$_DIR/workspace.env" ] && . "$_DIR/workspace.env"
: "${AREAL_WORKSPACE_ROOT:?Set AREAL_WORKSPACE_ROOT in workspace.env or environment}"
export D="$AREAL_WORKSPACE_ROOT"
export HOME=$D/home
export XDG_CACHE_HOME=$HOME/.cache XDG_STATE_HOME=$HOME/.local/state XDG_CONFIG_HOME=$HOME/.config
# On shared Pods (e.g. Lium DinD H200) pueued runs as root under /root/.config/pueue and
# /root/.local/share/pueue rather than $D/home. Point pueue at the system daemon whenever the
# workspace has no dedicated pueue secret of its own.
if [ ! -f "$HOME/.local/share/pueue/shared_secret" ] && [ -S /root/.local/share/pueue/pueue_root.socket ]; then
  export PUEUE_CONFIG_PATH="${PUEUE_CONFIG_PATH:-/root/.config/pueue/pueue.yml}"
  export XDG_DATA_HOME="${XDG_DATA_HOME:-/root/.local/share}"
fi
# uv's cache and interpreter directory come from workspace.env when it declares them (they
# belong on GPFS, so venvs work from both machines); the fallback keeps older copies working.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
if [ -n "${UV_PYTHON_INSTALL_DIR:-}" ]; then export UV_PYTHON_INSTALL_DIR; fi
REPO=$D/Areal
NOTES=$D/_notes
export TMPDIR=$D/tmp
export PATH=$HOME/.local/bin:$D/bin:$PATH
# Drivers (2026-11-18): in the GPU worker's shared rootfs the libnvidia*/libcuda* files under
# /lib/x86_64-linux-gnu and /bin/nvidia-smi are 0-byte placeholders; the real driver is mounted at
# /usr/lib/x86_64-linux-gnu, so CUDA only sees the cards with that directory searched first, and
# nvidia-smi must be called as /usr/bin/nvidia-smi.
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export UV_USE_IO_URING=0
# Network (2026-11-28): the GPU worker reaches no public host and not the platform proxy; when the
# shared phai-relay services are running on the dev machine ($AREAL_DEV_DNS), dependencies come from
# Nexus (:$AREAL_NEXUS_PORT) and outside traffic from the egress relay (:$AREAL_EGRESS_RELAY_PORT).
# The dev machine itself exits through httpproxy-headless.kubebrain.svc.pjlab.local:3128. Set a proxy
# per command, not here, so cluster addresses stay direct.
export AREAL_DEV_HOSTNAME="${AREAL_DEV_HOSTNAME:-zhangzhixia}"
export AREAL_DEV_DNS="${AREAL_DEV_DNS:-zhangzhixia.shangjunlin.ailab-llmagent.svc.pjlab.local}"
export AREAL_EGRESS_PROXY="http://${AREAL_DEV_DNS}:${AREAL_EGRESS_RELAY_PORT:-23787}"
export no_proxy=localhost,127.0.0.1,::1,.pjlab.local,.pjlab.org.cn NO_PROXY=localhost,127.0.0.1,::1,.pjlab.local,.pjlab.org.cn
# Default working directory: the Areal checkout, not the workspace parent.
cd "$REPO"

# resolve <branch>  ->  sets WT (its worktree) and ART (_artifacts/<slug>, created if missing)
# The slug is always the branch name with / -> -, including for the primary checkout (Areal/).
resolve() {
  WT=$(git -C "$REPO" worktree list --porcelain | awk -v b="refs/heads/$1" '/^worktree /{w=substr($0,10)} $0=="branch "b{print w}')
  if [ -z "$WT" ]; then echo "no worktree for branch $1; create it with bin/new-worktree.sh" >&2; return 1; fi
  local slug=${1//\//-}
  ART=$D/_artifacts/$slug
  mkdir -p "$ART"
}
