#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: install.sh   Installs this directory's tooling into the AReaL workspace, then runs doctor.sh.
# Idempotent: overwrites the workspace copies. Run it from the checkout on the machine:
#   cd $AREAL_WORKSPACE_ROOT/Areal && scripts/ailab/install.sh
set -euo pipefail
if [ $# -gt 0 ]; then
  echo "install.sh takes no arguments; got: $*" >&2
  exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
[ -r "$HERE/workspace.env" ] && . "$HERE/workspace.env"
: "${AREAL_WORKSPACE_ROOT:?Set AREAL_WORKSPACE_ROOT in workspace.env or environment}"
D="$AREAL_WORKSPACE_ROOT"
mkdir -p "$D/bin/manifests" "$D/_notes" "$D/tmp" "$D/home/.local/bin" "$D/home/.cache/uv" \
         "$D/_artifacts" "$D/_worktrees" "$D/models" "$D/datasets"
install -m 644 "$HERE/workspace.env" "$D/bin/workspace.env"
install -m 644 "$HERE/lib.sh" "$D/bin/lib.sh"
install -m 644 "$HERE/fetch_model.py" "$D/bin/fetch_model.py"
install -m 644 "$HERE"/manifests/*.json "$D/bin/manifests/" 2>/dev/null || true
install -m 644 "$HERE/pueue.yml" "$D/bin/pueue.yml"
for s in check.sh run-job.sh new-worktree.sh doctor.sh bootstrap.sh serve-local-users.sh checkpoint_stage_sweeper.sh ppo_gdrive_stage_daemon.sh ppo_gdrive_restore.sh; do install -m 755 "$HERE/$s" "$D/bin/$s"; done
install -m 644 "$HERE/AGENTS-workspace.md" "$D/AGENTS.md"

echo "installed into $D"
exec "$D/bin/doctor.sh"
