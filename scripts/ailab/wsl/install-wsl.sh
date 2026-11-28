#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: install-wsl.sh   Installs AReaL's WSL entry scripts into ~/.local/bin and syncs
# scripts/ailab/workspace.env to ~/.config/areal-ailab/workspace.env so areal-ssh reads the
# single declared dev hostname and remote workspace root. Idempotent.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
AILAB_DIR=$(cd -- "$HERE/.." && pwd)
BIN_DIR="${HOME}/.local/bin"
CFG_DIR="${HOME}/.config/areal-ailab"

mkdir -p "$BIN_DIR" "$CFG_DIR"
for tool in areal-ssh areal-wait areal-codex; do
  install -m 755 "$HERE/$tool" "$BIN_DIR/$tool"
done
install -m 644 "$AILAB_DIR/workspace.env" "$CFG_DIR/workspace.env"

echo "installed areal-{ssh,wait,codex} -> $BIN_DIR"
echo "installed workspace.env -> $CFG_DIR/workspace.env"
