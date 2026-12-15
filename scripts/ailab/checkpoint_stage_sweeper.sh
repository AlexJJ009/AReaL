#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Non-destructive checkpoint sweeper & Google Drive staging queue producer.
#
# Preserves `CHECKPOINT_KEEP` (default 2: `best` + `latest`) checkpoints in-place
# under `<run_root>/checkpoints/.../{default,critic}/` for BOTH Actor (`default`)
# and Critic (`critic`), and moves older completed checkpoints via atomic same-FS
# rename (`os.replace`) into `$STAGING_ROOT/<rel_path>` with a `.READY.json`
# manifest for `ppo_gdrive_stage_daemon.sh` to upload to Google Drive.
#
# Safety gates before staging any checkpoint directory `epoch*globalstep<S>`:
#   1. `config.json` must exist inside `<step_dir>` (never touches an active save).
#   2. Online-eval gate (`REQUIRE_EVAL_EVIDENCE`, default `auto`):
#      When `<run_root>/evidence/online-eval` or `evidence/async-eval` exists
#      (or `REQUIRE_EVAL_EVIDENCE=1`), step `<S>` is NOT staged until a completed
#      eval evidence JSON exists for `<S>` (so online eval finishes before staging).
#   3. On `finalize <run_root>` (after clean training exit), also emits
#      `.COPY_ONLY.json` manifests for the retained in-place `best` and `latest`
#      checkpoints so Google Drive holds all steps (10..160) while GPFS keeps
#      `best` + `latest` ready for immediate evaluation.
#
# Usage:
#   checkpoint_stage_sweeper.sh <sweep-once|finalize|finalize-move> <run_root>
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <sweep-once|finalize|finalize-move> <run_root>" >&2
  exit 2
fi

ACTION="$1"
RUN_ROOT="$2"

case "${ACTION}" in
  sweep-once|finalize|finalize-move) ;;
  *)
    echo "Unknown action: ${ACTION} (expected sweep-once, finalize, or finalize-move)" >&2
    exit 2
    ;;
esac

GPFS_ROOT="${GPFS_ROOT:-/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs}"
PPO_RUNS_ROOT="${PPO_RUNS_ROOT:-${GPFS_ROOT}/lgx/ppo-runs}"
STAGING_ROOT="${STAGING_ROOT:-${PPO_RUNS_ROOT%/}/_gdrive_staging}"
CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-2}"
ACTOR_CHECKPOINT_KEEP="${ACTOR_CHECKPOINT_KEEP:-}"
CRITIC_CHECKPOINT_KEEP="${CRITIC_CHECKPOINT_KEEP:-}"
CHECKPOINT_KEEP_MODE="${CHECKPOINT_KEEP_MODE:-best_latest}"
BEST_METRIC="${BEST_METRIC:-eval/reward_mean}"
REQUIRE_EVAL_EVIDENCE="${REQUIRE_EVAL_EVIDENCE:-auto}"
ACTOR_REQUIRE_EVAL_EVIDENCE="${ACTOR_REQUIRE_EVAL_EVIDENCE:-inherit}"
CRITIC_REQUIRE_EVAL_EVIDENCE="${CRITIC_REQUIRE_EVAL_EVIDENCE:-inherit}"

# Optional per-run override file (allows hot-updating policy for a live training run).
if [[ -f "${RUN_ROOT}/.sweeper.env" ]]; then
  # shellcheck disable=SC1091
  source "${RUN_ROOT}/.sweeper.env"
fi

ACTOR_CHECKPOINT_KEEP="${ACTOR_CHECKPOINT_KEEP:-${CHECKPOINT_KEEP}}"
CRITIC_CHECKPOINT_KEEP="${CRITIC_CHECKPOINT_KEEP:-${CHECKPOINT_KEEP}}"

python3 - "${ACTION}" "${RUN_ROOT}" "${PPO_RUNS_ROOT}" "${STAGING_ROOT}" \
  "${ACTOR_CHECKPOINT_KEEP}" "${CRITIC_CHECKPOINT_KEEP}" \
  "${CHECKPOINT_KEEP_MODE}" "${BEST_METRIC}" \
  "${REQUIRE_EVAL_EVIDENCE}" "${ACTOR_REQUIRE_EVAL_EVIDENCE}" "${CRITIC_REQUIRE_EVAL_EVIDENCE}" <<'PY'
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    action,
    run_root_raw,
    ppo_runs_raw,
    staging_raw,
    actor_keep_raw,
    critic_keep_raw,
    keep_mode,
    best_metric,
    require_eval_mode,
    actor_eval_mode,
    critic_eval_mode,
) = sys.argv[1:12]

run_root = Path(run_root_raw).resolve()
ppo_runs_root = Path(ppo_runs_raw).resolve()
staging_root = Path(staging_raw).resolve()
actor_keep = int(actor_keep_raw)
critic_keep = int(critic_keep_raw)
ckpt_base = run_root / "checkpoints"
if not ckpt_base.is_dir():
    sys.exit(0)

STEP_RE = re.compile(r"^epoch(\d+)epochstep(\d+)globalstep(\d+)$")


def parse_globalstep(name: str) -> int | None:
    m = STEP_RE.match(name)
    return int(m.group(3)) if m else None


# Load completed evaluation / save-completion evidence records.
completed_by_name: dict[str, dict] = {}
has_evidence_dir = False
for sub in ("evidence/online-eval", "evidence/async-eval"):
    ev_dir = run_root / sub
    if not ev_dir.is_dir():
        continue
    has_evidence_dir = True
    for jf in sorted(ev_dir.glob("*.json")):
        try:
            rec = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if rec.get("status") != "completed":
            continue
        if rec.get("online_eval_ran") is False:
            continue
        cname = str(rec.get("checkpoint_name") or "").strip()
        if not cname:
            cpath = str(rec.get("checkpoint_path") or "").rstrip("/")
            cname = Path(cpath).name if cpath else ""
        if cname:
            completed_by_name[cname] = rec

def resolve_eval_gate(mode_str: str) -> bool:
    if mode_str == "inherit":
        mode_str = require_eval_mode
    if mode_str == "1":
        return True
    if mode_str == "0":
        return False
    return has_evidence_dir


enforce_actor_eval_gate = resolve_eval_gate(actor_eval_mode)
enforce_critic_eval_gate = resolve_eval_gate(critic_eval_mode)

# Determine best checkpoint name across completed evidence records.
best_name = ""
if keep_mode == "best_latest" and max(actor_keep, critic_keep) >= 2:
    best_score: float | None = None
    best_ver = -1
    for cname, rec in completed_by_name.items():
        metrics = rec.get("metrics") or {}
        val = metrics.get(best_metric)
        if not isinstance(val, int | float) or isinstance(val, bool):
            continue
        score = float(val)
        ver = int(rec.get("step_num") or rec.get("version") or 0)
        if best_score is None or score > best_score or (score == best_score and ver > best_ver):
            best_score = score
            best_ver = ver
            best_name = cname

try:
    rel_run = run_root.relative_to(ppo_runs_root)
    parts = rel_run.parts
    study_name = parts[0] if len(parts) >= 2 else "default-study"
    arm_name = parts[1] if len(parts) >= 2 else parts[0]
except ValueError:
    study_name = run_root.parent.name
    arm_name = run_root.name


def rel_to_runs_root(p: Path) -> str:
    try:
        return p.resolve().relative_to(ppo_runs_root).as_posix()
    except ValueError:
        return f"{study_name}/{arm_name}/" + p.resolve().relative_to(run_root).as_posix()


def write_manifest(manifest_path: Path, payload: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name("." + manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)


if action == "finalize-move" and arm_name.startswith(("warmup-", "mixed-warmup-")):
    print(
        f"[stage-sweeper] SKIP finalize-move for warmup arm: {study_name}/{arm_name}",
        flush=True,
    )
    sys.exit(0)

for engine_dir in sorted(ckpt_base.rglob("*")):
    if not engine_dir.is_dir() or engine_dir.name not in ("default", "critic"):
        continue
    engine_role = engine_dir.name
    role_keep = critic_keep if engine_role == "critic" else actor_keep
    role_eval_gate = (
        enforce_critic_eval_gate if engine_role == "critic" else enforce_actor_eval_gate
    )
    entries: list[tuple[int, Path]] = []
    for child in engine_dir.iterdir():
        if not child.is_dir():
            continue
        gs = parse_globalstep(child.name)
        if gs is None:
            continue
        # Never touch an incomplete checkpoint still being written.
        if not (child / "config.json").is_file():
            continue
        entries.append((gs, child))
    entries.sort(key=lambda x: x[0])

    if action in ("sweep-once", "finalize"):
        keep_names: set[str] = set()
        if role_keep <= 0:
            keep_names = set()
        elif len(entries) <= role_keep:
            keep_names = {p.name for _, p in entries}
        else:
            present_names = {p.name for _, p in entries}
            if best_name and best_name in present_names and role_keep >= 2:
                keep_names.add(best_name)
            for _, p in reversed(entries):
                if len(keep_names) >= role_keep:
                    break
                keep_names.add(p.name)

        for gs, cdir in entries:
            cname = cdir.name
            if cname in keep_names:
                continue
            if role_eval_gate and cname not in completed_by_name:
                # Wait until evaluation completes for this checkpoint step.
                continue

            rel_path = rel_to_runs_root(cdir)
            staged_dir = staging_root / rel_path
            ready_manifest = staging_root / f"{rel_path}.READY.json"
            staged_dir.parent.mkdir(parents=True, exist_ok=True)
            if staged_dir.exists():
                # Avoid collision if a stale staged folder already exists.
                continue
            os.replace(cdir, staged_dir)
            rec = completed_by_name.get(cname) or {}
            write_manifest(
                ready_manifest,
                {
                    "mode": "move",
                    "study": study_name,
                    "arm": arm_name,
                    "engine": engine_role,
                    "checkpoint_name": cname,
                    "global_step": gs,
                    "step_num": gs + 1,
                    "is_best": bool(best_name and cname == best_name),
                    "rel_path": rel_path,
                    "orig_path": str(cdir),
                    "staged_path": str(staged_dir),
                    "run_root": str(run_root),
                    "metrics": rec.get("metrics") or {},
                    "staged_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            print(
                f"[stage-sweeper] STAGED ({engine_role}): {cname} -> {staged_dir}",
                flush=True,
            )

    if action in ("finalize", "finalize-move"):
        # Re-scan retained in-place checkpoints:
        # - `finalize`: queue non-destructive COPY_ONLY backups (retained on GPFS).
        # - `finalize-move`: queue race-free MOVE_INPLACE archive (daemon verifies
        #   on Google Drive and deletes GPFS copy after all evaluations finish).
        retained: list[tuple[int, Path]] = []
        for child in engine_dir.iterdir():
            if not child.is_dir():
                continue
            gs = parse_globalstep(child.name)
            if gs is not None and (child / "config.json").is_file():
                retained.append((gs, child))
        retained.sort(key=lambda x: x[0])
        latest_name = retained[-1][1].name if retained else ""
        is_move = action == "finalize-move"
        for gs, cdir in retained:
            cname = cdir.name
            if not is_move and role_eval_gate and cname not in completed_by_name:
                continue
            synced_marker = engine_dir / f".SYNCED_GDRIVE_{cname}.txt"
            rel_path = rel_to_runs_root(cdir)
            if is_move:
                manifest = staging_root / f"{rel_path}.MOVE_INPLACE.json"
                if manifest.is_file():
                    continue
                mode_str = "move_inplace"
                tag_str = "MOVE_INPLACE"
            else:
                manifest = staging_root / f"{rel_path}.COPY_ONLY.json"
                if synced_marker.is_file() or manifest.is_file():
                    continue
                mode_str = "copy_only"
                tag_str = "COPY_ONLY"
            rec = completed_by_name.get(cname) or {}
            write_manifest(
                manifest,
                {
                    "mode": mode_str,
                    "study": study_name,
                    "arm": arm_name,
                    "engine": engine_role,
                    "checkpoint_name": cname,
                    "global_step": gs,
                    "step_num": gs + 1,
                    "is_best": bool(best_name and cname == best_name),
                    "is_latest": bool(cname == latest_name),
                    "rel_path": rel_path,
                    "orig_path": str(cdir),
                    "staged_path": str(cdir),
                    "run_root": str(run_root),
                    "metrics": rec.get("metrics") or {},
                    "staged_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            print(
                f"[stage-sweeper] QUEUED {tag_str} ({engine_role}): {cname}",
                flush=True,
            )
PY
