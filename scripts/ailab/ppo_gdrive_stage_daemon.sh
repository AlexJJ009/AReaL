#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Continuous Google Drive checkpoint offload daemon (for phai-dev-lgx / egress hosts).
#
# Watches `$STAGING_ROOT` for `.READY.json` (evicted step checkpoints moved out of
# active training dirs after online eval) and `.COPY_ONLY.json` (in-place `best` /
# `latest` checkpoints backed up on finalize without deleting from GPFS).
#
# Supports BOTH Actor (`default/`) and Critic (`critic/`) checkpoints:
#   1. Computes SHA256 checksums -> `$STATE_DIR/checksums/<safe_id>.sha256`
#   2. Uploads via `gd put` (`gdrive:research/multi-user-ppo/runs/<rel_path>`)
#   3. Verifies via `gd rclone check --one-way` (refuses local deletion on failure!)
#   4. Uploads `.sha256` + updates `$STATE_DIR/moved.tsv`
#   5. For `move`: deletes staged GPFS folder + writes `.ARCHIVED_<step>.txt` breadcrumb
#      For `copy_only`: keeps in-place GPFS folder + writes `.SYNCED_GDRIVE_<step>.txt`
#   6. Regenerates `<run_root>/README.md` checkpoint index (with scores, locations,
#      and one-line restore commands) and syncs it to Google Drive.
#
# Usage:
#   ppo_gdrive_stage_daemon.sh [--daemon] [--interval SEC] [--once] [--dry-run] [--transfers N] [--workers N] [--relay NAME]
set -euo pipefail

GD_BIN="${GD_BIN:-}"
if [[ -z "${GD_BIN}" ]]; then
  if [[ -x "/usr/local/bin/gd" ]]; then
    GD_BIN="/usr/local/bin/gd"
  elif [[ -x "${HOME}/.local/bin/gd" ]]; then
    GD_BIN="${HOME}/.local/bin/gd"
  else
    GD_BIN="gd"
  fi
fi

GPFS_ROOT="${GPFS_ROOT:-/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs}"
LOCAL_ROOT="${LOCAL_ROOT:-${GPFS_ROOT}/lgx/ppo-runs}"
STAGING_ROOT="${STAGING_ROOT:-${LOCAL_ROOT%/}/_gdrive_staging}"
REMOTE_ROOT="${REMOTE_ROOT:-research/multi-user-ppo/runs}"
STATE_DIR="${STATE_DIR:-${LOCAL_ROOT%/}/_gdrive_archive}"
RESTORE_CMD_PATH="${RESTORE_CMD_PATH:-${GPFS_ROOT}/lgx/bin/ppo_gdrive_restore.sh}"

DAEMON_MODE=1
INTERVAL_SEC=30
DRY_RUN=0
TRANSFERS=2
WORKERS=1
RELAY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --daemon)
      DAEMON_MODE=1
      shift
      ;;
    --once)
      DAEMON_MODE=0
      shift
      ;;
    --interval)
      INTERVAL_SEC="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --transfers)
      TRANSFERS="$2"
      shift 2
      ;;
    --workers)
      WORKERS="$2"
      shift 2
      ;;
    --relay)
      RELAY="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

GD_CMD=("${GD_BIN}")
if [[ -n "${RELAY}" ]]; then
  GD_CMD+=(--relay "${RELAY}")
fi

mkdir -p "${STAGING_ROOT}" "${STATE_DIR}/checksums" "${STATE_DIR}/locks"
MANIFEST_TSV="${STATE_DIR}/moved.tsv"
if [[ ! -f "${MANIFEST_TSV}" ]]; then
  printf 'timestamp_utc\tmode\trel_path\tremote_path\tbytes\tfiles\tsha256_file\tgpfs_avail_after\n' > "${MANIFEST_TSV}"
fi

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

regenerate_run_readme() {
  local run_root="$1" study="$2" arm="$3"
  [[ -d "${run_root}" ]] || return 0
  python3 - "${run_root}" "${LOCAL_ROOT}" "${STAGING_ROOT}" "${REMOTE_ROOT}" "${RESTORE_CMD_PATH}" "${study}" "${arm}" <<'PY'
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    run_root_s,
    local_root_s,
    staging_root_s,
    remote_root,
    restore_cmd,
    study,
    arm,
) = sys.argv[1:8]

run_root = Path(run_root_s).resolve()
local_root = Path(local_root_s).resolve()
staging_root = Path(staging_root_s).resolve()
STEP_RE = re.compile(r"^epoch(\d+)epochstep(\d+)globalstep(\d+)$")

# Collect evaluation metrics by checkpoint_name.
ev_by_name: dict[str, dict] = {}
for sub in ("evidence/online-eval", "evidence/async-eval"):
    ev_dir = run_root / sub
    if not ev_dir.is_dir():
        continue
    for jf in sorted(ev_dir.glob("*.json")):
        try:
            rec = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if rec.get("status") != "completed":
            continue
        cname = str(rec.get("checkpoint_name") or "").strip()
        if not cname:
            cp = str(rec.get("checkpoint_path") or "").rstrip("/")
            cname = Path(cp).name if cp else ""
        if cname:
            ev_by_name[cname] = rec

# Discover all steps across GPFS in-place dirs, breadcrumbs, and staging dirs.
steps_info: dict[str, dict] = {}


def ensure_entry(cname: str) -> dict | None:
    m = STEP_RE.match(cname)
    if not m:
        return None
    gs = int(m.group(3))
    if cname not in steps_info:
        steps_info[cname] = {
            "cname": cname,
            "global_step": gs,
            "step_num": gs + 1,
            "default_state": "MISSING",
            "critic_state": "MISSING",
            "default_rel": "",
            "critic_rel": "",
        }
    return steps_info[cname]


def rel_from_local(p: Path) -> str:
    try:
        return p.resolve().relative_to(local_root).as_posix()
    except ValueError:
        return f"{study}/{arm}/" + p.resolve().relative_to(run_root).as_posix()


ckpt_base = run_root / "checkpoints"
if ckpt_base.is_dir():
    for engine_dir in sorted(ckpt_base.rglob("*")):
        if not engine_dir.is_dir() or engine_dir.name not in ("default", "critic"):
            continue
        role = engine_dir.name
        for child in sorted(engine_dir.iterdir()):
            if child.is_dir() and STEP_RE.match(child.name):
                ent = ensure_entry(child.name)
                if ent is not None:
                    synced = (engine_dir / f".SYNCED_GDRIVE_{child.name}.txt").is_file()
                    ent[f"{role}_state"] = "ON_GPFS+GDRIVE" if synced else "ON_GPFS"
                    ent[f"{role}_rel"] = rel_from_local(child)
            elif child.is_file() and child.name.startswith(".ARCHIVED_") and child.name.endswith(".txt"):
                cname = child.name[len(".ARCHIVED_") : -len(".txt")]
                ent = ensure_entry(cname)
                if ent is not None and ent[f"{role}_state"] == "MISSING":
                    ent[f"{role}_state"] = "ON_GDRIVE"
                    ent[f"{role}_rel"] = rel_from_local(engine_dir / cname)

staged_arm = staging_root / study / arm / "checkpoints"
if staged_arm.is_dir():
    for engine_dir in sorted(staged_arm.rglob("*")):
        if not engine_dir.is_dir() or engine_dir.name not in ("default", "critic"):
            continue
        role = engine_dir.name
        for child in sorted(engine_dir.iterdir()):
            if child.is_dir() and STEP_RE.match(child.name):
                ent = ensure_entry(child.name)
                if ent is not None and ent[f"{role}_state"] == "MISSING":
                    ent[f"{role}_state"] = "STAGED_FOR_GDRIVE"
                    ent[f"{role}_rel"] = child.resolve().relative_to(staging_root).as_posix()

ordered = sorted(steps_info.values(), key=lambda x: x["global_step"])
latest_cname = ordered[-1]["cname"] if ordered else ""
best_cname = ""
best_score: float | None = None
for ent in ordered:
    rec = ev_by_name.get(ent["cname"]) or {}
    metrics = rec.get("metrics") or {}
    val = metrics.get("eval/reward_mean")
    if isinstance(val, int | float) and not isinstance(val, bool):
        sc = float(val)
        if best_score is None or sc >= best_score:
            best_score = sc
            best_cname = ent["cname"]


def fmt_metric(metrics: dict, key: str) -> str:
    v = metrics.get(key)
    if isinstance(v, int | float) and not isinstance(v, bool):
        return f"{float(v):.4f}"
    return "-"


lines = [
    f"# Checkpoint Registry: `{study}/{arm}`",
    "",
    f"- **Updated (UTC)**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
    f"- **Local Run Root**: `{run_root}`",
    f"- **Google Drive Root**: `gdrive:{remote_root}/{study}/{arm}`",
    f"- **Best Checkpoint (`eval/reward_mean`)**: `{best_cname or 'pending'}`"
    + (f" (`{best_score:.4f}`)" if best_score is not None else ""),
    f"- **Latest Checkpoint**: `{latest_cname or 'none'}`",
    "",
    "| Step | Checkpoint Dir | Tag | Eval Strict Pass | Eval Pass Frac | Train Reward | Actor (`default`) | Critic (`critic`) | Restore Command |",
    "| ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- |",
]

for ent in ordered:
    cname = ent["cname"]
    step_num = ent["step_num"]
    tags: list[str] = []
    if cname == best_cname:
        tags.append("BEST")
    if cname == latest_cname:
        tags.append("LATEST")
    tag_s = ", ".join(tags) if tags else "-"
    metrics = (ev_by_name.get(cname) or {}).get("metrics") or {}
    rel_for_restore = ent["default_rel"]
    restore_s = (
        f"`{restore_cmd} --arm '{study}/{arm}' --step {step_num}`"
        if ent["default_state"] == "ON_GDRIVE" or ent["critic_state"] == "ON_GDRIVE"
        else (f"`{restore_cmd} '{rel_for_restore}'`" if rel_for_restore else "-")
    )
    lines.append(
        f"| {step_num} | `{cname}` | {tag_s} | "
        f"{fmt_metric(metrics, 'eval/strict_pass')} | "
        f"{fmt_metric(metrics, 'eval/pass_frac')} | "
        f"{fmt_metric(metrics, 'train/reward_mean')} | "
        f"`{ent['default_state']}` | `{ent['critic_state']}` | {restore_s} |"
    )

readme_path = run_root / "README.md"
tmp_path = run_root / ".README.md.tmp"
tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
tmp_path.replace(readme_path)
PY
  if [[ "${DRY_RUN}" -eq 0 && -f "${run_root}/README.md" ]]; then
    "${GD_CMD[@]}" put "${run_root}/README.md" "${REMOTE_ROOT}/${study}/${arm}" --progress=false --stats=0 || true
  fi
}

process_one_manifest() {
  local mfile="$1"
  [[ -f "${mfile}" ]] || return 0

  local parsed
  if ! parsed="$(python3 - "${mfile}" <<'PY'
import json, sys
rec = json.loads(open(sys.argv[1], encoding="utf-8").read())
for k in ("mode", "rel_path", "orig_path", "staged_path", "run_root", "study", "arm", "checkpoint_name"):
    val = str(rec.get(k) or "").replace("\n", " ").replace("\t", " ")
    print(f"{k}={val}")
PY
  )"; then
    log "WARN corrupt manifest ${mfile}; skipping"
    return 1
  fi

  local mode="" rel="" orig_path="" staged_path="" run_root="" study="" arm="" ckpt_name=""
  while IFS='=' read -r k v; do
    case "${k}" in
      mode) mode="${v}" ;;
      rel_path) rel="${v}" ;;
      orig_path) orig_path="${v}" ;;
      staged_path) staged_path="${v}" ;;
      run_root) run_root="${v}" ;;
      study) study="${v}" ;;
      arm) arm="${v}" ;;
      checkpoint_name) ckpt_name="${v}" ;;
    esac
  done <<< "${parsed}"

  local src_dir="${staged_path}"
  if [[ "${mode}" == "copy_only" || "${mode}" == "move_inplace" ]]; then
    src_dir="${orig_path}"
  fi
  local orig_parent
  orig_parent="$(dirname "${orig_path}")"
  local breadcrumb="${orig_parent}/.ARCHIVED_${ckpt_name}.txt"
  local synced_marker="${orig_parent}/.SYNCED_GDRIVE_${ckpt_name}.txt"

  local safe_id sha_file dst lock_file
  safe_id="$(echo "${rel}" | tr '/' '__')"
  sha_file="${STATE_DIR}/checksums/${safe_id}.sha256"
  dst="${REMOTE_ROOT}/${rel}"
  lock_file="${STATE_DIR}/locks/${safe_id}.lock"

  (
    flock -x 8
    [[ -f "${mfile}" ]] || exit 0

    if [[ ! -d "${src_dir}" ]]; then
      if [[ ( "${mode}" == "move" || "${mode}" == "move_inplace" ) && -f "${breadcrumb}" ]]; then
        log "CLEANUP stale manifest (already archived): ${rel}"
        rm -f -- "${mfile}"
        exit 0
      fi
      log "WARN missing source dir ${src_dir} for ${mfile}; skipping"
      exit 1
    fi

    local bytes fcount gib
    bytes="$(du -sb "${src_dir}" | awk '{print $1}')"
    fcount="$(find "${src_dir}" -type f | wc -l | tr -d ' ')"
    if [[ "${fcount}" -eq 0 ]]; then
      log "WARN empty checkpoint dir ${src_dir}; skipping"
      exit 1
    fi
    gib="$(python3 -c "print(f'{${bytes} / (1024**3):.2f}')")"

    if [[ "${DRY_RUN}" -eq 1 ]]; then
      log "DRY-RUN [${mode}] ${rel} (${gib} GiB, ${fcount} files)"
      exit 0
    fi

    local fast_verified=0
    if [[ "${mode}" == "move_inplace" && -f "${synced_marker}" ]]; then
      log "FAST-CHECK [${mode}] ${src_dir} vs gdrive:${dst}"
      if "${GD_CMD[@]}" rclone check "${src_dir}" "gdrive:${dst}" --one-way --checkers 4; then
        fast_verified=1
      else
        log "WARN fast check failed for ${rel}; falling back to full upload + check"
      fi
    fi

    if [[ "${fast_verified}" -eq 0 ]]; then
      log "SHA256 [${mode}] ${rel} (${gib} GiB, ${fcount} files)"
      (cd "${src_dir}" && find . -maxdepth 3 -type f -print0 | sort -z | xargs -0 sha256sum) > "${sha_file}.part"
      mv -f "${sha_file}.part" "${sha_file}"

      log "UPLOAD [${mode}] ${src_dir} -> gdrive:${dst}"
      if ! "${GD_CMD[@]}" put "${src_dir}" "${dst}" \
        --drive-chunk-size 128M \
        --transfers "${TRANSFERS}" \
        --drive-stop-on-upload-limit \
        --stats 60s --stats-one-line --progress=false; then
        log "ERROR gd put failed for ${rel}; keeping files intact for retry"
        exit 1
      fi

      log "CHECK [${mode}] ${src_dir} vs gdrive:${dst}"
      if ! "${GD_CMD[@]}" rclone check "${src_dir}" "gdrive:${dst}" --one-way --checkers 4; then
        log "ERROR gd rclone check FAILED for ${rel}; refusing to delete ${src_dir}"
        exit 1
      fi
    elif [[ ! -s "${sha_file}" ]]; then
      log "SHA256 [${mode}] ${rel} (${gib} GiB, ${fcount} files)"
      (cd "${src_dir}" && find . -maxdepth 3 -type f -print0 | sort -z | xargs -0 sha256sum) > "${sha_file}.part"
      mv -f "${sha_file}.part" "${sha_file}"
    fi

    "${GD_CMD[@]}" put "${sha_file}" "${REMOTE_ROOT}/_manifests/checksums" --progress=false --stats=0

    local ts_utc avail_after
    ts_utc="$(date -u -Is)"

    if [[ "${mode}" == "move" || "${mode}" == "move_inplace" ]]; then
      mkdir -p "${orig_parent}"
      cat > "${breadcrumb}.tmp" <<EOF
Archived to Google Drive on ${ts_utc}
Original path: ${orig_path}
Remote path:   gdrive:${dst}
Bytes:         ${bytes} (${gib} GiB, ${fcount} files)
SHA256 file:   gdrive:${REMOTE_ROOT}/_manifests/checksums/${safe_id}.sha256
Restore cmd:   ${RESTORE_CMD_PATH} '${rel}'
EOF
      mv -f "${breadcrumb}.tmp" "${breadcrumb}"
      rm -rf -- "${src_dir}"
      rm -f -- "${synced_marker}"
      rm -f -- "${mfile}"
      if [[ "${mode}" == "move_inplace" ]]; then
        rm -f -- "${mfile%.MOVE_INPLACE.json}.COPY_ONLY.json"
      fi
    else
      mkdir -p "${orig_parent}"
      cat > "${synced_marker}.tmp" <<EOF
Backed up in-place checkpoint to Google Drive on ${ts_utc}
Local path:  ${orig_path} (retained on GPFS)
Remote path: gdrive:${dst}
Bytes:       ${bytes} (${gib} GiB, ${fcount} files)
SHA256 file: gdrive:${REMOTE_ROOT}/_manifests/checksums/${safe_id}.sha256
EOF
      mv -f "${synced_marker}.tmp" "${synced_marker}"
      rm -f -- "${mfile}"
    fi

    avail_after="$(df -h "${LOCAL_ROOT}" 2>/dev/null | awk 'NR==2{print $4}' || echo unknown)"
    (
      flock -x 9
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${ts_utc}" "${mode}" "${rel}" "gdrive:${dst}" "${bytes}" "${fcount}" "${safe_id}.sha256" "${avail_after}" >> "${MANIFEST_TSV}"
      "${GD_CMD[@]}" put "${MANIFEST_TSV}" "${REMOTE_ROOT}/_manifests" --progress=false --stats=0 || true
      regenerate_run_readme "${run_root}" "${study}" "${arm}"
    ) 9>"${STATE_DIR}/.meta.lock"
    log "DONE [${mode}] ${rel} (${gib} GiB, gpfs_avail=${avail_after})"
  ) 8>"${lock_file}"
  return $?
}

run_pass() {
  local -a manifests=()
  local -a critic_manifests=()
  local -a other_manifests=()
  while IFS= read -r -d '' mf; do
    if [[ "${mf}" == *.COPY_ONLY.json && -f "${mf%.COPY_ONLY.json}.MOVE_INPLACE.json" ]]; then
      rm -f -- "${mf}"
      continue
    fi
    if [[ "${mf}" == */critic/* ]]; then
      critic_manifests+=("${mf}")
    else
      other_manifests+=("${mf}")
    fi
  done < <(
    find "${STAGING_ROOT}" -type f \( -name '*.READY.json' -o -name '*.MOVE_INPLACE.json' -o -name '*.COPY_ONLY.json' \) -not -name '.*' -print0 2>/dev/null | sort -z
  )
  # Prioritize Critic checkpoints ahead of Actor checkpoints so unused Critic weights
  # leave GPFS first while Actor weights finish offline evaluation.
  manifests=("${critic_manifests[@]}" "${other_manifests[@]}")
  if [[ "${#manifests[@]}" -eq 0 ]]; then
    return 0
  fi
  log "PASS found ${#manifests[@]} queued checkpoint manifest(s) (workers=${WORKERS}, transfers=${TRANSFERS}, relay=${RELAY:-default})"
  local rc=0
  if (( WORKERS <= 1 )); then
    for mf in "${manifests[@]}"; do
      if ! process_one_manifest "${mf}"; then
        rc=1
      fi
    done
    return "${rc}"
  fi

  local -a pids=()
  local running=0
  for mf in "${manifests[@]}"; do
    process_one_manifest "${mf}" &
    pids+=("$!")
    running=$(( running + 1 ))
    if (( running >= WORKERS )); then
      if ! wait -n; then
        rc=1
      fi
      running=$(( running - 1 ))
    fi
  done
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      rc=1
    fi
  done
  return "${rc}"
}

if [[ "${DAEMON_MODE}" -eq 0 ]]; then
  run_pass
  exit $?
fi

log "DAEMON START staging_root=${STAGING_ROOT} remote=gdrive:${REMOTE_ROOT} interval=${INTERVAL_SEC}s workers=${WORKERS} transfers=${TRANSFERS} relay=${RELAY:-default}"
while :; do
  run_pass || log "WARN pass had transient error(s); retrying after ${INTERVAL_SEC}s"
  sleep "${INTERVAL_SEC}"
done
