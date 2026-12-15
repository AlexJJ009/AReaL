#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Cluster-side ColBench Stage-2 Unseen-5 evaluation supervisor.
#
# Continuously watches `<study_root>/*` for any completed ColBench training arm
# that has Stage-1 Seen-3 summary (`eval_curve_summary.json`) + local best/latest
# Actor checkpoint(s) on GPFS, but does NOT yet have a completed Stage-2 Unseen-5
# summary (`unseen_eval_summary.json` with `"complete": true`).
#
# Automatically submits a deduplicated `--unseen-only` RJob (respecting
# `--max-concurrent`) so arms trained before Stage-2 was embedded—or any arm whose
# Stage-2 was interrupted—automatically finish Unseen-5 evaluation without manual
# intervention.
#
# Usage:
#   watch_colbench_unseen_supervisor.sh \
#     [--study-root /root/phai-data/lgx/ppo-runs/colbench-user-aware-ppo] \
#     [--gpus 2] [--priority 3] [--node-tag node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn] \
#     [--unseen-pool unseen5] [--max-concurrent 1] [--poll-sec 60] \
#     [--once] [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDY_ROOT="${STUDY_ROOT:-/root/phai-data/lgx/ppo-runs/colbench-user-aware-ppo}"
SUBMIT_SCRIPT="${SUBMIT_SCRIPT:-${SCRIPT_DIR}/submit_colbench_ckpt_eval_4gpu_rjob.sh}"
NUM_GPUS=2
PRIORITY=3
NODE_TAG=""
UNSEEN_POOL="unseen5"
MAX_CONCURRENT=1
POLL_SEC=60
NAMESPACE="ailab-llmagent"
RUN_ONCE=0
DRY_RUN=0
RJOB_BIN="${RJOB_BIN:-rjob}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --study-root)
      STUDY_ROOT="$2"
      shift 2
      ;;
    --submit-script)
      SUBMIT_SCRIPT="$2"
      shift 2
      ;;
    --gpus)
      NUM_GPUS="$2"
      shift 2
      ;;
    --priority)
      PRIORITY="$2"
      shift 2
      ;;
    --node-tag)
      NODE_TAG="$2"
      shift 2
      ;;
    --unseen-pool)
      UNSEEN_POOL="$2"
      shift 2
      ;;
    --max-concurrent)
      MAX_CONCURRENT="$2"
      shift 2
      ;;
    --poll-sec)
      POLL_SEC="$2"
      shift 2
      ;;
    --namespace)
      NAMESPACE="$2"
      shift 2
      ;;
    --once)
      RUN_ONCE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -f /etc/profile.d/ssh-init.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /etc/profile.d/ssh-init.sh 2>/dev/null || true
  set -u
fi

STATE_FILE="${STUDY_ROOT%/}/.unseen_supervisor_state.json"

log() {
  printf '[%s] [unseen-supervisor] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

get_rjob_phase() {
  local jname="$1"
  local out
  if ! out=$("${RJOB_BIN}" get --namespace "${NAMESPACE}" "${jname}" 2>&1); then
    echo "NOT_FOUND"
    return 0
  fi
  python3 - "${out}" <<'PY'
import re, sys
m = re.search(r"rjob\s+\S+.*?:\s*([A-Za-z]+)", sys.argv[1])
print(m.group(1) if m else "UNKNOWN")
PY
}

list_pending_arms() {
  python3 - "${STUDY_ROOT}" "${REQUIRE_ANSWER_FORMAT:-1}" <<'PY'
import json, sys
from pathlib import Path

study_root = Path(sys.argv[1])
require_format = bool(int(sys.argv[2]))
if not study_root.is_dir():
    sys.exit(0)

for arm_dir in sorted(study_root.iterdir()):
    if not arm_dir.is_dir() or arm_dir.name.startswith(".") or arm_dir.name.startswith("warmup-"):
        continue
    stage1 = arm_dir / "eval_curve_summary.json"
    if not stage1.is_file():
        continue
    stage2 = arm_dir / "unseen_eval_summary.json"
    if stage2.is_file():
        try:
            s2 = json.loads(stage2.read_text(encoding="utf-8"))
            if s2.get("complete") is True:
                continue
        except Exception:
            pass
    try:
        s1 = json.loads(stage1.read_text(encoding="utf-8"))
    except Exception:
        continue
    if s1.get("require_answer_format", False) is not require_format:
        continue
    names = []
    for k in ("best_checkpoint", "latest_checkpoint"):
        item = s1.get(k)
        if isinstance(item, dict) and item.get("checkpoint_name"):
            names.append(str(item["checkpoint_name"]))
    if not names:
        continue
    ckpt_root = arm_dir / "checkpoints"
    if not ckpt_root.is_dir():
        continue
    all_present = True
    for cname in set(names):
        if not any(
            p.parent.parent.name == "default"
            for p in ckpt_root.rglob(f"{cname}/config.json")
        ):
            all_present = False
            break
    if all_present:
        print(arm_dir.name)
PY
}

read_state_job() {
  local arm="$1"
  python3 - "${STATE_FILE}" "${arm}" <<'PY'
import json, sys
p = sys.argv[1]
arm = sys.argv[2]
try:
    d = json.loads(open(p, encoding="utf-8").read())
    print(d.get(arm, ""))
except Exception:
    print("")
PY
}

write_state_job() {
  local arm="$1"
  local jname="$2"
  python3 - "${STATE_FILE}" "${arm}" "${jname}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
arm, jname = sys.argv[2], sys.argv[3]
try:
    d = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
except Exception:
    d = {}
if jname:
    d[arm] = jname
else:
    d.pop(arm, None)
tmp = p.with_name(p.name + ".tmp")
tmp.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
tmp.replace(p)
PY
}

log "Started: study_root=${STUDY_ROOT} gpus=${NUM_GPUS} pri=${PRIORITY} pool=${UNSEEN_POOL} max_conc=${MAX_CONCURRENT} poll=${POLL_SEC}s dry_run=${DRY_RUN}"

while true; do
  mapfile -t pending_arms < <(list_pending_arms)
  active_count=0
  declare -A arm_active=()

  for arm in "${pending_arms[@]}"; do
    [[ -n "${arm}" ]] || continue
    prev_job="$(read_state_job "${arm}")"
    if [[ -n "${prev_job}" ]]; then
      phase="$(get_rjob_phase "${prev_job}")"
      case "${phase}" in
        Running|Starting|Creating|Inqueue|Pending)
          active_count=$(( active_count + 1 ))
          arm_active["${arm}"]="${prev_job}:${phase}"
          ;;
        *)
          log "Previous unseen RJob ${prev_job} for ${arm} ended (${phase}); clearing state for retry."
          write_state_job "${arm}" ""
          ;;
      esac
    fi
  done

  if (( ${#pending_arms[@]} == 0 )); then
    log "All Stage-1 completed arms already have Stage-2 Unseen results."
  else
    log "Pending Stage-2 arms (${#pending_arms[@]}): ${pending_arms[*]} | active=${active_count}/${MAX_CONCURRENT}"
    for arm in "${pending_arms[@]}"; do
      [[ -n "${arm}" ]] || continue
      if [[ -n "${arm_active[${arm}]:-}" ]]; then
        log "  SKIP ${arm} (already tracked: ${arm_active[${arm}]})"
        continue
      fi
      if (( active_count >= MAX_CONCURRENT )); then
        log "  DEFER ${arm} (active=${active_count} reached max_concurrent=${MAX_CONCURRENT})"
        continue
      fi
      arm_short="${arm#colbench-}"
      job_prefix="lgx-colbench-unseen-${arm_short}"
      job_prefix="${job_prefix:0:45}"
      cmd=(
        bash "${SUBMIT_SCRIPT}"
        --arm "${arm}"
        --require-answer-format "${REQUIRE_ANSWER_FORMAT:-1}"
        --unseen-only
        --unseen-pool "${UNSEEN_POOL}"
        --gpus "${NUM_GPUS}"
        --priority "${PRIORITY}"
      )
      if [[ -n "${NODE_TAG}" ]]; then
        cmd+=(--node-tag "${NODE_TAG}")
      fi
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        log "  [DRY-RUN] Would submit: JOB_NAME=${job_prefix} ${cmd[*]} --submit"
        active_count=$(( active_count + 1 ))
        continue
      fi
      cmd+=(--submit)
      log "  SUBMITTING Stage-2 Unseen eval for ${arm} (JOB_NAME=${job_prefix})..."
      if out=$(JOB_NAME="${job_prefix}" "${cmd[@]}" 2>&1); then
        created_name="$(python3 - "${out}" <<'PY'
import re, sys
m = re.search(r"created rjob_name:\s*(\S+)", sys.argv[1])
print(m.group(1) if m else "")
PY
)"
        if [[ -n "${created_name}" ]]; then
          write_state_job "${arm}" "${created_name}"
          active_count=$(( active_count + 1 ))
          log "  CREATED ${created_name} for ${arm}"
        else
          log "  WARNING: submit exited 0 for ${arm} but could not parse created rjob_name: ${out}"
        fi
      else
        log "  ERROR submitting Stage-2 Unseen eval for ${arm}: ${out}"
      fi
    done
  fi

  unset arm_active
  if [[ "${RUN_ONCE}" -eq 1 ]]; then
    exit 0
  fi
  sleep "${POLL_SEC}"
done
