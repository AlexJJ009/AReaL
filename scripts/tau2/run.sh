#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  scripts/tau2/run.sh qualification {mixed|airline|retail|telecom} [overrides...]
  scripts/tau2/run.sh data critic [overrides...]
  scripts/tau2/run.sh data critic-head [overrides...]   (biased, mean-initialised value head)
  scripts/tau2/run.sh policy {mixed|airline|retail|telecom} {grpo|sao|ppo|sao-qwen3|grpo-qwen3} [overrides...]
  scripts/tau2/run.sh policy-pack {mixed|airline|retail} sao train_task_pack=/absolute/pack [overrides...]
    Requires econfig.benchmark_variant=fixed and equal repeats of the combined pool.

Required runtime variables:
  SAO_ARTIFACT_ROOT  shared AReaL runtime/cache root
  TAU2_RUN_ROOT      output root for this run
  HF_HUB_CACHE       Hugging Face cache containing the pinned actor snapshot
  TAU2_DATA_DIR      data directory of the pinned official tau2 package

Episode-producing run modes require the user-simulator credential in a mode-0600
file: TAU2_DEEPSEEK_ENV_FILE exporting DEEPSEEK_API_KEY by default, or
TAU2_USER_ENV_FILE plus TAU2_USER_KEY_NAME when the recipe routes the user
simulator and NL judge to a local OpenAI-compatible service.
Critic training samples fresh train episodes and a fixed validation corpus online.

With --check-config, run.sh skips the runtime CUDA environment and the key load.
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

SELECTOR="$1"
shift

case "${SELECTOR}" in
  -h|--help|help)
    usage
    exit 0
    ;;
esac

export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1
if [[ "${SELECTOR}" == "policy" && "${2:-}" =~ ^(ppo|sao-qwen3|grpo-qwen3)$ ]]; then
  export TAU2_ACTOR_PATH="${TAU2_ACTOR_PATH:-Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554}"
else
  export TAU2_ACTOR_PATH="${TAU2_ACTOR_PATH:-Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"
fi

has_check_config() {
  local arg
  for arg in "$@"; do
    if [[ "${arg}" == "--check-config" ]]; then
      return 0
    fi
  done
  return 1
}

reject_sao_domain_identity_overrides() {
  local arg
  for arg in "$@"; do
    case "${arg}" in
      domains=*|+domains=*|++domains=*|~domains|~domains=*|econfig.domain=*|+econfig.domain=*|++econfig.domain=*|~econfig.domain|~econfig.domain=*)
        printf 'SAO policy selectors own domain identity; reject conflicting override: %s\n' "${arg}" >&2
        exit 2
        ;;
    esac
  done
}

prepare_runtime_env() {
  : "${SAO_ARTIFACT_ROOT:?Set SAO_ARTIFACT_ROOT to the existing runtime/cache root}"
  : "${HF_HUB_CACHE:?Set HF_HUB_CACHE to the cache containing the pinned actor}"
  : "${TAU2_DATA_DIR:?Set TAU2_DATA_DIR to the pinned official tau2 data directory}"

  # Reuse the existing SAO host runtime setup. This supplies the compatible CUDA
  # and libstdc++ paths, local-RPC proxy bypass, and data-volume caches.
  # shellcheck source=../sao/runtime_env.sh
  source "${REPO_ROOT}/scripts/sao/runtime_env.sh"
  export WANDB_MODE="${TAU2_WANDB_MODE:-${TAU2_DEFAULT_WANDB_MODE:-offline}}"

  # TMS is preloaded by AReaL's local scheduler before the worker Python process
  # starts. Make its venv-provided CUDA runtime dependency visible to the dynamic
  # loader; importing torch later is too late for an LD_PRELOAD dependency.
  # Supports both CUDA 13 (B300: nvidia/cu13/lib/libcudart.so.13) and CUDA 12
  # (H200: nvidia/cuda_runtime/lib/libcudart.so.12).
  TMS_CUDA_RUNTIME_LIB="$(
    "${PYTHON_BIN}" -c '
import os, sysconfig
p = sysconfig.get_path("purelib")
for d, f in (
    (p + "/nvidia/cu13/lib", "libcudart.so.13"),
    (p + "/nvidia/cuda_runtime/lib", "libcudart.so.12"),
    ("/usr/local/cuda/lib64", "libcudart.so.13"),
    ("/usr/local/cuda/lib64", "libcudart.so.12"),
):
    if os.path.isfile(os.path.join(d, f)):
        print(d)
        break
'
  )"
  if [[ -z "${TMS_CUDA_RUNTIME_LIB}" ]]; then
    printf 'TMS CUDA runtime library (libcudart.so.13 or libcudart.so.12) is missing from venv and /usr/local/cuda/lib64\n' >&2
    exit 2
  fi
  export LD_LIBRARY_PATH="${TMS_CUDA_RUNTIME_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

  # AReaL starts inference servers with a literal `python3`
  # (`get_py_cmd`, areal/api/cli_args.py) while passing the training venv's
  # PYTHONPATH down to them. If `python3` is not this venv's interpreter the
  # server dies at interpreter startup -- "Could not import runpy module",
  # "cannot import name 'NamespaceLoader'" -- because it reads another Python's
  # standard library. The host's `python3` is the system one (3.10 on the 2026-11
  # AiLab worker), so put the venv first rather than depend on an activated
  # shell: run.sh calls PYTHON_BIN directly and never activates.
  export PATH="$(cd -- "$(dirname -- "${PYTHON_BIN}")" && pwd)${PATH:+:${PATH}}"
}

prepare_run_root() {
  local run_kind="$1"
  : "${TAU2_RUN_ROOT:?Set TAU2_RUN_ROOT to the current run output directory}"
  if [[ "${run_kind}" == "qualification" ]]; then
    # Qualification retries never share logs, name resolution, or checkpoints.
    # The caller supplies a stable prefix; the runner prints the resolved attempt root.
    mkdir -p "$(dirname -- "${TAU2_RUN_ROOT}")"
    TAU2_RUN_ROOT="$(mktemp -d "${TAU2_RUN_ROOT}.XXXXXX")"
  else
    mkdir -p "${TAU2_RUN_ROOT}"
  fi
  export TAU2_RUN_ROOT
  printf 'TAU2_RUN_ROOT=%s\n' "${TAU2_RUN_ROOT}"
}

# Credential for the user simulator and the NL judge. The default route is the
# official DeepSeek API. A recipe that points both roles at a local
# OpenAI-compatible service instead (examples/tau2/config_selfcheck_ablation.yaml)
# sets TAU2_USER_ENV_FILE and TAU2_USER_KEY_NAME to that service's key, and
# never loads a DeepSeek key it would not use.
load_user_llm_key() {
  local file="${TAU2_USER_ENV_FILE:-${TAU2_DEEPSEEK_ENV_FILE:-}}"
  local name="${TAU2_USER_KEY_NAME:-DEEPSEEK_API_KEY}"
  if [[ -z "${file}" ]]; then
    printf 'Set TAU2_USER_ENV_FILE (or TAU2_DEEPSEEK_ENV_FILE) for tool-use episodes\n' >&2
    exit 2
  fi
  if [[ ! -f "${file}" ]]; then
    printf 'User LLM environment file does not exist: %s\n' "${file}" >&2
    exit 2
  fi
  if [[ "$(stat -c '%a' "${file}")" != "600" ]]; then
    printf 'User LLM environment file must have mode 0600: %s\n' "${file}" >&2
    exit 2
  fi
  set -a
  # shellcheck disable=SC1090
  source "${file}"
  set +a
  if [[ -z "${!name:-}" ]]; then
    printf '%s is missing from %s\n' "${name}" "${file}" >&2
    exit 2
  fi
}

PYTHON_BIN="${AREAL_PYTHON:-${REPO_ROOT}/.venv/bin/python}"

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

case "${SELECTOR}" in
  qualification|data)
    MODE="$1"
    shift
    if ! has_check_config "$@"; then
      prepare_run_root "${SELECTOR}"
      prepare_runtime_env
    else
      : "${TAU2_RUN_ROOT:?Set TAU2_RUN_ROOT to the current run output directory}"
      export TAU2_RUN_ROOT
    fi
    ;;
  policy|policy-pack)
    MODE="$1"
    shift
    if [[ $# -lt 1 ]]; then
      printf 'Policy mode requires an explicit algorithm: grpo or sao\n' >&2
      usage >&2
      exit 2
    fi
    ALGORITHM="$1"
    shift
    POLICY_CONFIG=""
    case "$ALGORITHM" in
      sao-qwen3|grpo-qwen3)
        if [[ "$MODE" != mixed || "$SELECTOR" != policy ]]; then
          echo 'Qwen3 matched recipes require policy mixed' >&2
          exit 2
        fi
        POLICY_CONFIG="${REPO_ROOT}/examples/tau2/config_${ALGORITHM%-qwen3}_qwen3.yaml"
        ALGORITHM="${ALGORITHM%-qwen3}"
        ;;
    esac
    if [[ "${ALGORITHM}" != "grpo" && "${ALGORITHM}" != "sao" && "${ALGORITHM}" != "ppo" ]]; then
      printf 'Unsupported tau2 policy algorithm in this entrypoint: %s\n' "${ALGORITHM}" >&2
      usage >&2
      exit 2
    fi
    if [[ "${SELECTOR}" == "policy-pack" && "${ALGORITHM}" != "sao" ]]; then
      printf 'Policy-pack mode requires sao\n' >&2
      exit 2
    fi
    case "${MODE}" in
      mixed|airline|retail|telecom) ;;
      *)
        printf 'Unsupported tau2 policy domain: %s\n' "${MODE}" >&2
        usage >&2
        exit 2
        ;;
    esac
    if [[ "${ALGORITHM}" == "ppo" && "${MODE}" != "mixed" ]]; then
      printf 'PPO multi-pack recipe requires mixed domain mode\n' >&2
      exit 2
    fi
    if [[ "${ALGORITHM}" == "sao" ]]; then
      export TAU2_DEFAULT_WANDB_MODE=online
    fi
    if ! has_check_config "$@"; then
      prepare_run_root policy
      prepare_runtime_env
    else
      : "${TAU2_RUN_ROOT:?Set TAU2_RUN_ROOT to the current run output directory}"
      export TAU2_RUN_ROOT
    fi
    ;;
  *)
    printf 'Unknown tau2 selector: %s\n' "${SELECTOR}" >&2
    usage >&2
    exit 2
    ;;
esac

POLICY_ENTRY="${REPO_ROOT}/examples/tau2/train.py"
if [[ "${SELECTOR}" == "policy-pack" ]]; then
  POLICY_ENTRY="${REPO_ROOT}/scripts/tau2/train_sao_pack.py"
fi

case "${SELECTOR}:${MODE}" in
  data:critic)
    if ! has_check_config "$@"; then load_user_llm_key; fi
    exec "${PYTHON_BIN}" "${REPO_ROOT}/scripts/tau2/train_critic.py" \
      --config "${REPO_ROOT}/examples/tau2/config_critic_production.yaml" "$@"
    ;;
  data:critic-head)
    if ! has_check_config "$@"; then load_user_llm_key; fi
    exec "${PYTHON_BIN}" "${REPO_ROOT}/scripts/tau2/train_critic_head.py" \
      --config "${REPO_ROOT}/examples/tau2/config_critic_production.yaml" "$@"
    ;;
  qualification:mixed)
    if ! has_check_config "$@"; then
      load_user_llm_key
    fi
    : "${TAU2_CRITIC_PATH:?Set TAU2_CRITIC_PATH to the restored critic checkpoint}"
    exec "${PYTHON_BIN}" "${REPO_ROOT}/examples/tau2/train.py" \
      --config "${REPO_ROOT}/examples/tau2/config_sao_qualification.yaml" \
      "$@"
    ;;
  qualification:airline|qualification:retail|qualification:telecom)
    if ! has_check_config "$@"; then
      load_user_llm_key
    fi
    : "${TAU2_CRITIC_PATH:?Set TAU2_CRITIC_PATH to the restored critic checkpoint}"
    case "${MODE}" in
      airline) DOMAIN_PRUNE=("~domain_effective_episodes.retail" "~domain_effective_episodes.telecom") ;;
      retail) DOMAIN_PRUNE=("~domain_effective_episodes.airline" "~domain_effective_episodes.telecom") ;;
      telecom) DOMAIN_PRUNE=("~domain_effective_episodes.airline" "~domain_effective_episodes.retail") ;;
    esac
    exec "${PYTHON_BIN}" "${REPO_ROOT}/examples/tau2/train.py" \
      --config "${REPO_ROOT}/examples/tau2/config_sao_qualification.yaml" \
      "domains=[${MODE}]" \
      "econfig.domain=${MODE}" \
      "train_batch_episodes=1" \
      "effective_episodes=1" \
      "domain_effective_episodes.${MODE}=1" \
      "${DOMAIN_PRUNE[@]}" \
      "train_dataset.batch_size=1" \
      "$@"
    ;;
  policy:mixed|policy-pack:mixed)
    if ! has_check_config "$@"; then
      load_user_llm_key
    fi
    if [[ "${ALGORITHM}" == "ppo" ]]; then
      # TAU2_PPO_CONFIG selects a PPO variant recipe (the self-check ablation
      # arms). It must be one of this directory's configs, so a run cannot be
      # pointed at an unreviewed file outside the repository.
      PPO_CONFIG="${REPO_ROOT}/examples/tau2/${TAU2_PPO_CONFIG:-config_ppo.yaml}"
      if [[ "${TAU2_PPO_CONFIG:-}" == */* || ! -f "${PPO_CONFIG}" ]]; then
        printf 'TAU2_PPO_CONFIG must name a file in examples/tau2: %s\n' \
          "${TAU2_PPO_CONFIG:-}" >&2
        exit 2
      fi
      exec "${PYTHON_BIN}" "${POLICY_ENTRY}" \
        --config "${PPO_CONFIG}" \
        "$@"
    fi
    if [[ "${ALGORITHM}" == "sao" ]]; then
      : "${TAU2_CRITIC_PATH:?Set TAU2_CRITIC_PATH to the restored critic checkpoint}"
      reject_sao_domain_identity_overrides "$@"
      exec "${PYTHON_BIN}" "${POLICY_ENTRY}" \
        --config "${POLICY_CONFIG:-${REPO_ROOT}/examples/tau2/config_sao.yaml}" \
        "$@"
    fi
    exec "${PYTHON_BIN}" "${POLICY_ENTRY}" \
      --config "${POLICY_CONFIG:-${REPO_ROOT}/examples/tau2/config_grpo.yaml}" \
      "$@"
    ;;
  policy:airline|policy:retail|policy:telecom|policy-pack:airline|policy-pack:retail|policy-pack:telecom)
    if ! has_check_config "$@"; then
      load_user_llm_key
    fi
    if [[ "${ALGORITHM}" == "sao" ]]; then
      : "${TAU2_CRITIC_PATH:?Set TAU2_CRITIC_PATH to the restored critic checkpoint}"
      reject_sao_domain_identity_overrides "$@"
      # config_sao.yaml budgets only airline and retail; Telecom is not trained.
      case "${MODE}" in
        airline) DOMAIN_PRUNE=("~domain_effective_episodes.retail") ;;
        retail) DOMAIN_PRUNE=("~domain_effective_episodes.airline") ;;
        telecom)
          printf 'SAO policy recipe has no Telecom episode budget\n' >&2
          exit 2
          ;;
      esac
      exec "${PYTHON_BIN}" "${POLICY_ENTRY}" \
        --config "${REPO_ROOT}/examples/tau2/config_sao.yaml" \
        "domains=[${MODE}]" \
        "econfig.domain=${MODE}" \
        "effective_episodes=null" \
        "${DOMAIN_PRUNE[@]}" \
        "$@"
    fi
    exec "${PYTHON_BIN}" "${POLICY_ENTRY}" \
      --config "${REPO_ROOT}/examples/tau2/config_grpo.yaml" \
      "domains=[${MODE}]" \
      "econfig.domain=${MODE}" \
      "$@"
    ;;
  collect)
    printf 'Use explicit selector: scripts/tau2/run.sh qualification collect\n' >&2
    exit 2
    ;;
  *)
    printf 'Unknown tau2 mode: %s %s\n' "${SELECTOR}" "${MODE}" >&2
    usage >&2
    exit 2
    ;;
esac
