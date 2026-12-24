#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-click idempotent bootstrap & health check for AReaL + SGLang on a B300 Pod.
#
# Brings a freshly rented or restarted B300 machine up to a ready-to-train /
# ready-to-eval workspace under AREAL_WORKSPACE_ROOT (default: /root/phai-data/lgx):
#   1. Verifies NVIDIA B300 GPUs, disk headroom, uv, hf, gd, and pueue daemon/groups
#   2. Restores datasets from Google Drive (gdrive:research/multi-user-ppo/datasets)
#   3. Restores benchmark repos (tau2-bench @ b7ea907, agentnoisebench @ d24517c + patch)
#   4. Symlinks shared 27B/35B models and downloads Seen (4B/8B) + Unseen models via HF
#   5. Builds isolated B300 SGLang stack ($D/sglang-b300) and AReaL venv ($D/Areal/.venv)
#      pinned to Blackwell sm_103 compatible torch==2.15.0+cu132 + sglang @ ec69c20498cf
#   6. Installs gateway.py, generates local user-gateway key, and prepares ppo-runs/eval-runs
#   7. Runs a structured verification checklist across all components
#
# Usage:
#   scripts/b300/bootstrap_b300.sh [options]
#
# Options:
#   --workspace-root DIR   Parent directory (default: ${AREAL_WORKSPACE_ROOT:-/root/phai-data/lgx})
#   --check-only           Only run verification checks; do not install or download
#   --venv-only            Only build/update SGLang B300 and AReaL B300 venvs, then verify
#   --skip-datasets        Skip dataset restore
#   --skip-models          Skip HuggingFace model downloads
#   --skip-benchmarks      Skip tau2-bench / agentnoisebench restore
#   --skip-venv            Skip SGLang / AReaL venv build
#   -h, --help             Show this help
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_FROM_SCRIPT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

CHECK_ONLY=0
VENV_ONLY=0
SKIP_DATASETS=0
SKIP_MODELS=0
SKIP_BENCHMARKS=0
SKIP_VENV=0
WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT:-/root/phai-data/lgx}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace-root) WORKSPACE_ROOT="$2"; shift 2 ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --venv-only) VENV_ONLY=1; SKIP_DATASETS=1; SKIP_MODELS=1; SKIP_BENCHMARKS=1; shift ;;
    --skip-datasets) SKIP_DATASETS=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --skip-benchmarks) SKIP_BENCHMARKS=1; shift ;;
    --skip-venv) SKIP_VENV=1; shift ;;
    -h|--help)
      sed -n '2,28p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

D="${WORKSPACE_ROOT%/}"
REPO="${AREAL_REPO_DIR:-${D}/Areal}"
if [[ ! -d "${REPO}/.git" && -d "${REPO_FROM_SCRIPT}/.git" ]]; then
  REPO="${REPO_FROM_SCRIPT}"
fi
SGL_STACK="${SGLANG_B300_STACK:-${D}/sglang-b300}"
MODELS_DIR="${AREAL_MODELS_ROOT:-${D}/models}"
DATASETS_DIR="${AREAL_DATASETS_ROOT:-${D}/datasets}"
BENCHMARK_DIR="${D}/benchmark"
PPO_RUNS_DIR="${PPO_RUNS_ROOT:-${D}/ppo-runs}"
EVAL_RUNS_DIR="${EVAL_RUNS_ROOT:-${D}/eval-runs}"
SHARED_MODELS_DIR="${AREAL_SHARED_MODELS_ROOT:-/root/phai-data/shared/models}"
SHARED_SGLANG_DIR="${AREAL_SHARED_SGLANG_ROOT:-/root/phai-data/shared/sglang-b300}"
GD_BIN="${GD_BIN:-/root/.gdrive-relay/bin/gd}"
if [[ ! -x "${GD_BIN}" ]] && command -v gd >/dev/null 2>&1; then
  GD_BIN="$(command -v gd)"
fi
SGLANG_B300_COMMIT="${SGLANG_B300_COMMIT:-ec69c20498cf16775f63dcb844cde3094e0f9b09}"
UV_CACHE="${UV_CACHE_DIR:-/workspace/phai-fast/uv-cache}"
if [[ ! -d "/workspace/phai-fast" ]]; then
  UV_CACHE="${D}/.uv-cache"
fi

rc=0
say() {
  local level="$1" msg="$2"
  printf '[%-4s] %s\n' "${level}" "${msg}"
  [[ "${level}" == "FAIL" ]] && rc=1
  return 0
}

# Canonical Seen (4B/8B) + Unseen models to maintain under $D/models
# Format: "dir_name|hf_repo|pinned_revision_or_empty"
MODEL_SPECS=(
  "Qwen3-4B-Instruct-2507|Qwen/Qwen3-4B-Instruct-2507|cdbee75f17c01a7cc42f958dc650907174af0554"
  "Qwen3.5-4B|Qwen/Qwen3.5-4B|851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
  "Qwen3-8B|Qwen/Qwen3-8B|b968826d9c46dd6066d109eabc6255188de91218"
  "Ministral-3-3B-Instruct-2512|mistralai/Ministral-3-3B-Instruct-2512|d07744a1b69c36ce86636d90ac03c7ca710d40d4"
  "gemma-4-E4B-it|google/gemma-4-E4B-it|"
  "gemma-4-12B-it|google/gemma-4-12B-it|43c9d014b231474fa7212dbb48a762566c2b255d"
  "GLM-4.7-Flash|zai-org/GLM-4.7-Flash|"
  "GLM-4.6V-Flash|zai-org/GLM-4.6V-Flash|"
  "gpt-oss-20b|openai/gpt-oss-20b|"
)
REQUIRED_DATASETS=(
  "AReaL-tau2-data/tau2_rl_train.jsonl"
  "colbench/backend_tasks"
  "tau2-data/tau2/domains"
  "tau2-data-fixed-v3/data"
  "tau2-packs/areal-retail-563"
  "tau2-packs/areal-all-1982"
)

ensure_dirs() {
  mkdir -p "${D}/bin" "${D}/home/.config" "${D}/tmp" "${D}/logs" \
    "${MODELS_DIR}" "${DATASETS_DIR}" "${BENCHMARK_DIR}" \
    "${PPO_RUNS_DIR}" "${EVAL_RUNS_DIR}" "${D}/sglang-local-users" \
    "${D}/sglang-qwen38-serve/workspace"
}

ensure_pueue() {
  if ! command -v pueue >/dev/null 2>&1; then
    say WARN "pueue not found in PATH"
    return 0
  fi
  if ! pueue status >/dev/null 2>&1; then
    if command -v pueued >/dev/null 2>&1; then
      pueued --daemonize >/dev/null 2>&1 || true
      sleep 2
    fi
  fi
  if pueue status >/dev/null 2>&1; then
    local existing_groups
    existing_groups="$(pueue group 2>/dev/null || true)"
    for grp in cpu backup g0 g1 g2 g3 g4 g5 g6 g7 g01 g23 g45 g67 g0123 g4567 g_all; do
      if ! printf '%s\n' "${existing_groups}" | grep -qF "Group \"${grp}\""; then
        pueue group add "${grp}" >/dev/null 2>&1 || true
        if [[ "${grp}" == "cpu" ]]; then
          pueue parallel 4 -g cpu >/dev/null 2>&1 || true
        fi
      fi
    done
  fi
}

ensure_gateway_and_key() {
  local gw_dst="${D}/bin/gateway.py"
  local recipe_gw="${D}/bin/sglang-local-users-recipe/gateway.py"
  if [[ ! -r "${gw_dst}" ]]; then
    if [[ -r "${recipe_gw}" ]]; then
      install -m 755 "${recipe_gw}" "${gw_dst}"
    elif [[ -r "${D}/sglang-serve/sglang-qwen4-serve/gateway.py" ]]; then
      install -m 755 "${D}/sglang-serve/sglang-qwen4-serve/gateway.py" "${gw_dst}"
    elif [[ -x "${GD_BIN}" ]]; then
      "${GD_BIN}" --direct rclone copy gdrive:research/multi-user-ppo/workspace-lgx/sglang-local-users-recipe "${D}/bin/sglang-local-users-recipe" --transfers 4 --retries 5 || true
      [[ -r "${recipe_gw}" ]] && install -m 755 "${recipe_gw}" "${gw_dst}"
    fi
  fi

  local key_file="${D}/home/.config/local-user-gateway.key"
  local env_file="${D}/home/.config/local-user-gateway.env"
  if [[ ! -s "${key_file}" ]]; then
    umask 077
    openssl rand -hex 24 > "${key_file}"
    chmod 600 "${key_file}"
  fi
  if [[ ! -s "${env_file}" ]]; then
    umask 077
    printf 'export TAU2_LOCAL_USER_API_KEY=%s\n' "$(tr -d '[:space:]' < "${key_file}")" > "${env_file}"
    chmod 600 "${env_file}"
  fi

  # Install repo scripts into $D/bin
  for s in lib.sh workspace.env serve-local-users.sh checkpoint_stage_sweeper.sh ppo_gdrive_stage_daemon.sh ppo_gdrive_restore.sh; do
    if [[ -r "${REPO}/scripts/ailab/${s}" ]]; then
      install -m 755 "${REPO}/scripts/ailab/${s}" "${D}/bin/${s}"
    fi
  done
}

restore_datasets() {
  local need=0
  for rel in "${REQUIRED_DATASETS[@]}"; do
    [[ -e "${DATASETS_DIR}/${rel}" ]] || need=1
  done
  if [[ "${need}" -eq 0 ]]; then
    say OK "datasets already present under ${DATASETS_DIR}"
    return 0
  fi
  if [[ ! -x "${GD_BIN}" ]]; then
    say FAIL "missing gd binary to restore datasets into ${DATASETS_DIR}"
    return 1
  fi
  echo "== Restoring datasets from Google Drive -> ${DATASETS_DIR} =="
  "${GD_BIN}" --direct rclone copy gdrive:research/multi-user-ppo/datasets "${DATASETS_DIR}" \
    --transfers 16 --checkers 16 --retries 5 --low-level-retries 10 --stats 15s --stats-one-line
}

restore_benchmarks() {
  if [[ ! -r "${BENCHMARK_DIR}/agentnoisebench.local.patch" && -x "${GD_BIN}" ]]; then
    "${GD_BIN}" --direct rclone copy gdrive:research/multi-user-ppo/workspace-lgx/benchmark "${BENCHMARK_DIR}" \
      --max-depth 1 --filter "+ /README.md" --filter "+ /agentnoisebench.local.patch*" --filter "- *" \
      --transfers 4 --retries 5 || true
  fi
  if [[ ! -d "${BENCHMARK_DIR}/tau2-bench/.git" ]]; then
    git clone https://github.com/sierra-research/tau2-bench.git "${BENCHMARK_DIR}/tau2-bench"
    git -C "${BENCHMARK_DIR}/tau2-bench" checkout b7ea907
  fi
  if [[ ! -d "${BENCHMARK_DIR}/agentnoisebench/.git" ]]; then
    git clone https://github.com/keven-cyber/agentnoisebench.git "${BENCHMARK_DIR}/agentnoisebench"
    git -C "${BENCHMARK_DIR}/agentnoisebench" checkout d24517c
    if [[ -r "${BENCHMARK_DIR}/agentnoisebench.local.patch" ]]; then
      git -C "${BENCHMARK_DIR}/agentnoisebench" apply "${BENCHMARK_DIR}/agentnoisebench.local.patch"
    fi
    touch "${BENCHMARK_DIR}/agentnoisebench/tau2-bench-main/README.md"
  fi
  mkdir -p "${BENCHMARK_DIR}/agentnoisebench/tau2-bench-main/data/tau2"
  ln -sfn "${DATASETS_DIR}/tau2-data/tau2/domains" "${BENCHMARK_DIR}/agentnoisebench/tau2-bench-main/data/tau2/domains"
}

restore_models() {
  for shared_m in Qwen3.8-27B Qwen3.8-27B-FP8 Qwen4-35B-A3B Qwen4-35B-A3B-FP8; do
    if [[ -d "${SHARED_MODELS_DIR}/${shared_m}" && ! -e "${MODELS_DIR}/${shared_m}" ]]; then
      ln -sfn "${SHARED_MODELS_DIR}/${shared_m}" "${MODELS_DIR}/${shared_m}"
    fi
  done
  if ! command -v hf >/dev/null 2>&1; then
    say WARN "hf CLI not found; skipping HF model downloads"
    return 0
  fi
  for spec in "${MODEL_SPECS[@]}"; do
    IFS='|' read -r dir_name repo rev <<< "${spec}"
    local target="${MODELS_DIR}/${dir_name}"
    if [[ ! -d "${target}" ]] || ! find "${target}" -maxdepth 2 -name '*.safetensors' -print -quit 2>/dev/null | grep -q .; then
      echo "== Downloading ${repo} -> ${target} =="
      mkdir -p "${target}"
      local rev_args=()
      [[ -n "${rev}" ]] && rev_args=(--revision "${rev}")
      env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
        hf download "${repo}" "${rev_args[@]}" --local-dir "${target}"
    fi
    # Expose pinned org/repo@rev directly inside HF_HUB_CACHE via zero-copy symlinks
    if [[ -n "${rev}" && -d "${target}" ]]; then
      local cache_repo="${D}/home/.cache/huggingface/hub/models--${repo/\//--}"
      mkdir -p "${cache_repo}/snapshots" "${cache_repo}/refs"
      ln -sfn "${target}" "${cache_repo}/snapshots/${rev}"
      printf '%s\n' "${rev}" > "${cache_repo}/refs/main"
    fi
  done
}

build_sglang_and_areal_venvs() {
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY \
    UV_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL PIP_EXTRA_INDEX_URL || true
  export UV_CACHE_DIR="${UV_CACHE}"
  export UV_LINK_MODE=copy
  export UV_DEFAULT_INDEX=https://pypi.org/simple
  export PIP_INDEX_URL=https://pypi.org/simple
  export SGLANG_BUILD_RUST_EXTS=none
  export UV_HTTP_TIMEOUT=600
  # Shallow git clones of sglang lack v*.*.* tags, causing setuptools-scm to emit 0.0.0.dev0
  # which fails AReaL's sglang>=0.5.10.post1 guard. Pin a PEP 440 version matching this commit.
  export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="0.5.24.dev0+g${SGLANG_B300_COMMIT:0:8}"

  local py_sys
  py_sys="$(command -v python3.12 || command -v python3)"
  mkdir -p "${SGL_STACK}" "${UV_CACHE}"

  # 1. SGLang source @ proven B300 commit
  if [[ ! -d "${SGL_STACK}/src/.git" ]]; then
    if [[ -d "${SHARED_SGLANG_DIR}/src/.git" ]]; then
      git clone "${SHARED_SGLANG_DIR}/src" "${SGL_STACK}/src"
    else
      git clone https://github.com/sgl-project/sglang.git "${SGL_STACK}/src"
    fi
    git -C "${SGL_STACK}/src" checkout "${SGLANG_B300_COMMIT}"
  fi

  # 2. Standalone SGLang B300 serving venv under $D/sglang-b300/venv
  if [[ ! -x "${SGL_STACK}/venv/bin/python" ]]; then
    uv venv --python "${py_sys}" "${SGL_STACK}/venv"
  fi
  local sgl_py="${SGL_STACK}/venv/bin/python"
  if ! "${sgl_py}" -c "import torch, sglang, flashinfer, httpx, aiohttp" >/dev/null 2>&1; then
    echo "== Installing SGLang B300 serving stack into ${SGL_STACK}/venv =="
    uv --no-config pip install --python "${sgl_py}" setuptools setuptools-scm wheel torch==2.15.0
    uv --no-config pip install --python "${sgl_py}" --no-sources --no-build-isolation -e "${SGL_STACK}/src/python" httpx aiohttp tiktoken
    uv --no-config pip freeze --python "${sgl_py}" > "${SGL_STACK}/requirements.lock.txt"
  fi
  if [[ ! -d "${SGL_STACK}/flashinfer-cubins" ]]; then
    if [[ -d "${SHARED_SGLANG_DIR}/flashinfer-cubins" ]]; then
      ln -sfn "${SHARED_SGLANG_DIR}/flashinfer-cubins" "${SGL_STACK}/flashinfer-cubins"
    else
      mkdir -p "${SGL_STACK}/flashinfer-cubins"
      FLASHINFER_CUBIN_DIR="${SGL_STACK}/flashinfer-cubins" "${SGL_STACK}/venv/bin/flashinfer" download-cubin || true
    fi
  fi
  cat > "${SGL_STACK}/activate.sh" <<ACT
export STACK="${SGL_STACK}"
source "\$STACK/venv/bin/activate"
export CUDA_HOME="\$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="\$CUDA_HOME/bin:\$PATH"
export FLASHINFER_CUBIN_DIR="\$STACK/flashinfer-cubins"
export CPATH="\$CUDA_HOME/include:\$CUDA_HOME/cccl\${CPATH:+:\$CPATH}"
export CPLUS_INCLUDE_PATH="/usr/local/cuda/include\${CPLUS_INCLUDE_PATH:+:\$CPLUS_INCLUDE_PATH}"
export LIBRARY_PATH="\$CUDA_HOME/lib:/usr/local/cuda/lib64\${LIBRARY_PATH:+:\$LIBRARY_PATH}"
export LD_LIBRARY_PATH="\$CUDA_HOME/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
ACT

  # 3. AReaL B300 training venv under $D/Areal/.venv (Blackwell sm_103 torch==2.15.0 + sglang)
  if [[ ! -x "${REPO}/.venv/bin/python" ]]; then
    uv venv --python "${py_sys}" "${REPO}/.venv"
  fi
  local areal_py="${REPO}/.venv/bin/python"
  if ! PYTHONPATH="${REPO}" "${areal_py}" -c "import torch, sglang, flash_attn.cute, areal, areal.trainer, swanlab, tau2, omegaconf, hydra, litellm, wandb, datasets; from areal.utils import pkg_version; assert pkg_version.is_version_greater_or_equal('sglang', '0.5.10.post1'); from examples.tau2.contracts import validate_installed_tau2_revision; validate_installed_tau2_revision()" >/dev/null 2>&1; then
    echo "== Installing AReaL B300 training venv into ${REPO}/.venv =="
    uv --no-config pip install --python "${areal_py}" setuptools setuptools-scm wheel hatchling editables torch==2.15.0 torchvision torchaudio
    uv --no-config pip install --python "${areal_py}" --no-sources --no-build-isolation --reinstall-package sglang -e "${SGL_STACK}/src/python"
    uv --no-config pip install --python "${areal_py}" \
      torchdata huggingface_hub "datasets>=3.0.0" "mistral-common>=1.11.1" peft \
      qwen_agent openai-agents anthropic "litellm[proxy]>=1.81.3" langchain langchain-openai \
      pandas matplotlib seaborn "pillow>=12.1.1" pylatexenc zstandard setproctitle nltk \
      sentencepiece einops orjson tqdm rich pydantic PyYAML "omegaconf==2.4.0.dev2" "hydra-core==1.4.0.dev1" \
      packaging lark tabulate pybase64 msgspec "math-verify==0.9.0" python-dotenv json5 psutil \
      nvidia-ml-py ninja numba blosc "pybind11>=2.10.0" "networkx==3.3" aiofiles "aiohttp>=3.13.3,<4" \
      "httpx[socks]>=0.28.1" pyzmq regex python_dateutil word2number pebble timeout-decorator prettytable \
      h5py "mathruler==0.1.0" wandb tensorboardx trackio colorama colorlog "swanboard==0.1.9b1" "swanlab[dashboard]==0.6.12" "ray[default]" redis \
      "fastapi>=0.115.12" uvicorn "uvloop>=0.21.0" flask "tenacity>=8.2.0" \
      "latex2sympy2-extended==1.11.0" "sympy==1.14.0" loguru toml typer addict deepdiff docstring-parser pytest pytest-asyncio
    # Blackwell native FlashAttention-4 (CuTeDSL varlen attention) + optional offload/weight-sync packages
    uv --no-config pip install --python "${areal_py}" flash-attn-4
    uv --no-config pip install --python "${areal_py}" torch_memory_saver || say WARN "torch_memory_saver optional install skipped on cu132"
    uv --no-config pip install --python "${areal_py}" awex==0.8.1 || say WARN "awex optional install skipped on cu132"
    uv --no-config pip install --python "${areal_py}" --no-deps --no-build-isolation -e "${REPO}"
    uv --no-config pip install --python "${areal_py}" --no-deps --no-build-isolation --reinstall-package tau2 \
      "tau2 @ git+https://github.com/sierra-research/tau2-bench.git@b7ea9074c1cba482b30687fecdb5c8425fd6f619"
  fi
}

run_checks() {
  echo "== B300 Workspace Verification (${D}) =="
  if gpu_info=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null) && [[ -n "${gpu_info}" ]]; then
    local n_gpu
    n_gpu=$(printf '%s\n' "${gpu_info}" | wc -l)
    say OK "GPUs (${n_gpu}x): $(printf '%s\n' "${gpu_info}" | head -n 1)"
  else
    say FAIL "nvidia-smi failed"
  fi

  if command -v pueue >/dev/null 2>&1 && pueue status >/dev/null 2>&1; then
    say OK "pueue daemon running"
  else
    say FAIL "pueue daemon not reachable"
  fi

  if [[ -d "${REPO}/.git" ]]; then
    say OK "AReaL repo ${REPO} ($(git -C "${REPO}" rev-parse --short HEAD))"
  else
    say FAIL "missing AReaL git checkout at ${REPO}"
  fi

  for rel in "${REQUIRED_DATASETS[@]}"; do
    if [[ -e "${DATASETS_DIR}/${rel}" ]]; then
      say OK "dataset ${rel}"
    else
      say FAIL "missing dataset ${DATASETS_DIR}/${rel}"
    fi
  done

  for m in Qwen3.8-27B Qwen3.8-27B-FP8; do
    if [[ -e "${MODELS_DIR}/${m}" ]]; then
      say OK "shared model ${m}"
    else
      say WARN "shared model link missing: ${MODELS_DIR}/${m}"
    fi
  done
  for spec in "${MODEL_SPECS[@]}"; do
    IFS='|' read -r dir_name _ _ <<< "${spec}"
    if [[ -d "${MODELS_DIR}/${dir_name}" ]] && find "${MODELS_DIR}/${dir_name}" -maxdepth 2 -name '*.safetensors' -print -quit 2>/dev/null | grep -q .; then
      say OK "model ${dir_name}"
    else
      say FAIL "missing model weights ${MODELS_DIR}/${dir_name}"
    fi
  done

  if [[ -d "${BENCHMARK_DIR}/tau2-bench/.git" && -d "${BENCHMARK_DIR}/agentnoisebench/.git" ]]; then
    say OK "benchmarks tau2-bench + agentnoisebench present"
  else
    say FAIL "missing benchmark repos under ${BENCHMARK_DIR}"
  fi

  if [[ -r "${D}/bin/gateway.py" && -s "${D}/home/.config/local-user-gateway.key" ]]; then
    say OK "gateway.py + local-user-gateway.key ready"
  else
    say FAIL "missing gateway.py or local-user-gateway.key under ${D}"
  fi

  if [[ -s "${D}/home/.netrc" ]] && grep -q "api.wandb.ai" "${D}/home/.netrc" 2>/dev/null; then
    [[ -e /root/.netrc ]] || ln -sfn "${D}/home/.netrc" /root/.netrc
    say OK "W&B credentials ready (${D}/home/.netrc -> /root/.netrc)"
  elif [[ -s /root/.netrc ]] && grep -q "api.wandb.ai" /root/.netrc 2>/dev/null; then
    say OK "W&B credentials ready (/root/.netrc)"
  else
    say WARN "W&B credentials not found in ${D}/home/.netrc (runs will default to WANDB_MODE=offline)"
  fi

  # Note: when gpu-guard is active outside pueue, torch.cuda.is_available() returns False
  # by design until run inside a pueue GPU group; check imports + CUDA build version cleanly.
  if [[ -x "${SGL_STACK}/venv/bin/python" ]] && "${SGL_STACK}/venv/bin/python" -c "import torch, sglang, flashinfer; assert torch.version.cuda; gpus = torch.cuda.device_count() if torch.cuda.is_available() else 'gpu-guard'; print('sglang-b300 OK:', torch.__version__, sglang.__version__, 'gpus=', gpus)" 2>/dev/null; then
    say OK "SGLang B300 venv (${SGL_STACK}/venv)"
  else
    say FAIL "SGLang B300 venv check failed (${SGL_STACK}/venv)"
  fi

  if [[ -x "${REPO}/.venv/bin/python" ]] && PYTHONPATH="${REPO}" "${REPO}/.venv/bin/python" -c "import torch, sglang, areal, areal.trainer, swanlab, tau2; from areal.utils import pkg_version; assert pkg_version.is_version_greater_or_equal('sglang', '0.5.10.post1'); from examples.tau2.contracts import validate_installed_tau2_revision; validate_installed_tau2_revision(); assert torch.version.cuda; gpus = torch.cuda.device_count() if torch.cuda.is_available() else 'gpu-guard'; print('areal-b300 OK:', torch.__version__, 'sglang=', sglang.__version__, 'gpus=', gpus)" 2>/dev/null; then
    say OK "AReaL B300 venv (${REPO}/.venv)"
  else
    say FAIL "AReaL B300 venv check failed (${REPO}/.venv)"
  fi

  say OK "checkpoint root: ${PPO_RUNS_DIR} | eval root: ${EVAL_RUNS_DIR}"
  return "${rc}"
}

if [[ "${CHECK_ONLY}" -eq 0 ]]; then
  ensure_dirs
  ensure_pueue
  ensure_gateway_and_key
  [[ "${SKIP_DATASETS}" -eq 0 ]] && restore_datasets
  [[ "${SKIP_BENCHMARKS}" -eq 0 ]] && restore_benchmarks
  [[ "${SKIP_MODELS}" -eq 0 ]] && restore_models
  [[ "${SKIP_VENV}" -eq 0 ]] && build_sglang_and_areal_venvs
fi

run_checks
