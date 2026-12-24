#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Manage the 3 local SGLang user-simulator endpoints on an AiLab 8xH200 worker:
#   GPU 0         qwen38-27b  Qwen/Qwen3.8-27B-FP8         :30000 -> gateway :23000
#   GPU 1 (1/2)   qwen3-4b    Qwen/Qwen3-4B-Instruct-2507  :30001 -> gateway :23001
#   GPU 1 (2/2)   qwen35-4b   Qwen/Qwen3.5-4B              :30002 -> gateway :23002
#
# Reuses zjy's SGLang 0.5.23 stack and phai-dev's gateway.py/key read-only.
# All pids and logs live under $STATE_ROOT/run/<host>/<profile>/.
#
# Usage:
#   serve-local-users.sh start|stop|status|smoke [all|qwen38-27b|qwen3-4b|qwen35-4b]
set -euo pipefail
export UV_USE_IO_URING=0

WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT:-/root/phai-data/lgx}"
MODELS_ROOT="${AREAL_MODELS_ROOT:-${WORKSPACE_ROOT}/models}"
if [[ -z "${SGLANG_STACK:-}" ]]; then
  if [[ -x "${WORKSPACE_ROOT}/sglang-b300/venv/bin/python" ]]; then
    STACK="${WORKSPACE_ROOT}/sglang-b300"
  else
    STACK="/root/phai-data/zjy/sglang-qwen38"
  fi
else
  STACK="${SGLANG_STACK}"
fi
if [[ -z "${SGLANG_GATEWAY_PY:-}" ]]; then
  if [[ -r "${WORKSPACE_ROOT}/bin/gateway.py" ]]; then
    GATEWAY_PY="${WORKSPACE_ROOT}/bin/gateway.py"
  elif [[ -r "${WORKSPACE_ROOT}/bin/sglang-local-users-recipe/gateway.py" ]]; then
    GATEWAY_PY="${WORKSPACE_ROOT}/bin/sglang-local-users-recipe/gateway.py"
  else
    GATEWAY_PY="/root/phai-dev/bin/sglang-serve/gateway.py"
  fi
else
  GATEWAY_PY="${SGLANG_GATEWAY_PY}"
fi
if [[ -z "${SGLANG_API_KEY_FILE:-}" ]]; then
  if [[ -s "${WORKSPACE_ROOT}/home/.config/local-user-gateway.key" ]]; then
    API_KEY_FILE="${WORKSPACE_ROOT}/home/.config/local-user-gateway.key"
  else
    API_KEY_FILE="/root/phai-dev/home/.config/phai-keys/sglang-gateway.key"
  fi
else
  API_KEY_FILE="${SGLANG_API_KEY_FILE}"
fi
STATE_ROOT="${SGLANG_LOCAL_USERS_STATE_ROOT:-${WORKSPACE_ROOT}/sglang-local-users}"
FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${WORKSPACE_ROOT}/sglang-qwen38-serve/workspace}"
DRIVER_LIB_DIR="${DRIVER_LIB_DIR:-/usr/lib/x86_64-linux-gnu}"
NVIDIA_DEV_GLOB="${NVIDIA_DEV_GLOB:-/dev/nvidia[0-9]*}"
NVIDIA_SMI_BIN="${NVIDIA_SMI_BIN:-/usr/bin/nvidia-smi}"
GATEWAY_HOST="${GATEWAY_HOST:-0.0.0.0}"
GATEWAY_MAX_BODY_MB="${GATEWAY_MAX_BODY_MB:-256}"
STARTUP_TIMEOUT_SECS="${STARTUP_TIMEOUT_SECS:-420}"

PROFILES=(qwen38-27b qwen3-4b qwen35-4b)

usage() {
  cat <<'EOF'
Usage: serve-local-users.sh <start|stop|status|smoke> [all|qwen38-27b|qwen3-4b|qwen35-4b]

Profiles (default GPU layout leaves GPUs 2-7 free for PPO training/eval):
  qwen38-27b   GPU 0   :30000 -> :23000  Qwen/Qwen3.8-27B-FP8 (fp8 + MTP, qwen3_coder + qwen3)
  qwen3-4b     GPU 1   :30001 -> :23001  Qwen/Qwen3-4B-Instruct-2507 (bf16, qwen, no reasoning)
  qwen35-4b    GPU 1   :30002 -> :23002  Qwen/Qwen3.5-4B (bf16, qwen3_coder + qwen3)
EOF
}

ACTION="${1:-}"
TARGET="${2:-all}"
case "${ACTION}" in
  start|stop|status|smoke) ;;
  -h|--help|help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

load_profile() {
  local p="$1"
  MODEL_ARGS=()
  case "$p" in
    qwen38-27b)
      GPU="${QWEN38_27B_GPU:-0}"
      SGLANG_PORT="${QWEN38_27B_SGLANG_PORT:-30000}"
      GATEWAY_PORT="${QWEN38_27B_GATEWAY_PORT:-23000}"
      if [[ -n "${QWEN38_27B_MODEL_PATH:-}" ]]; then
        MODEL_PATH="${QWEN38_27B_MODEL_PATH}"
      elif [[ -d "${MODELS_ROOT}/Qwen3.8-27B-FP8" ]]; then
        MODEL_PATH="${MODELS_ROOT}/Qwen3.8-27B-FP8"
      elif [[ -d "/root/phai-data/shared/models/Qwen3.8-27B-FP8" ]]; then
        MODEL_PATH="/root/phai-data/shared/models/Qwen3.8-27B-FP8"
      elif [[ -d "${MODELS_ROOT}/Qwen3.8-27B" ]]; then
        MODEL_PATH="${MODELS_ROOT}/Qwen3.8-27B"
      elif [[ -d "/root/phai-data/shared/models/Qwen3.8-27B" ]]; then
        MODEL_PATH="/root/phai-data/shared/models/Qwen3.8-27B"
      else
        MODEL_PATH="/root/phai-data/yzc/models/Qwen3.8-27B"
      fi
      SERVED_MODEL_NAME="Qwen/Qwen3.8-27B-FP8"
      CONTEXT_LENGTH="${QWEN38_27B_CONTEXT_LENGTH:-262144}"
      EXPECT_REASONING=1
      MODEL_ARGS=(
        --tool-call-parser qwen3_coder
        --reasoning-parser qwen3
        --dtype bfloat16
        --kv-cache-dtype fp8_e4m3
        --mamba-ssm-dtype bfloat16
        --chunked-prefill-size "${QWEN38_27B_CHUNKED_PREFILL_SIZE:-8192}"
        --mem-fraction-static "${QWEN38_27B_MEM_FRACTION:-0.80}"
        --max-running-requests "${QWEN38_27B_MAX_RUNNING:-16}"
        --cuda-graph-max-bs-decode "${QWEN38_27B_MAX_RUNNING:-16}"
        --speculative-algorithm NEXTN
        --speculative-num-steps 3
        --speculative-eagle-topk 1
        --speculative-num-draft-tokens 4
      )
      if [[ "${MODEL_PATH}" != *-FP8 && "${MODEL_PATH}" != *-fp8 ]]; then
        MODEL_ARGS+=(--quantization fp8)
      fi
      ;;
    qwen3-4b)
      GPU="${QWEN3_4B_GPU:-1}"
      SGLANG_PORT="${QWEN3_4B_SGLANG_PORT:-30001}"
      GATEWAY_PORT="${QWEN3_4B_GATEWAY_PORT:-23001}"
      MODEL_PATH="${QWEN3_4B_MODEL_PATH:-${MODELS_ROOT}/Qwen3-4B-Instruct-2507}"
      SERVED_MODEL_NAME="Qwen/Qwen3-4B-Instruct-2507"
      CONTEXT_LENGTH="${QWEN3_4B_CONTEXT_LENGTH:-65536}"
      EXPECT_REASONING=0
      # Qwen3-4B-Instruct-2507 emits Hermes <tool_call>{...}</tool_call> -> parser `qwen`
      # (not deprecated `qwen25`). No <think> block, so no --reasoning-parser.
      MODEL_ARGS=(
        --tool-call-parser qwen
        --dtype bfloat16
        --kv-cache-dtype auto
        --mem-fraction-static "${QWEN3_4B_MEM_FRACTION:-0.40}"
        --max-running-requests "${QWEN3_4B_MAX_RUNNING:-128}"
        --cuda-graph-max-bs-decode "${QWEN3_4B_MAX_RUNNING:-128}"
      )
      ;;
    qwen35-4b)
      GPU="${QWEN35_4B_GPU:-1}"
      SGLANG_PORT="${QWEN35_4B_SGLANG_PORT:-30002}"
      GATEWAY_PORT="${QWEN35_4B_GATEWAY_PORT:-23002}"
      MODEL_PATH="${QWEN35_4B_MODEL_PATH:-${MODELS_ROOT}/Qwen3.5-4B}"
      SERVED_MODEL_NAME="Qwen/Qwen3.5-4B"
      CONTEXT_LENGTH="${QWEN35_4B_CONTEXT_LENGTH:-65536}"
      EXPECT_REASONING=1
      # Qwen3.5-4B uses <function=...> tool calls (`qwen3_coder`) and <think> blocks (`qwen3`).
      MODEL_ARGS=(
        --tool-call-parser qwen3_coder
        --reasoning-parser qwen3
        --dtype bfloat16
        --kv-cache-dtype auto
        --mem-fraction-static "${QWEN35_4B_MEM_FRACTION:-0.40}"
        --max-running-requests "${QWEN35_4B_MAX_RUNNING:-128}"
        --cuda-graph-max-bs-decode "${QWEN35_4B_MAX_RUNNING:-128}"
      )
      ;;
    *)
      echo "serve-local-users.sh: unknown profile '$p' (expected all|${PROFILES[*]})" >&2
      exit 2
      ;;
  esac
  RUN_DIR="$STATE_ROOT/run/$(hostname -s)/$p"
}

resolve_targets() {
  if [[ "$TARGET" == "all" ]]; then
    TARGETS=("${PROFILES[@]}")
  else
    load_profile "$TARGET"
    TARGETS=("$TARGET")
  fi
}

alive() {
  local pidfile="$1" frag="$2"
  [[ -f "$pidfile" ]] || return 1
  local pid
  pid=$(cat "$pidfile" 2>/dev/null || true)
  [[ -n "$pid" && -r "/proc/$pid/cmdline" ]] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" | grep -qF -- "$frag"
}

check_health() {
  local port="$1"
  python3 -I - "$port" "$API_KEY_FILE" <<'PY'
import sys, urllib.request
key = open(sys.argv[2]).read().strip()
req = urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/health",
    headers={"Authorization": "Bearer " + key},
)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
resp = opener.open(req, timeout=5)
sys.exit(0 if resp.status == 200 else 1)
PY
}

wait_healthy() {
  local p="$1"
  load_profile "$p"
  local deadline=$((SECONDS + STARTUP_TIMEOUT_SECS))
  while (( SECONDS < deadline )); do
    if check_health "$GATEWAY_PORT" 2>/dev/null; then
      echo "[$p] healthy on :$GATEWAY_PORT (sglang :$SGLANG_PORT, gpu $GPU)"
      return 0
    fi
    if ! alive "$RUN_DIR/sglang.pid" "sglang.launch_server"; then
      echo "[$p] FAILED: sglang process exited before becoming healthy. Tail of $RUN_DIR/sglang.log:" >&2
      tail -n 40 "$RUN_DIR/sglang.log" >&2 || true
      return 1
    fi
    sleep 3
  done
  echo "[$p] TIMEOUT after ${STARTUP_TIMEOUT_SECS}s waiting for :$GATEWAY_PORT. Tail of $RUN_DIR/sglang.log:" >&2
  tail -n 40 "$RUN_DIR/sglang.log" >&2 || true
  return 1
}

has_gpu() {
  if compgen -G "$NVIDIA_DEV_GLOB" >/dev/null 2>&1; then
    return 0
  fi
  if [[ -x "$NVIDIA_SMI_BIN" ]] && LD_LIBRARY_PATH="$DRIVER_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$NVIDIA_SMI_BIN" -L >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

start_one() {
  local p="$1"
  load_profile "$p"
  has_gpu || { echo "serve-local-users.sh: no GPU here; run on a GPU worker" >&2; exit 2; }
  [[ -d "$MODEL_PATH" ]] || { echo "[$p] missing model path: $MODEL_PATH" >&2; exit 1; }
  [[ -s "$API_KEY_FILE" ]] || { echo "[$p] missing API key file: $API_KEY_FILE" >&2; exit 1; }
  [[ -r "$GATEWAY_PY" ]] || { echo "[$p] missing gateway script: $GATEWAY_PY" >&2; exit 1; }
  [[ -x "$STACK/venv/bin/python" ]] || { echo "[$p] missing SGLang venv: $STACK/venv/bin/python" >&2; exit 1; }

  mkdir -p "$RUN_DIR/cuda-lib" "$FLASHINFER_WORKSPACE_BASE"
  ln -sfn "$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13" "$RUN_DIR/cuda-lib/libcudart.so"

  echo "[$p] model=$SERVED_MODEL_NAME gpu=$GPU sglang=$SGLANG_PORT gateway=$GATEWAY_PORT"
  if alive "$RUN_DIR/sglang.pid" "sglang.launch_server"; then
    echo "[$p] sglang already running (pid $(cat "$RUN_DIR/sglang.pid"))"
  else
    local cu13_include="$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/include"
    local dp_size
    dp_size=$(echo "$GPU" | tr , '\n' | grep -c .)
    (
      unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
      export LD_LIBRARY_PATH="$DRIVER_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export LIBRARY_PATH="$RUN_DIR/cuda-lib:$DRIVER_LIB_DIR:$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
      if [[ -d "$STACK/toolchain-nvcc130/nvidia/cu13" ]]; then
        export CUDA_HOME="$STACK/toolchain-nvcc130/nvidia/cu13"
      else
        export CUDA_HOME="$STACK/venv/lib/python3.12/site-packages/nvidia/cu13"
      fi
      export PATH="$STACK/venv/bin:$CUDA_HOME/bin:$PATH"
      export NVCC_PREPEND_FLAGS="-Xcompiler -idirafter,$cu13_include/cccl -Xcompiler -idirafter,$cu13_include${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"
      export FLASHINFER_CUBIN_DIR="$STACK/flashinfer-cubins"
      export FLASHINFER_WORKSPACE_BASE="$FLASHINFER_WORKSPACE_BASE"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      export CUDA_VISIBLE_DEVICES="$GPU"
      export HF_HUB_OFFLINE=1
      export TRANSFORMERS_OFFLINE=1
      export OMP_NUM_THREADS=8
      exec setsid nohup bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$RUN_DIR/sglang.pid" \
        "$STACK/venv/bin/python" -m sglang.launch_server \
        --model-path "$MODEL_PATH" \
        --served-model-name "$SERVED_MODEL_NAME" \
        --host 127.0.0.1 \
        --port "$SGLANG_PORT" \
        --tp-size 1 \
        --dp-size "$dp_size" \
        --context-length "$CONTEXT_LENGTH" \
        "${MODEL_ARGS[@]}" \
        > "$RUN_DIR/sglang.log" 2>&1 < /dev/null
    ) &
    local wait_i=0
    while [[ ! -s "$RUN_DIR/sglang.pid" && wait_i -lt 50 ]]; do sleep 0.1; wait_i=$((wait_i + 1)); done
    echo "[$p] sglang started (pid $(cat "$RUN_DIR/sglang.pid" 2>/dev/null || echo unknown)), log $RUN_DIR/sglang.log"
  fi

  if alive "$RUN_DIR/gateway.pid" "gateway.py"; then
    echo "[$p] gateway already running (pid $(cat "$RUN_DIR/gateway.pid"))"
  else
    (
      unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
      export API_KEY_FILE SGLANG_PORT GATEWAY_PORT GATEWAY_MAX_BODY_MB GATEWAY_HOST
      exec setsid nohup bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$RUN_DIR/gateway.pid" \
        "$STACK/venv/bin/python" "$GATEWAY_PY" \
        > "$RUN_DIR/gateway.log" 2>&1 < /dev/null
    ) &
    local wait_g=0
    while [[ ! -s "$RUN_DIR/gateway.pid" && wait_g -lt 50 ]]; do sleep 0.1; wait_g=$((wait_g + 1)); done
    echo "[$p] gateway started (pid $(cat "$RUN_DIR/gateway.pid" 2>/dev/null || echo unknown)) on $GATEWAY_HOST:$GATEWAY_PORT"
  fi
}

stop_one() {
  local p="$1"
  load_profile "$p"
  echo "[$p] stopping"
  for name in gateway sglang; do
    local pf="$RUN_DIR/$name.pid"
    if [[ -f "$pf" ]]; then
      local pid
      pid=$(cat "$pf" 2>/dev/null || true)
      if [[ -n "$pid" ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      fi
      rm -f "$pf"
      echo "[$p] $name stopped"
    fi
  done
}

status_one() {
  local p="$1"
  load_profile "$p"
  local s_state="stopped" g_state="stopped" h_state="not_ready"
  if alive "$RUN_DIR/sglang.pid" "sglang.launch_server"; then
    s_state="running($(cat "$RUN_DIR/sglang.pid"))"
  fi
  if alive "$RUN_DIR/gateway.pid" "gateway.py"; then
    g_state="running($(cat "$RUN_DIR/gateway.pid"))"
  fi
  if check_health "$GATEWAY_PORT" 2>/dev/null; then
    h_state="healthy"
  fi
  printf '%-12s gpu=%-2s sglang=:%-5s(%-15s) gateway=:%-5s(%-15s) health=%s\n' \
    "$p" "$GPU" "$SGLANG_PORT" "$s_state" "$GATEWAY_PORT" "$g_state" "$h_state"
}

smoke_one() {
  local p="$1"
  load_profile "$p"
  python3 -I - "$p" "$GATEWAY_PORT" "$SERVED_MODEL_NAME" "$API_KEY_FILE" "$EXPECT_REASONING" <<'PY'
import json
import sys
import urllib.request

profile, port, model, key_file, expect_reasoning = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    int(sys.argv[5]),
)
key = open(key_file).read().strip()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = f"http://127.0.0.1:{port}"


def req_json(path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
        method="POST" if payload is not None else "GET",
    )
    with opener.open(req, timeout=120) as resp:
        assert resp.status == 200, f"{path} status={resp.status}"
        return json.loads(resp.read().decode("utf-8"))


# 1. /v1/models
models_resp = req_json("/v1/models")
model_ids = [m["id"] for m in models_resp.get("data", [])]
assert model in model_ids, f"[{profile}] expected model {model} in {model_ids}"

# 2. Tool-call parsing check aligned with training parameters (temp=0, top_p=1, max_tokens=4096)
tool_payload = {
    "model": model,
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 4096,
    "messages": [
        {
            "role": "system",
            "content": "You are a helpful assistant. Use the provided tool to answer.",
        },
        {
            "role": "user",
            "content": "Please check the weather in Shanghai by calling get_weather.",
        },
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                    },
                    "required": ["city"],
                },
            },
        }
    ],
    "tool_choice": "auto",
}
if expect_reasoning:
    # Align with training user/judge requests: thinking disabled by default.
    tool_payload["chat_template_kwargs"] = {"enable_thinking": False}

tool_resp = req_json("/v1/chat/completions", tool_payload)
tool_msg = tool_resp["choices"][0]["message"]
tool_calls = tool_msg.get("tool_calls") or []
tool_content = tool_msg.get("content") or ""
assert len(tool_calls) >= 1, (
    f"[{profile}] tool_calls empty! content={tool_content!r} "
    f"reasoning={tool_msg.get('reasoning_content')!r}"
)
fn = tool_calls[0]["function"]
assert fn["name"] == "get_weather", f"[{profile}] wrong tool name: {fn}"
parsed_args = json.loads(fn["arguments"])
assert "shanghai" in str(parsed_args.get("city", "")).lower(), (
    f"[{profile}] unexpected tool args: {parsed_args}"
)
for bad in ("<tool_call>", "<function=", "</tool_call>"):
    assert bad not in tool_content, f"[{profile}] leaked raw tool tag {bad!r} in content: {tool_content!r}"

# 3. Reasoning parser & non-thinking training-aligned check (max_tokens=4096)
if expect_reasoning:
    # 3a. Thinking disabled (actual τ² user/judge training setting)
    nothink_resp = req_json(
        "/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 4096,
            "messages": [
                {"role": "user", "content": "Compute 17 * 23. Reply with just the number."}
            ],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    nt_msg = nothink_resp["choices"][0]["message"]
    nt_reasoning = nt_msg.get("reasoning_content") or ""
    nt_content = nt_msg.get("content") or ""
    assert nt_reasoning.strip() == "", (
        f"[{profile}] expected empty reasoning_content with enable_thinking=False, got {nt_reasoning!r}"
    )
    assert "391" in nt_content, f"[{profile}] unexpected nothink reply: {nt_content!r}"
    for bad in ("<think>", "</think>"):
        assert bad not in nt_content, f"[{profile}] leaked {bad!r} in nothink content: {nt_content!r}"

    # 3b. Thinking enabled with full training max_tokens=4096
    think_resp = req_json(
        "/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 4096,
            "messages": [
                {"role": "user", "content": "Compute 17 * 23. Give the final number."}
            ],
        },
    )
    t_msg = think_resp["choices"][0]["message"]
    t_reasoning = t_msg.get("reasoning_content") or ""
    t_content = t_msg.get("content") or ""
    assert len(t_reasoning.strip()) > 0, (
        f"[{profile}] expected non-empty reasoning_content when thinking enabled; "
        f"content={t_content!r}"
    )
    assert "391" in t_content, (
        f"[{profile}] thinking mode at max_tokens=4096 did not finish answer; "
        f"think_len={len(t_reasoning)} content={t_content!r}"
    )
    for bad in ("<think>", "</think>"):
        assert bad not in t_content, f"[{profile}] leaked {bad!r} into content: {t_content!r}"
    t_tokens = (think_resp.get("usage") or {}).get("completion_tokens")
    nt_tokens = (nothink_resp.get("usage") or {}).get("completion_tokens")
    print(
        f"[{profile}] PASS | model={model} | tool_call={fn['name']}({parsed_args}) | "
        f"nothink={nt_content.strip()[:20]!r} ({nt_tokens} tok) | "
        f"think_len={len(t_reasoning)} content={t_content.strip()[:20]!r} ({t_tokens} tok)"
    )
else:
    plain_resp = req_json(
        "/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with the number."}],
        },
    )
    p_msg = plain_resp["choices"][0]["message"]
    p_reasoning = p_msg.get("reasoning_content") or ""
    p_content = p_msg.get("content") or ""
    assert p_reasoning == "", f"[{profile}] unexpected reasoning_content: {p_reasoning!r}"
    assert "391" in p_content, f"[{profile}] unexpected plain reply: {p_content!r}"
    for bad in ("<think>", "</think>"):
        assert bad not in p_content, f"[{profile}] leaked {bad!r} in content: {p_content!r}"
    p_tokens = (plain_resp.get("usage") or {}).get("completion_tokens")
    print(
        f"[{profile}] PASS | model={model} | tool_call={fn['name']}({parsed_args}) | "
        f"plain={p_content.strip()[:40]!r} ({p_tokens} tok) | reasoning=none"
    )
PY
}

resolve_targets

case "$ACTION" in
  start)
    if [[ "$TARGET" == "all" ]]; then
      # Serialize launches whenever profiles share the same GPU so SGLang's
      # `pre_model_load_memory` baseline never races another model's weight load.
      start_one qwen38-27b
      if [[ "${QWEN38_27B_GPU:-0}" == "${QWEN3_4B_GPU:-1}" ]]; then
        wait_healthy qwen38-27b
      fi
      start_one qwen3-4b
      wait_healthy qwen3-4b
      if [[ "${QWEN38_27B_GPU:-0}" != "${QWEN3_4B_GPU:-1}" && "${QWEN38_27B_GPU:-0}" == "${QWEN35_4B_GPU:-1}" ]]; then
        wait_healthy qwen38-27b
      fi
      start_one qwen35-4b
      if [[ "${QWEN38_27B_GPU:-0}" != "${QWEN3_4B_GPU:-1}" && "${QWEN38_27B_GPU:-0}" != "${QWEN35_4B_GPU:-1}" ]]; then
        wait_healthy qwen38-27b
      fi
      wait_healthy qwen35-4b
    else
      start_one "$TARGET"
      wait_healthy "$TARGET"
    fi
    ;;
  stop)
    for p in "${TARGETS[@]}"; do stop_one "$p"; done
    ;;
  status)
    for p in "${TARGETS[@]}"; do status_one "$p"; done
    ;;
  smoke)
    for p in "${TARGETS[@]}"; do smoke_one "$p"; done
    ;;
esac
