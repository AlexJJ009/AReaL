#!/usr/bin/env python3
"""Unified, auto-discovering, resumable 8-GPU/worker evaluator (V2) for:

  Phase A: τ²-bench 3-user matrix (Airline 20 + Retail 40, repeats=4, temp=0.0)
           -> GPU 0-1 permanent 3-user services + GPU 2-7 (6 policy GPUs = 8/8 GPUs).

  Phase B: AgentNoiseBench full 3-user x 12-condition matrix (Airline 20 + Retail 40 test split,
           72 runs/ckpt = 3 users x 2 domains x 12 conditions):
           -> GPU 0 (:23000, permanent 27B, bs=16) + GPUs 2,3,4,5 (:30010..:30040,
              4x temp Qwen3.8-27B-FP8 w/ NEXTN MTP, bs=32) = 5x 27B (144 decode slots)
              fronted by a request-level weighted Load-Balancing HTTP Proxy (:30099) that
              enforces `enable_thinking=false` and `max_tokens=4096` for full alignment
              across user_27b, NL judge, tool-noise injector (make_noisy.py), and
              deviation audit judge (deviation_audit.py).
           -> GPU 1 (:23001/:23002, permanent Qwen3-4B & Qwen3.5-4B users, untouched).
           -> GPUs 6,7: co-locate up to 3x 4B policy checkpoints per H200 GPU
              (6 checkpoints simultaneously resident, zero reload bubbles).

Also provides `--gate-v2` for a 3-5 minute live 8-GPU verification & throughput gate:
  - Pre-flight GPU 2-7 cleanup & VRAM < 1000 MiB assertion (GPU 0-1 protected)
  - Parallel 4x extra 27B (bs=32, NEXTN) + 2x (3x 4B policy co-located) startup & VRAM check
  - Live AgentNoiseBench micro-benchmark through the LB proxy across all 3 users &
    tool/user noise conditions, auditing noise injection rate, deviation audit validity,
    proxy balance, 8-GPU utilization, and tasks/min -> GATE_V2_REPORT.md
  - Post-teardown GPU 2-7 VRAM reclaim & GPU 0-1 health verification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

D = Path(os.environ.get("AREAL_WORKSPACE_ROOT", "/root/phai-data/lgx"))
REPO = D / "Areal"
PYTHON = str(REPO / ".venv/bin/python")
EVAL_RUNS_ROOT = Path(os.environ.get("EVAL_RUNS_ROOT", str(D / "eval-runs")))
PREV_TAU2_ROOT = EVAL_RUNS_ROOT / "20261129-a1-a2-baseline-3user-matrix"
OUT_ROOT = EVAL_RUNS_ROOT / "20261129-unified-tau2-noisebench"
TAU2_OUT = OUT_ROOT / "tau2"
NB_OUT = OUT_ROOT / "noisebench-ms200"
SUMMARY_PATH = OUT_ROOT / "SUMMARY-ms200.md"
ACTIVE_MAX_STEPS = 200
CLAIMS_DIR = OUT_ROOT / "_claims"


def resolve_nb_output_paths(
    max_steps: int,
    nb_subdir: str | None = None,
    summary_name: str | None = None,
) -> tuple[Path, Path]:
    """Resolve AgentNoiseBench output directory and summary file without mixing max_steps."""
    if nb_subdir:
        subdir = nb_subdir
    elif max_steps == 50:
        subdir = "noisebench"
    else:
        subdir = f"noisebench-ms{max_steps}"

    if summary_name:
        sname = summary_name
    elif subdir == "noisebench":
        sname = "SUMMARY.md"
    elif subdir == f"noisebench-ms{max_steps}":
        sname = f"SUMMARY-ms{max_steps}.md"
    else:
        sname = f"SUMMARY-{subdir}.md"

    return OUT_ROOT / subdir, OUT_ROOT / sname


BASE_CONFIG = str(OUT_ROOT / "eval_base_config.yaml")

NB_ROOT = D / "benchmark/agentnoisebench/tau2-bench-main"
NB_TAU2_BIN = str(NB_ROOT / ".venv/bin/tau2")
NB_DATA_DIR = str(NB_ROOT / "data")

BASE_MODEL_SPEC = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
_MODELS_DIR = Path(os.environ.get("AREAL_MODELS_ROOT", str(D / "models")))
_DIRECT_4B_DIR = _MODELS_DIR / "Qwen3-4B-Instruct-2507"
BASE_MODEL_SNAPSHOT = str(
    _DIRECT_4B_DIR
    if _DIRECT_4B_DIR.exists()
    else (
        D
        / "_artifacts/sao/env/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
    )
)
QWEN3_8B_MODEL_SPEC = "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
_DIRECT_8B_DIR = _MODELS_DIR / "Qwen3-8B"
_SHARED_QWEN3_8B_SNAPSHOT = Path(
    "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
)
_LOCAL_QWEN3_8B_SNAPSHOT = (
    D
    / "_artifacts/sao/env/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
)
QWEN3_8B_MODEL_SNAPSHOT = str(
    _DIRECT_8B_DIR
    if _DIRECT_8B_DIR.exists()
    else (
        _SHARED_QWEN3_8B_SNAPSHOT
        if _SHARED_QWEN3_8B_SNAPSHOT.exists()
        else _LOCAL_QWEN3_8B_SNAPSHOT
    )
)

# Permanent local user-simulator gateway endpoints on GPU 0 & GPU 1
LOCAL_27B_URL = "http://127.0.0.1:23000"
LOCAL_3_4B_URL = "http://127.0.0.1:23001"
LOCAL_35_4B_URL = "http://127.0.0.1:23002"
LOCAL_27B_MODEL = "Qwen/Qwen3.8-27B-FP8"
LOCAL_3_4B_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
LOCAL_35_4B_MODEL = "Qwen/Qwen3.5-4B"
LOCAL_3_4B_MODEL_PATH = os.environ.get(
    "LOCAL_3_4B_MODEL_PATH", str(D / "models/Qwen3-4B-Instruct-2507")
)
LOCAL_35_4B_MODEL_PATH = os.environ.get(
    "LOCAL_35_4B_MODEL_PATH", str(D / "models/Qwen3.5-4B")
)

# Qwen3.8-27B serving stack: prefer $D/sglang-b300 when present (B300), else AiLab zjy stack
_B300_STACK = D / "sglang-b300"
QWEN38_STACK = Path(
    os.environ.get(
        "SGLANG_STACK",
        str(
            _B300_STACK
            if (_B300_STACK / "venv/bin/python").exists()
            else Path("/root/phai-data/zjy/sglang-qwen38")
        ),
    )
)
QWEN38_STATE_ROOT = D / "sglang-qwen38-serve"
QWEN38_PYTHON = str(QWEN38_STACK / "venv/bin/python")
_DEFAULT_27B = (
    _MODELS_DIR / "Qwen3.8-27B"
    if (_MODELS_DIR / "Qwen3.8-27B").exists()
    else Path("/root/phai-data/yzc/models/Qwen3.8-27B")
)
QWEN38_MODEL_PATH = os.environ.get("QWEN38_MODEL_PATH", str(_DEFAULT_27B))
DRIVER_LIB_DIR = "/usr/lib/x86_64-linux-gnu"

# V2 8-GPU Phase B layout:
#   GPU 0 (permanent 27B) + GPUs 2,3,4,5 (4x temp 27B w/ NEXTN, bs=32) = 5x 27B
#   GPU 1 (permanent 3-4B & 3.5-4B users)
#   GPUs 6,7 (co-locate up to 3x 4B policy checkpoints per GPU = 6 resident checkpoints)
EXTRA_27B_SPECS = [
    (2, 30010),
    (3, 30020),
    (4, 30030),
    (5, 30040),
]
NB_POLICY_GPUS = [6, 7]
NB_MAX_CKPTS_PER_GPU = 3
PROXY_3_4B_PORT = 30097
PROXY_35_4B_PORT = 30098
PROXY_27B_PORT = 30099
PROTECTED_GPUS = {0, 1}
CLEAN_VRAM_LIMIT_MIB = 1000

USERS = {
    "qwen3-4b": {
        "llm": f"openai/{LOCAL_3_4B_MODEL}",
        "url": f"{LOCAL_3_4B_URL}/v1",
        "concurrency": 64,
        "extra_overrides": ["~econfig.user_llm_args.extra_body"],
    },
    "qwen35-4b": {
        "llm": f"openai/{LOCAL_35_4B_MODEL}",
        "url": f"{LOCAL_35_4B_URL}/v1",
        "concurrency": 64,
        "extra_overrides": [
            "++econfig.user_llm_args.extra_body.chat_template_kwargs.enable_thinking=false"
        ],
    },
    "qwen38-27b": {
        "llm": f"openai/{LOCAL_27B_MODEL}",
        "url": f"{LOCAL_27B_URL}/v1",
        "concurrency": 48,
        "extra_overrides": [
            "++econfig.user_llm_args.extra_body.chat_template_kwargs.enable_thinking=false"
        ],
    },
}

NB_USERS = ("qwen38-27b", "qwen35-4b", "qwen3-4b")
NB_USER_ALIASES = {
    "qwen38-27b": "user_27b",
    "qwen35-4b": "user_qwen35_4b",
    "qwen3-4b": "user_qwen3_4b",
}
NB_DOMAINS = ("airline", "retail")
NB_CONDITIONS = [
    ("clean", "others", "original", 1),
    ("tool_wrong", "wrong", "original", 2),
    ("tool_fault", "fault", "original", 1),
    ("tool_induce", "induce", "original", 10),
    ("tool_redundant", "redundant", "original", 10),
    ("tool_incomplete", "incomplete", "original", 10),
    ("user_ambiguity", "others", "ambiguity", 1),
    ("user_topic_shift", "others", "topic_shift", 1),
    ("user_conflict", "others", "conflict", 1),
    ("user_redundancy", "others", "redundancy", 1),
    ("user_boundary", "others", "boundary", 1),
    ("user_cognition", "others", "cognition", 1),
]
# Longest-Processing-Time-First (LPT) ordering measured on ms200:
# retail (40 tasks) before airline (20 tasks), slowest stragglers (20-40 min) first.
NB_DOMAIN_LPT_RANK = {
    "retail": 0,
    "airline": 1,
}
NB_COND_LPT_RANK = {
    "user_cognition": 0,
    "user_boundary": 1,
    "tool_redundant": 2,
    "user_topic_shift": 3,
    "tool_induce": 4,
    "tool_incomplete": 5,
    "user_redundancy": 6,
    "user_ambiguity": 7,
    "user_conflict": 8,
    "tool_wrong": 9,
    "tool_fault": 10,
    "clean": 11,
}

ARM_ALIASES = {
    "a1-single-27b-ppo": "a1",
    "a2-multi-naive-ppo": "a2",
}
SKIP_ARMS = {"a3-multi-m1-uacritic"}  # aborted at step 26

PRINT_LOCK = threading.Lock()
PROC_LOCK = threading.Lock()
ACTIVE_PROCS: list[subprocess.Popen] = []


def log(msg: str) -> None:
    with PRINT_LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def register_proc(proc: subprocess.Popen) -> None:
    with PROC_LOCK:
        ACTIVE_PROCS.append(proc)


def unregister_proc(proc: subprocess.Popen) -> None:
    with PROC_LOCK:
        try:
            ACTIVE_PROCS.remove(proc)
        except ValueError:
            pass


def stop_process(proc: subprocess.Popen) -> None:
    unregister_proc(proc)
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=5)
        except Exception:
            pass


def stop_all_active_procs() -> None:
    with PROC_LOCK:
        procs = list(ACTIVE_PROCS)
    for p in procs:
        stop_process(p)


def _handle_signal(signum: int, _frame: object) -> None:
    log(f"Received signal {signum}; cleaning up all spawned child processes...")
    stop_all_active_procs()
    sys.exit(128 + signum)


def install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)


def load_gateway_key() -> str:
    key_file = D / "home/.config/local-user-gateway.env"
    for line in key_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        if "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == "TAU2_LOCAL_USER_API_KEY":
                return v.strip().strip("\"'")
    raise RuntimeError(f"TAU2_LOCAL_USER_API_KEY not found in {key_file}")


def query_gpu_stats() -> list[dict]:
    """Return per-GPU index, uuid, mem_used_mib, mem_total_mib, util_pct via /usr/bin/nvidia-smi."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{DRIVER_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    out = subprocess.check_output(
        [
            "/usr/bin/nvidia-smi",
            "--query-gpu=index,gpu_uuid,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        env=env,
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "mem_used": int(parts[2]),
                "mem_total": int(parts[3]),
                "util": int(parts[4]),
            }
        )
    return rows


def query_gpu_pids() -> dict[int, set[int]]:
    """Map GPU index -> set of compute PIDs currently holding VRAM on that GPU."""
    stats = query_gpu_stats()
    uuid_to_idx = {r["uuid"]: r["index"] for r in stats}
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{DRIVER_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    out = subprocess.check_output(
        [
            "/usr/bin/nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        env=env,
        text=True,
    )
    res: dict[int, set[int]] = {r["index"]: set() for r in stats}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] in uuid_to_idx:
            try:
                res[uuid_to_idx[parts[0]]].add(int(parts[1]))
            except ValueError:
                pass
    return res


def check_permanent_services(gw_key: str) -> dict[str, bool]:
    """Verify permanent GPU 0/1 services (:23000/:23001/:23002) respond HTTP 200 on /v1/models."""
    results = {}
    for name, base in (
        ("qwen38-27b:23000", LOCAL_27B_URL),
        ("qwen3-4b:23001", LOCAL_3_4B_URL),
        ("qwen35-4b:23002", LOCAL_35_4B_URL),
    ):
        req = urllib.request.Request(
            f"{base}/v1/models",
            headers={"Authorization": f"Bearer {gw_key}"},
        )
        ok = False
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                ok = resp.status == 200
        except Exception:
            ok = False
        results[name] = ok
    return results


def find_container_pids_for_gpus(target_gpus: set[int]) -> set[int]:
    """Find container-namespace PIDs whose CUDA_VISIBLE_DEVICES targets `target_gpus`
    and NEVER intersects PROTECTED_GPUS. Handles PID-namespaced pods where `nvidia-smi`
    reports host PIDs that cannot be signalled from inside the container.
    """
    matched: set[int] = set()
    my_pid = os.getpid()
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return matched
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid <= 1 or pid == my_pid:
            continue
        try:
            raw_env = (entry / "environ").read_bytes()
        except OSError:
            continue
        cvd = None
        for kv in raw_env.split(b"\x00"):
            if kv.startswith(b"CUDA_VISIBLE_DEVICES="):
                cvd = kv.split(b"=", 1)[1].decode("utf-8", errors="ignore").strip()
                break
        if not cvd:
            continue
        gpus: set[int] = set()
        valid = True
        for tok in cvd.split(","):
            tok = tok.strip()
            if tok.isdigit():
                gpus.add(int(tok))
            elif tok:
                valid = False
                break
        if not valid or not gpus:
            continue
        if gpus & PROTECTED_GPUS:
            continue
        if gpus & target_gpus:
            matched.add(pid)
    return matched


def ensure_gpus_clean(
    target_gpus: list[int], allow_kill: bool = True, phase: str = "pre-flight"
) -> list[dict]:
    """Assert target GPUs (never 0 or 1) have < CLEAN_VRAM_LIMIT_MIB used."""
    for g in target_gpus:
        if g in PROTECTED_GPUS:
            raise RuntimeError(f"Refusing to clean protected GPU {g}")

    stats = query_gpu_stats()
    by_idx = {r["index"]: r for r in stats}
    dirty = [
        g
        for g in target_gpus
        if by_idx.get(g, {}).get("mem_used", 0) >= CLEAN_VRAM_LIMIT_MIB
    ]
    if dirty and allow_kill:
        gpu_pids = query_gpu_pids()
        protected_pids = set()
        for pg in PROTECTED_GPUS:
            protected_pids |= gpu_pids.get(pg, set())
        protected_pids.add(os.getpid())

        stale_pids = set()
        for g in dirty:
            stale_pids |= gpu_pids.get(g, set()) - protected_pids
        stale_pids |= find_container_pids_for_gpus(set(dirty)) - protected_pids

        if stale_pids:
            log(f"[{phase}] Cleaning stale PIDs on GPUs {dirty}: {sorted(stale_pids)}")
            for pid in sorted(stale_pids):
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(8)
            gpu_pids2 = query_gpu_pids()
            still_alive = set()
            for g in dirty:
                still_alive |= gpu_pids2.get(g, set()) - protected_pids
            still_alive |= find_container_pids_for_gpus(set(dirty)) - protected_pids
            for pid in sorted(still_alive):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(5)
        else:
            time.sleep(5)

    stats = query_gpu_stats()
    by_idx = {r["index"]: r for r in stats}
    still_dirty = [
        (g, by_idx[g]["mem_used"])
        for g in target_gpus
        if g in by_idx and by_idx[g]["mem_used"] >= CLEAN_VRAM_LIMIT_MIB
    ]
    if still_dirty:
        raise RuntimeError(
            f"[{phase}] Target GPUs still hold >= {CLEAN_VRAM_LIMIT_MIB} MiB VRAM: {still_dirty}"
        )
    summary = ", ".join(
        f"G{g}={by_idx[g]['mem_used']}MiB" for g in target_gpus if g in by_idx
    )
    log(f"[{phase}] Clean GPU check PASSED ({summary})")
    return stats


class GPUMonitor:
    """Periodic nvidia-smi sampler writing CSV + computing per-GPU utilization/VRAM stats."""

    def __init__(self, csv_path: Path, interval_sec: float = 30.0) -> None:
        self.csv_path = csv_path
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._phase = "init"
        self._samples: dict[int, list[tuple[int, int]]] = {}
        self._thread: threading.Thread | None = None

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def reset_window(self) -> None:
        with self._lock:
            self._samples = {}

    def start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_hdr = not self.csv_path.exists()
        if write_hdr:
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["ts", "phase", "gpu", "util_pct", "mem_used_mib", "mem_total_mib"]
                )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rows = query_gpu_stats()
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                with self._lock:
                    phase = self._phase
                    for r in rows:
                        self._samples.setdefault(r["index"], []).append(
                            (r["util"], r["mem_used"])
                        )
                with open(self.csv_path, "a", newline="") as f:
                    w = csv.writer(f)
                    for r in rows:
                        w.writerow(
                            [
                                ts,
                                phase,
                                r["index"],
                                r["util"],
                                r["mem_used"],
                                r["mem_total"],
                            ]
                        )
            except Exception:
                pass
            self._stop.wait(self.interval_sec)

    def snapshot_summary(self) -> dict[int, dict]:
        with self._lock:
            out = {}
            for g, vals in sorted(self._samples.items()):
                if not vals:
                    continue
                utils = [u for u, _ in vals]
                mems = [m for _, m in vals]
                out[g] = {
                    "n": len(vals),
                    "util_avg": sum(utils) / len(utils),
                    "util_max": max(utils),
                    "mem_max": max(mems),
                }
            return out

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def rewrite_chat_payload(
    body: dict,
    force_disable_thinking: bool = True,
    default_max_tokens: int = 4096,
    default_temperature: float | None = 0.0,
) -> dict:
    """Normalize chat-completion JSON payloads for consistent non-thinking 27B eval.

    Fixes AgentNoiseBench's `make_noisy.py` and `deviation_audit.py`, which call
    `OpenAI().chat.completions.create()` directly without `chat_template_kwargs`,
    `max_tokens`, or `temperature`, accidentally activating Qwen3.8-27B's default
    thinking mode (12x-25x slowdown).
    """
    out = dict(body)
    if force_disable_thinking:
        raw_ctk = out.get("chat_template_kwargs")
        ctk = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
        ctk.setdefault("enable_thinking", False)
        out["chat_template_kwargs"] = ctk
    if out.get("max_tokens") is None and out.get("max_completion_tokens") is None:
        out["max_tokens"] = default_max_tokens
    if default_temperature is not None and out.get("temperature") is None:
        out["temperature"] = default_temperature
    return out


def extract_prefix_affinity_key(body: dict) -> str | None:
    """Derive a stable per-episode prefix-affinity key from chat-completion messages.

    In τ²-bench and AgentNoiseBench, messages[0] holds the per-task system/user_scenario
    prompt and messages[1] holds the opening turn. Hashing (model, messages[:2]) pins all
    subsequent turns of an episode to the same backend GPU (maximizing L1/L2 RadixCache
    reuse), while spreading distinct tasks and single-turn judge calls evenly.
    """
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None
    parts = [str(body.get("model") or "")]
    for m in msgs[:2]:
        if isinstance(m, dict):
            role = str(m.get("role") or "")
            content = m.get("content")
            if isinstance(content, list):
                content_str = json.dumps(content, sort_keys=True, ensure_ascii=False)[
                    :1024
                ]
            else:
                content_str = str(content or "")[:1024]
            parts.append(f"{role}:{content_str}")
    return "|".join(parts)


class WeightedBackendPool:
    """Thread-safe weighted router with bounded-load prefix affinity across N backends."""

    def __init__(self, backends: list[dict], affinity_slack: float = 0.25) -> None:
        if not backends:
            raise ValueError("WeightedBackendPool requires at least one backend")
        self._lock = threading.Lock()
        self._affinity_slack = affinity_slack
        self._backends: list[dict] = []
        for b in backends:
            parsed = urllib.parse.urlparse(b["url"])
            self._backends.append(
                {
                    "name": b["name"],
                    "url": b["url"].rstrip("/"),
                    "host": parsed.hostname or "127.0.0.1",
                    "port": parsed.port or 80,
                    "key": b.get("key", "EMPTY"),
                    "weight": max(int(b.get("weight", 1)), 1),
                    "inflight": 0,
                    "requests": 0,
                    "affinity_hits": 0,
                    "errors": 0,
                    "total_latency": 0.0,
                    "completion_tokens": 0,
                }
            )

    def acquire(
        self,
        exclude_name: str | None = None,
        affinity_key: str | None = None,
    ) -> dict:
        with self._lock:
            cands = [
                b for b in self._backends if b["name"] != exclude_name
            ] or self._backends
            min_ep = min(
                cands,
                key=lambda b: (
                    b["inflight"] / b["weight"],
                    b["inflight"],
                    b["requests"],
                ),
            )
            ep = min_ep
            if affinity_key is not None and len(cands) > 1:
                digest = hashlib.blake2b(
                    affinity_key.encode("utf-8", errors="ignore"), digest_size=8
                ).digest()
                h = int.from_bytes(digest, "big")
                total_w = sum(b["weight"] for b in cands)
                slot = h % total_w
                acc = 0
                pref = cands[0]
                for b in cands:
                    acc += b["weight"]
                    if slot < acc:
                        pref = b
                        break
                min_load = min_ep["inflight"] / min_ep["weight"]
                pref_load = pref["inflight"] / pref["weight"]
                if pref_load <= min_load + self._affinity_slack:
                    ep = pref
                    ep["affinity_hits"] += 1
            ep["inflight"] += 1
            return ep

    def release(
        self,
        ep: dict,
        latency_s: float = 0.0,
        error: bool = False,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock:
            ep["inflight"] = max(0, ep["inflight"] - 1)
            ep["requests"] += 1
            ep["total_latency"] += latency_s
            ep["completion_tokens"] += completion_tokens
            if error:
                ep["errors"] += 1

    def stats(self) -> list[dict]:
        with self._lock:
            out = []
            for b in self._backends:
                reqs = b["requests"]
                out.append(
                    {
                        "name": b["name"],
                        "weight": b["weight"],
                        "inflight": b["inflight"],
                        "requests": reqs,
                        "affinity_hits": b["affinity_hits"],
                        "errors": b["errors"],
                        "avg_latency_s": (b["total_latency"] / reqs) if reqs else 0.0,
                        "avg_comp_tokens": (b["completion_tokens"] / reqs)
                        if reqs
                        else 0.0,
                    }
                )
            return out


class _HighBacklogThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 512


class Local27BLBProxy:
    """Lightweight in-process HTTP reverse proxy for request-level 27B load balancing
    and non-thinking payload normalization.
    """

    def __init__(
        self,
        backends: list[dict],
        port: int = PROXY_27B_PORT,
        force_disable_thinking: bool = True,
        default_max_tokens: int = 4096,
        default_temperature: float | None = 0.0,
    ) -> None:
        self.pool = WeightedBackendPool(backends)
        self.port = port
        self.force_disable_thinking = force_disable_thinking
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self._server: _HighBacklogThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path == "/health/stats":
                    payload = json.dumps({"backends": proxy.pool.stats()}).encode(
                        "utf-8"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                ep = proxy.pool.acquire()
                t0 = time.time()
                err = False
                try:
                    conn = http.client.HTTPConnection(
                        ep["host"], ep["port"], timeout=60
                    )
                    try:
                        conn.request(
                            "GET",
                            self.path,
                            headers={"Authorization": f"Bearer {ep['key']}"},
                        )
                        resp = conn.getresponse()
                        body = resp.read()
                        self.send_response(resp.status)
                        ct = resp.getheader("Content-Type", "application/json")
                        self.send_header("Content-Type", ct)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    finally:
                        conn.close()
                except Exception as exc:
                    err = True
                    msg = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                finally:
                    proxy.pool.release(ep, latency_s=time.time() - t0, error=err)

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(clen) if clen > 0 else b""
                out_body = raw_body
                affinity_key: str | None = None
                if self.path.rstrip("/").endswith("/chat/completions") and raw_body:
                    try:
                        parsed = json.loads(raw_body.decode("utf-8"))
                        if isinstance(parsed, dict):
                            affinity_key = extract_prefix_affinity_key(parsed)
                            rewritten = rewrite_chat_payload(
                                parsed,
                                force_disable_thinking=proxy.force_disable_thinking,
                                default_max_tokens=proxy.default_max_tokens,
                                default_temperature=proxy.default_temperature,
                            )
                            out_body = json.dumps(rewritten).encode("utf-8")
                    except Exception:
                        out_body = raw_body

                last_exc: Exception | None = None
                excluded: str | None = None
                for _attempt in range(2):
                    ep = proxy.pool.acquire(
                        exclude_name=excluded,
                        affinity_key=affinity_key if excluded is None else None,
                    )
                    t0 = time.time()
                    err = False
                    comp_toks = 0
                    try:
                        conn = http.client.HTTPConnection(
                            ep["host"], ep["port"], timeout=600
                        )
                        try:
                            conn.request(
                                "POST",
                                self.path,
                                body=out_body,
                                headers={
                                    "Content-Type": "application/json",
                                    "Authorization": f"Bearer {ep['key']}",
                                    "Content-Length": str(len(out_body)),
                                },
                            )
                            resp = conn.getresponse()
                            resp_body = resp.read()
                            if resp.status >= 500:
                                err = True
                            else:
                                try:
                                    j = json.loads(resp_body.decode("utf-8"))
                                    comp_toks = int(
                                        (j.get("usage") or {}).get("completion_tokens")
                                        or 0
                                    )
                                except Exception:
                                    comp_toks = 0
                            self.send_response(resp.status)
                            ct = resp.getheader("Content-Type", "application/json")
                            self.send_header("Content-Type", ct)
                            self.send_header("Content-Length", str(len(resp_body)))
                            self.end_headers()
                            self.wfile.write(resp_body)
                            return
                        finally:
                            conn.close()
                    except Exception as exc:
                        err = True
                        last_exc = exc
                        excluded = ep["name"]
                    finally:
                        proxy.pool.release(
                            ep,
                            latency_s=time.time() - t0,
                            error=err,
                            completion_tokens=comp_toks,
                        )

                msg = json.dumps(
                    {"error": f"27B LB proxy upstream failure: {last_exc}"}
                ).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

        self._server = _HighBacklogThreadingHTTPServer(
            ("127.0.0.1", self.port), Handler
        )
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        log(
            f"[Proxy27B] Listening on {self.base_url} across {len(self.pool.stats())} backends "
            f"(force_disable_thinking={self.force_disable_thinking}, "
            f"default_max_tokens={self.default_max_tokens}, default_temp={self.default_temperature})"
        )

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None


def mem_fraction_for_colocation(n_on_gpu: int) -> float:
    """Static VRAM fraction per 4B BF16 SGLang instance co-located on a 141 GiB H200."""
    mapping = {
        1: 0.80,
        2: 0.42,
        3: 0.27,
        4: 0.20,
    }
    if n_on_gpu not in mapping:
        raise ValueError(
            f"Unsupported co-location count per GPU: {n_on_gpu} (supported: 1..4)"
        )
    return mapping[n_on_gpu]


def plan_policy_colocation(
    ckpts: list[dict],
    policy_gpus: list[int] = NB_POLICY_GPUS,
    max_per_gpu: int = NB_MAX_CKPTS_PER_GPU,
    base_port: int = 22000,
) -> list[list[dict]]:
    """Pack checkpoints into waves of co-located 4B SGLang servers across `policy_gpus`.

    Each wave returns a list of placement dicts:
      {"ckpt": ckpt, "gpu": gpu_id, "slot": slot_idx, "port": port, "mem_fraction": frac}
    """
    if not policy_gpus or max_per_gpu < 1:
        raise ValueError("policy_gpus must be non-empty and max_per_gpu >= 1")
    wave_cap = len(policy_gpus) * max_per_gpu
    waves: list[list[dict]] = []
    for start in range(0, len(ckpts), wave_cap):
        chunk = ckpts[start : start + wave_cap]
        per_gpu: dict[int, list[dict]] = {g: [] for g in policy_gpus}
        for idx, ckpt in enumerate(chunk):
            g = policy_gpus[idx % len(policy_gpus)]
            per_gpu[g].append(ckpt)
        placements: list[dict] = []
        for g in policy_gpus:
            items = per_gpu[g]
            if not items:
                continue
            frac = mem_fraction_for_colocation(len(items))
            for slot, ckpt in enumerate(items):
                placements.append(
                    {
                        "ckpt": ckpt,
                        "gpu": g,
                        "slot": slot,
                        "port": base_port + g * 10 + slot,
                        "mem_fraction": frac,
                    }
                )
        waves.append(placements)
    return waves


def parse_step_num(ckpt_dir: Path) -> int:
    m = re.search(r"globalstep(\d+)$", ckpt_dir.name)
    return int(m.group(1)) + 1 if m else 0


def discover_checkpoints(ckpt_prefixes: list[str] | None = None) -> list[dict]:
    """Auto-discover base + past A+R + all formal Retail/User-Aware PPO & GRPO checkpoints."""
    ckpts: list[dict] = [
        {
            "name": "base-sft-step0",
            "tau2_model": BASE_MODEL_SPEC,
            "sglang_model": BASE_MODEL_SNAPSHOT,
            "parser": "qwen",
            "priority": 0,
        },
        {
            "name": "qwen3-8b-step0",
            "tau2_model": QWEN3_8B_MODEL_SPEC,
            "sglang_model": QWEN3_8B_MODEL_SNAPSHOT,
            "parser": "qwen",
            "priority": 0,
        },
    ]

    b1123 = (
        D
        / "ppo-runs/selfcheck-ablation/baseline/checkpoints/root/tau2-selfcheck-baseline/baseline/default/epoch7epochstep14globalstep119"
    )
    if b1123.is_dir():
        ckpts.append(
            {
                "name": "baseline-1123-step120",
                "tau2_model": str(b1123),
                "sglang_model": str(b1123),
                "parser": "qwen25",
                "priority": 1,
            }
        )

    study_root = D / "ppo-runs/user-aware-ppo"
    if study_root.is_dir():
        for arm_dir in sorted(study_root.iterdir()):
            if not arm_dir.is_dir():
                continue
            arm = arm_dir.name
            if "smoke" in arm or arm in SKIP_ARMS:
                continue
            ckpt_dirs = sorted(
                (
                    p
                    for p in arm_dir.glob(
                        "checkpoints/root/*/*/default/epoch*globalstep*"
                    )
                    if p.is_dir() and (p / "config.json").exists()
                ),
                key=parse_step_num,
                reverse=True,
            )
            if not ckpt_dirs:
                continue
            prefix = ARM_ALIASES.get(arm, arm)
            is_best_latest = (
                arm.startswith("retail-grpo-") or arm.endswith("-w20") or "-w30" in arm
            )
            for idx, cdir in enumerate(ckpt_dirs):
                step_num = parse_step_num(cdir)
                if step_num < 100 and not is_best_latest:
                    continue
                name = f"{prefix}-step{step_num}"
                # P0: retail step120 + all retail-grpo/-w20 best & latest + base; P1: old A+R step120; P2: step110
                prio = (
                    0
                    if (is_best_latest or (arm.startswith("retail-") and idx == 0))
                    else (1 if idx == 0 else 2)
                )
                ckpts.append(
                    {
                        "name": name,
                        "tau2_model": str(cdir),
                        "sglang_model": str(cdir),
                        "parser": "qwen",
                        "priority": prio,
                    }
                )

    ckpts.sort(key=lambda x: (x["priority"], x["name"]))
    if ckpt_prefixes:
        ckpts = [
            c
            for c in ckpts
            if any(c["name"].startswith(pref) for pref in ckpt_prefixes)
        ]
    return ckpts


def filter_nb_checkpoints(ckpts: list[dict], max_priority: int = 1) -> list[dict]:
    return [c for c in ckpts if c["priority"] <= max_priority]


def tau2_cell_dir(ckpt_name: str, user_name: str) -> Path:
    return TAU2_OUT / f"{ckpt_name}__{user_name}"


def is_tau2_done(ckpt_name: str, user_name: str) -> bool:
    dst = tau2_cell_dir(ckpt_name, user_name)
    prev = PREV_TAU2_ROOT / f"{ckpt_name}__{user_name}"
    for cand in (dst, prev):
        sp = cand / "summary.json"
        if sp.exists():
            try:
                if json.loads(sp.read_text()).get("status") == "complete":
                    if cand == prev and not dst.exists():
                        TAU2_OUT.mkdir(parents=True, exist_ok=True)
                        try:
                            dst.symlink_to(prev)
                        except FileExistsError:
                            pass
                    return True
            except Exception:
                pass
    return False


def nb_result_path(ckpt_name: str, user_name: str, domain: str, cond_name: str) -> Path:
    return NB_OUT / ckpt_name / user_name / f"{domain}_{cond_name}.json"


def nb_split_ids(domain: str) -> list[str]:
    sp = Path(NB_DATA_DIR) / "tau2/domains" / domain / "split_tasks.json"
    return list(json.loads(sp.read_text())["test"])


def _valid_nb_sims(sims: list[dict]) -> list[dict]:
    """Return simulations that completed without infrastructure_error and have reward_info."""
    return [
        s
        for s in sims
        if s.get("termination_reason") != "infrastructure_error"
        and s.get("reward_info") is not None
    ]


def is_nb_done(
    ckpt_name: str, user_name: str, domain: str, cond_name: str, trials: int
) -> bool:
    p = nb_result_path(ckpt_name, user_name, domain, cond_name)
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
        sims = d.get("simulations", [])
        valid = _valid_nb_sims(sims)
        expected = len(nb_split_ids(domain)) * trials
        return len(sims) >= expected and len(valid) > 0 and expected > 0
    except Exception:
        return False


def pending_work(
    ckpt: dict, nb_trials: int, nb_users: tuple[str, ...] = NB_USERS
) -> tuple[list[str], list[tuple[str, str, tuple]]]:
    missing_tau2 = [u for u in USERS if not is_tau2_done(ckpt["name"], u)]
    missing_nb = [
        (u, dom, cond)
        for u in nb_users
        for dom in NB_DOMAINS
        for cond in NB_CONDITIONS
        if not is_nb_done(ckpt["name"], u, dom, cond[0], nb_trials)
    ]
    return missing_tau2, missing_nb


def make_areal_env(gpu_id: int, port_base: int) -> dict[str, str]:
    env = os.environ.copy()
    cuda_home = QWEN38_STACK / "toolchain-nvcc130/nvidia/cu13"
    cu13_inc = QWEN38_STACK / "venv/lib/python3.12/site-packages/nvidia/cu13/include"
    env["CUDA_HOME"] = str(cuda_home)
    env["NVCC_PREPEND_FLAGS"] = (
        f"-Xcompiler -idirafter,{cu13_inc}/cccl -Xcompiler -idirafter,{cu13_inc}"
    )
    env["PATH"] = (
        f"{REPO / '.venv/bin'}:{cuda_home / 'bin'}:{D / 'bin'}:{env.get('PATH', '')}"
    )
    env["VIRTUAL_ENV"] = str(REPO / ".venv")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["AREAL_PORT_RANGE"] = f"{port_base + 2}:{port_base + 99}"
    env["PYTHONPATH"] = str(REPO)
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["HF_HUB_CACHE"] = str(D / "_artifacts/sao/env/hf/hub")
    env["TAU2_DATA_DIR"] = str(D / "datasets/tau2-data-fixed-v3/data")
    env["AREAL_ALLOW_DEFAULT_ADMIN_KEY"] = "1"
    env["TAU2_LOCAL_USER_API_KEY"] = load_gateway_key()
    return env


def run_tau2_cell(ckpt: dict, user_name: str, gpu_id: int, port_base: int) -> None:
    u = USERS[user_name]
    out_dir = tau2_cell_dir(ckpt["name"], user_name)
    if out_dir.exists() and not is_tau2_done(ckpt["name"], user_name):
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON,
        "-m",
        "scripts.tau2.evaluate",
        "--config",
        BASE_CONFIG,
        "--model-path",
        ckpt["tau2_model"],
        "--output-root",
        str(out_dir),
        "--task-set",
        "test",
        "--repeats",
        "4",
        "--temperature",
        "0.0",
        "--policy-port",
        str(port_base),
        "--policy-nccl-port",
        str(port_base + 1),
        f"cluster.fileroot={out_dir}",
        f"cluster.name_resolve.nfs_record_root={out_dir / 'name-resolve'}",
        "experiment_name=tau2-unified-eval",
        f"trial_name={ckpt['name']}__{user_name}",
        f"evaluation_rollout.agent.tool_call_parser={ckpt['parser']}",
        f"econfig.user_llm={u['llm']}",
        f"econfig.user_llm_base_url={u['url']}",
        f"evaluation_rollout.max_concurrent_rollouts={u['concurrency']}",
        "sglang.disable_radix_cache=false",
        "sglang.max_running_requests=128",
        "++econfig.nl_judge_llm_args.extra_body.chat_template_kwargs.enable_thinking=false",
        *u["extra_overrides"],
    ]
    log_path = out_dir / "runner.log"
    t0 = time.time()
    log(f"[GPU {gpu_id}] τ² START {ckpt['name']} x {user_name}")
    with open(log_path, "w") as lf:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO),
            env=make_areal_env(gpu_id, port_base),
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    dt = time.time() - t0
    if proc.returncode != 0 or not is_tau2_done(ckpt["name"], user_name):
        log(
            f"[GPU {gpu_id}] τ² FAILED {ckpt['name']} x {user_name} rc={proc.returncode} ({dt:.0f}s)"
        )
    else:
        log(f"[GPU {gpu_id}] τ² DONE   {ckpt['name']} x {user_name} ({dt:.0f}s)")


def smoke_chat_completion(
    base_url: str,
    model_name: str,
    api_key: str = "EMPTY",
    disable_thinking: bool = False,
) -> float:
    """Send a real 1-turn /v1/chat/completions probe to verify CUDA/FlashInfer inference works."""
    payload: dict = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8,
        "temperature": 0.0,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        if resp.status != 200 or not body.get("choices"):
            raise RuntimeError(f"Smoke chat probe failed on {base_url}: {body}")
    return time.time() - t0


def build_policy_server_cmd(
    ckpt: dict,
    port: int,
    mem_fraction: float = 0.27,
    max_running_requests: int = 64,
    hicache_size_gb: int = 0,
    hicache_write_policy: str = "write_back",
    sglang_stack: str = "qwen38",
) -> list[str]:
    """Build the `sglang.launch_server` command for an offline frozen 4B policy server.

    `sglang_stack="qwen38"` uses SGLang 0.5.23 (Rust UnifiedRadixCache + stable
    HiCache + native FA3 decode); `"areal"` falls back to AReaL's 0.5.10.post1 venv.
    """
    if sglang_stack not in ("qwen38", "areal"):
        raise ValueError(f"Unsupported policy SGLang stack: {sglang_stack!r}")
    if sglang_stack == "qwen38":
        cmd = [
            QWEN38_PYTHON,
            "-m",
            "sglang.launch_server",
            "--model-path",
            ckpt["sglang_model"],
            "--served-model-name",
            ckpt["name"],
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tp-size",
            "1",
            "--dp-size",
            "1",
            "--tool-call-parser",
            ckpt["parser"],
            "--dtype",
            "bfloat16",
            "--kv-cache-dtype",
            "auto",
            "--mem-fraction-static",
            f"{mem_fraction:.2f}",
            "--max-running-requests",
            str(max_running_requests),
            "--cuda-graph-max-bs-decode",
            str(max_running_requests),
            "--context-length",
            "32768",
            "--log-level",
            "warning",
        ]
        if hicache_size_gb > 0:
            cmd.extend(
                [
                    "--enable-hierarchical-cache",
                    "--hicache-size",
                    str(hicache_size_gb),
                    "--hicache-write-policy",
                    hicache_write_policy,
                    "--hicache-io-backend",
                    "kernel",
                    "--hicache-mem-layout",
                    "page_first",
                    "--enable-metrics",
                ]
            )
        return cmd

    cmd = [
        PYTHON,
        "-m",
        "sglang.launch_server",
        "--model-path",
        ckpt["sglang_model"],
        "--served-model-name",
        ckpt["name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tool-call-parser",
        ckpt["parser"],
        "--mem-fraction-static",
        f"{mem_fraction:.2f}",
        "--max-running-requests",
        str(max_running_requests),
        "--cuda-graph-max-bs",
        str(max_running_requests),
        "--context-length",
        "32768",
        "--log-level",
        "warning",
    ]
    if hicache_size_gb > 0:
        cmd.extend(
            [
                "--enable-hierarchical-cache",
                "--hicache-size",
                str(hicache_size_gb),
                "--hicache-write-policy",
                hicache_write_policy,
                "--enable-metrics",
            ]
        )
    return cmd


def start_sglang_server(
    ckpt: dict,
    gpu_id: int,
    port: int,
    log_path: Path,
    mem_fraction: float = 0.27,
    max_running_requests: int = 64,
    hicache_size_gb: int = 0,
    hicache_write_policy: str = "write_back",
    sglang_stack: str = "qwen38",
) -> subprocess.Popen:
    if sglang_stack == "qwen38":
        env = build_qwen38_env(gpu_id)
        env["HF_HUB_CACHE"] = str(D / "_artifacts/sao/env/hf/hub")
    else:
        env = os.environ.copy()
        for k in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            env.pop(k, None)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cuda_home = QWEN38_STACK / "toolchain-nvcc130/nvidia/cu13"
        cu13_inc = (
            QWEN38_STACK / "venv/lib/python3.12/site-packages/nvidia/cu13/include"
        )
        cu13_lib = QWEN38_STACK / "venv/lib/python3.12/site-packages/nvidia/cu13/lib"
        env["CUDA_HOME"] = str(cuda_home)
        env["NVCC_PREPEND_FLAGS"] = (
            f"-Xcompiler -idirafter,{cu13_inc}/cccl -Xcompiler -idirafter,{cu13_inc}"
        )
        cuda_lib_dir = D / "_artifacts/sao/env/cuda-lib"
        cuda_lib_dir.mkdir(parents=True, exist_ok=True)
        libcudart_link = cuda_lib_dir / "libcudart.so"
        if not libcudart_link.exists():
            try:
                libcudart_link.symlink_to(cu13_lib / "libcudart.so.13")
            except FileExistsError:
                pass
        env["LIBRARY_PATH"] = (
            f"{cuda_lib_dir}:{DRIVER_LIB_DIR}:{cu13_lib}:{env.get('LIBRARY_PATH', '')}"
        ).rstrip(":")
        env["LD_LIBRARY_PATH"] = (
            f"{DRIVER_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
        ).rstrip(":")
        env["PATH"] = f"{REPO / '.venv/bin'}:{cuda_home / 'bin'}:{env.get('PATH', '')}"
        env["HF_HUB_CACHE"] = str(D / "_artifacts/sao/env/hf/hub")
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    cmd = build_policy_server_cmd(
        ckpt=ckpt,
        port=port,
        mem_fraction=mem_fraction,
        max_running_requests=max_running_requests,
        hicache_size_gb=hicache_size_gb,
        hicache_write_policy=hicache_write_policy,
        sglang_stack=sglang_stack,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "w")
    proc = subprocess.Popen(
        cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
    )
    register_proc(proc)
    deadline = time.time() + (480 if hicache_size_gb > 0 else 300)
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            unregister_proc(proc)
            raise RuntimeError(
                f"Policy SGLang ({sglang_stack}) on GPU {gpu_id} (:{port}) exited early rc={proc.returncode}, see {log_path}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    lat = smoke_chat_completion(
                        f"http://127.0.0.1:{port}", ckpt["name"], "EMPTY", False
                    )
                    hc_tag = (
                        f", hicache={hicache_size_gb}GB/{hicache_write_policy}"
                        if hicache_size_gb > 0
                        else ""
                    )
                    log(
                        f"[GPU {gpu_id}] Policy SGLang READY ({sglang_stack}) {ckpt['name']} "
                        f"(:{port}, mem={mem_fraction:.2f}, bs={max_running_requests}{hc_tag}, probe={lat:.2f}s)"
                    )
                    return proc
        except Exception:
            time.sleep(2)
    stop_process(proc)
    lf.close()
    raise RuntimeError(
        f"Policy SGLang ({sglang_stack}) health timeout on GPU {gpu_id} (:{port}), see {log_path}"
    )


def build_qwen38_env(gpu_id: int) -> dict[str, str]:
    """Exact replica of /root/phai-dev/bin/sglang-serve/launch.sh environment for Qwen3.8-27B."""
    env = os.environ.copy()
    for k in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        env.pop(k, None)
    host = socket.gethostname().split(".")[0]
    run_dir = QWEN38_STATE_ROOT / "run" / host / f"extra-27b-gpu{gpu_id}"
    cuda_lib_dir = run_dir / "cuda-lib"
    cuda_lib_dir.mkdir(parents=True, exist_ok=True)
    cu13_lib = QWEN38_STACK / "venv/lib/python3.12/site-packages/nvidia/cu13/lib"
    cu13_inc = QWEN38_STACK / "venv/lib/python3.12/site-packages/nvidia/cu13/include"
    libcudart_link = cuda_lib_dir / "libcudart.so"
    if not libcudart_link.exists():
        try:
            libcudart_link.symlink_to(cu13_lib / "libcudart.so.13")
        except FileExistsError:
            pass

    cuda_home = QWEN38_STACK / "toolchain-nvcc130/nvidia/cu13"
    env["LD_LIBRARY_PATH"] = (
        f"{DRIVER_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    )
    env["LIBRARY_PATH"] = (
        f"{cuda_lib_dir}:{DRIVER_LIB_DIR}:{cu13_lib}:{env.get('LIBRARY_PATH', '')}"
    ).rstrip(":")
    env["CUDA_HOME"] = str(cuda_home)
    env["PATH"] = (
        f"{QWEN38_STACK / 'venv/bin'}:{cuda_home / 'bin'}:{env.get('PATH', '')}"
    )
    env["NVCC_PREPEND_FLAGS"] = (
        f"-Xcompiler -idirafter,{cu13_inc}/cccl -Xcompiler -idirafter,{cu13_inc}"
    )
    env["FLASHINFER_CUBIN_DIR"] = str(QWEN38_STACK / "flashinfer-cubins")
    env["FLASHINFER_WORKSPACE_BASE"] = str(QWEN38_STATE_ROOT / "workspace")
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "8"
    return env


def start_extra_27b_server(
    gpu_id: int,
    port: int,
    log_path: Path,
    max_bs: int = 32,
    mem_fraction: float = 0.78,
    context_length: int = 65536,
    use_nextn: bool = True,
) -> tuple[subprocess.Popen, float, int]:
    """Launch a temporary Qwen3.8-27B-FP8 SGLang replica (with NEXTN MTP) on an idle GPU."""
    env = build_qwen38_env(gpu_id)
    cmd = [
        QWEN38_PYTHON,
        "-m",
        "sglang.launch_server",
        "--model-path",
        QWEN38_MODEL_PATH,
        "--served-model-name",
        LOCAL_27B_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp-size",
        "1",
        "--dp-size",
        "1",
        "--context-length",
        str(context_length),
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--quantization",
        "fp8",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--mem-fraction-static",
        str(mem_fraction),
        "--max-running-requests",
        str(max_bs),
        "--cuda-graph-max-bs-decode",
        str(max_bs),
        "--log-level",
        "warning",
    ]
    if use_nextn:
        cmd.extend(
            [
                "--speculative-algorithm",
                "NEXTN",
                "--speculative-num-steps",
                "3",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "4",
            ]
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "w")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
    )
    register_proc(proc)
    deadline = time.time() + 360
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            unregister_proc(proc)
            raise RuntimeError(
                f"Extra 27B (bs={max_bs}, nextn={use_nextn}) on GPU {gpu_id} exited early rc={proc.returncode}, see {log_path}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    lat = smoke_chat_completion(
                        f"http://127.0.0.1:{port}", LOCAL_27B_MODEL, "EMPTY", True
                    )
                    dt = time.time() - t0
                    by_idx = {r["index"]: r for r in query_gpu_stats()}
                    vram = by_idx.get(gpu_id, {}).get("mem_used", -1)
                    log(
                        f"[Phase B] Extra 27B READY on GPU {gpu_id} (:{port}, bs={max_bs}, "
                        f"nextn={use_nextn}, startup={dt:.1f}s, probe={lat:.2f}s, vram={vram}MiB)"
                    )
                    return proc, dt, vram
        except Exception:
            time.sleep(3)
    stop_process(proc)
    lf.close()
    raise RuntimeError(
        f"Extra 27B health timeout on GPU {gpu_id} (:{port}), see {log_path}"
    )


def _start_extra_4b_user_server(
    gpu_id: int,
    port: int,
    model_path: str,
    served_name: str,
    tool_parser: str,
    reasoning_parser: str | None,
    disable_thinking_probe: bool,
    log_path: Path,
    max_bs: int = 128,
    mem_fraction: float = 0.44,
    context_length: int = 65536,
) -> subprocess.Popen:
    """Launch a temporary 4B user-simulator SGLang replica using the Qwen3.8 stack."""
    env = build_qwen38_env(gpu_id)
    cmd = [
        QWEN38_PYTHON,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp-size",
        "1",
        "--dp-size",
        "1",
        "--context-length",
        str(context_length),
        "--tool-call-parser",
        tool_parser,
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--mem-fraction-static",
        str(mem_fraction),
        "--max-running-requests",
        str(max_bs),
        "--cuda-graph-max-bs-decode",
        str(max_bs),
        "--log-level",
        "warning",
    ]
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])

    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "w")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
    )
    register_proc(proc)
    deadline = time.time() + 300
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            unregister_proc(proc)
            raise RuntimeError(
                f"Extra 4B user {served_name} on GPU {gpu_id} exited early rc={proc.returncode}, see {log_path}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    lat = smoke_chat_completion(
                        f"http://127.0.0.1:{port}",
                        served_name,
                        "EMPTY",
                        disable_thinking_probe,
                    )
                    dt = time.time() - t0
                    by_idx = {r["index"]: r for r in query_gpu_stats()}
                    vram = by_idx.get(gpu_id, {}).get("mem_used", -1)
                    log(
                        f"[Phase B] Extra 4B user READY {served_name} on GPU {gpu_id} "
                        f"(:{port}, mem={mem_fraction:.2f}, bs={max_bs}, startup={dt:.1f}s, probe={lat:.2f}s, vram={vram}MiB)"
                    )
                    return proc
        except Exception:
            time.sleep(2)
    stop_process(proc)
    lf.close()
    raise RuntimeError(
        f"Extra 4B user {served_name} health timeout on GPU {gpu_id} (:{port}), see {log_path}"
    )


def start_extra_4b_user_pair(
    gpu_id: int,
    log_dir: Path,
    worker_id: str,
    max_bs: int = 128,
    mem_fraction: float = 0.44,
    context_length: int = 65536,
) -> tuple[subprocess.Popen, int, subprocess.Popen, int]:
    """Launch co-located Qwen3-4B + Qwen3.5-4B user replicas sequentially on one H200 GPU."""
    port_3_4b = 30100 + gpu_id * 10 + 1
    port_35_4b = 30100 + gpu_id * 10 + 2
    proc_3_4b = _start_extra_4b_user_server(
        gpu_id=gpu_id,
        port=port_3_4b,
        model_path=LOCAL_3_4B_MODEL_PATH,
        served_name=LOCAL_3_4B_MODEL,
        tool_parser="qwen",
        reasoning_parser=None,
        disable_thinking_probe=False,
        log_path=log_dir / f"extra_qwen3_4b_{worker_id}_gpu{gpu_id}.log",
        max_bs=max_bs,
        mem_fraction=mem_fraction,
        context_length=context_length,
    )
    try:
        proc_35_4b = _start_extra_4b_user_server(
            gpu_id=gpu_id,
            port=port_35_4b,
            model_path=LOCAL_35_4B_MODEL_PATH,
            served_name=LOCAL_35_4B_MODEL,
            tool_parser="qwen3_coder",
            reasoning_parser="qwen3",
            disable_thinking_probe=True,
            log_path=log_dir / f"extra_qwen35_4b_{worker_id}_gpu{gpu_id}.log",
            max_bs=max_bs,
            mem_fraction=mem_fraction,
            context_length=context_length,
        )
    except Exception:
        stop_process(proc_3_4b)
        raise
    return proc_3_4b, port_3_4b, proc_35_4b, port_35_4b


def write_nb_models_yaml(
    cfg_path: Path,
    ckpt_name: str,
    policy_port: int,
    proxy_27b_url: str,
    gw_key: str,
    user_35_4b_url: str | None = None,
    user_3_4b_url: str | None = None,
    user_35_4b_key: str | None = None,
    user_3_4b_key: str | None = None,
) -> None:
    u35_url = (user_35_4b_url or LOCAL_35_4B_URL).rstrip("/")
    u3_url = (user_3_4b_url or LOCAL_3_4B_URL).rstrip("/")
    u35_key = gw_key if user_35_4b_key is None else user_35_4b_key
    u3_key = gw_key if user_3_4b_key is None else user_3_4b_key
    content = f"""default:
  temperature: 0.0
  max_input_tokens: 32768
  headers:
    Content-Type: "application/json"

models:
  - name: policy_agent
    model: {ckpt_name}
    base_url: http://127.0.0.1:{policy_port}/v1/chat/completions
    max_tokens: 4096
    headers:
      Authorization: "Bearer EMPTY"

  - name: user_27b
    model: {LOCAL_27B_MODEL}
    base_url: {proxy_27b_url}/v1/chat/completions
    max_tokens: 4096
    chat_template_kwargs:
      enable_thinking: false
    headers:
      Authorization: "Bearer EMPTY"

  - name: user_qwen35_4b
    model: {LOCAL_35_4B_MODEL}
    base_url: {u35_url}/v1/chat/completions
    max_tokens: 4096
    chat_template_kwargs:
      enable_thinking: false
    headers:
      Authorization: "Bearer {u35_key}"

  - name: user_qwen3_4b
    model: {LOCAL_3_4B_MODEL}
    base_url: {u3_url}/v1/chat/completions
    max_tokens: 4096
    headers:
      Authorization: "Bearer {u3_key}"

  - name: gpt-4o-mini
    model: {LOCAL_27B_MODEL}
    base_url: {proxy_27b_url}/v1/chat/completions
    max_tokens: 4096
    chat_template_kwargs:
      enable_thinking: false
    headers:
      Authorization: "Bearer EMPTY"
"""
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(cfg_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(content)


def run_single_nb(
    ckpt_name: str,
    user_name: str,
    domain: str,
    cond: tuple[str, str, str, int],
    policy_port: int,
    proxy_27b_url: str,
    gw_key: str,
    nb_trials: int,
    nb_conc: int,
    max_steps: int,
    out_base: Path | None = None,
    task_limit: int | None = None,
    user_35_4b_url: str | None = None,
    user_3_4b_url: str | None = None,
    user_35_4b_key: str | None = None,
    user_3_4b_key: str | None = None,
) -> tuple[str, str, str, str, int, float, int]:
    cond_name, noise_cat, user_noise, max_stn = cond
    root = out_base if out_base is not None else (NB_OUT / ckpt_name)
    out_dir = root / user_name
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    save_prefix = out_dir / f"{domain}_{cond_name}"
    if save_prefix.with_suffix(".json").exists():
        save_prefix.with_suffix(".json").unlink()

    task_ids = nb_split_ids(domain)
    if task_limit is not None:
        task_ids = task_ids[:task_limit]

    cfg_path = logs_dir / f"models_{domain}_{cond_name}.yaml"
    write_nb_models_yaml(
        cfg_path,
        ckpt_name,
        policy_port,
        proxy_27b_url,
        gw_key,
        user_35_4b_url=user_35_4b_url,
        user_3_4b_url=user_3_4b_url,
        user_35_4b_key=user_35_4b_key,
        user_3_4b_key=user_3_4b_key,
    )
    cmd = [
        NB_TAU2_BIN,
        "run",
        "--domain",
        domain,
        "--task-ids",
        *task_ids,
        "--num-trials",
        str(nb_trials),
        "--max-concurrency",
        str(nb_conc),
        "--agent-llm",
        "policy_agent",
        "--user-llm",
        NB_USER_ALIASES[user_name],
        "--noise_category",
        noise_cat,
        "--noise_nums",
        "100000",
        "--max_single_tool_noise",
        str(max_stn),
        "--user-noise",
        user_noise,
        "--max-steps",
        str(max_steps),
        "--seed",
        "300",
        "--save-to",
        str(save_prefix),
        "--log-level",
        "WARNING",
    ]
    env = os.environ.copy()
    for k in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        env.pop(k, None)
    env["TAU2_DATA_DIR"] = NB_DATA_DIR
    env["TAU2_MODEL_CONFIG_PATH"] = str(cfg_path)
    env["NOISE_ENV_PATH"] = "/dev/null"
    env["API_KEY"] = "EMPTY"
    env["BASE_URL"] = f"{proxy_27b_url}/v1"
    env["MODEL"] = LOCAL_27B_MODEL
    env["EVAL"] = LOCAL_27B_MODEL
    env["OPENAI_API_KEY"] = "EMPTY"
    env["OPENAI_API_BASE"] = f"{proxy_27b_url}/v1"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    yes_input = "y\n" * 200
    t0 = time.time()
    with open(logs_dir / f"{domain}_{cond_name}.log", "w") as lf:
        proc = subprocess.run(
            cmd,
            env=env,
            input=yes_input,
            text=True,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    dt = time.time() - t0
    n_sims = 0
    n_valid = 0
    res_json = save_prefix.with_suffix(".json")
    if res_json.exists():
        try:
            sims = json.loads(res_json.read_text()).get("simulations", [])
            n_sims = len(sims)
            n_valid = len(_valid_nb_sims(sims))
        except Exception:
            n_sims = 0
            n_valid = 0
        expected = len(task_ids) * nb_trials
        if proc.returncode != 0 or n_sims < expected or n_valid == 0:
            try:
                res_json.unlink()
            except FileNotFoundError:
                pass
    return ckpt_name, user_name, domain, cond_name, proc.returncode, dt, n_sims


def launch_colocated_policy_wave(
    placements: list[dict],
    log_dir: Path,
    max_running_requests: int = 64,
    hicache_size_gb: int = 0,
    hicache_write_policy: str = "write_back",
    sglang_stack: str = "qwen38",
) -> list[subprocess.Popen]:
    """Launch co-located 4B policy SGLang servers across policy GPUs.

    GPUs launch in parallel, while slots on the SAME GPU launch sequentially to avoid
    simultaneous CUDA graph capture memory spikes.
    """
    by_gpu: dict[int, list[dict]] = {}
    for p in placements:
        by_gpu.setdefault(p["gpu"], []).append(p)

    procs: list[subprocess.Popen] = []
    procs_lock = threading.Lock()

    def _start_gpu_slots(gpu_id: int, slots: list[dict]) -> None:
        for pl in slots:
            ckpt = pl["ckpt"]
            log_path = (
                log_dir / f"policy_gpu{gpu_id}_slot{pl['slot']}_{ckpt['name']}.log"
            )
            proc = start_sglang_server(
                ckpt,
                gpu_id,
                pl["port"],
                log_path,
                mem_fraction=pl["mem_fraction"],
                max_running_requests=max_running_requests,
                hicache_size_gb=hicache_size_gb,
                hicache_write_policy=hicache_write_policy,
                sglang_stack=sglang_stack,
            )
            with procs_lock:
                procs.append(proc)

    with ThreadPoolExecutor(max_workers=max(len(by_gpu), 1)) as ex:
        futs = [
            ex.submit(_start_gpu_slots, g, slots) for g, slots in sorted(by_gpu.items())
        ]
        for fut in as_completed(futs):
            fut.result()
    return procs


def interleave_wave_jobs(
    placements: list[dict], nb_trials: int, nb_users: tuple[str, ...] = NB_USERS
) -> list[tuple[dict, str, str, tuple]]:
    """Build an LPT-ordered, cross-user x cross-checkpoint interleaved job queue.

    Ordering rules:
      1. Within each (ckpt, user) stream, sort by LPT: retail (40 tasks) before airline
         (20 tasks), and slowest straggler conditions (user_cognition, user_boundary,
         tool_redundant, ...) first so long tails start at t=0 rather than stalling the end.
      2. Interleave round-robin across BOTH users and co-located checkpoints so 27B,
         Qwen3.5-4B, and Qwen3-4B user GPUs stay saturated simultaneously from minute 1.
    """
    streams: dict[tuple[int, str], list[tuple[dict, str, str, tuple]]] = {}
    for pl_idx, pl in enumerate(placements):
        _, missing_nb = pending_work(pl["ckpt"], nb_trials, nb_users=nb_users)
        by_user: dict[str, list[tuple[dict, str, str, tuple]]] = {
            u: [] for u in nb_users
        }
        for u, dom, cond in missing_nb:
            by_user.setdefault(u, []).append((pl, u, dom, cond))
        for u, lst in by_user.items():
            lst.sort(
                key=lambda item: (
                    NB_DOMAIN_LPT_RANK.get(item[2], 99),
                    NB_COND_LPT_RANK.get(item[3][0], 99),
                    item[2],
                    item[3][0],
                )
            )
            streams[(pl_idx, u)] = lst

    jobs: list[tuple[dict, str, str, tuple]] = []
    max_len = max((len(x) for x in streams.values()), default=0)
    for idx in range(max_len):
        for pl_idx in range(len(placements)):
            for u in nb_users:
                lst = streams.get((pl_idx, u), [])
                if idx < len(lst):
                    jobs.append(lst[idx])
    return jobs


def try_claim(claim_key: str, worker_id: str, gpu_id: int) -> Path | None:
    CLAIMS_DIR.mkdir(parents=True, exist_ok=True)
    cpath = CLAIMS_DIR / f"{claim_key}.claim"
    if cpath.exists() and (time.time() - cpath.stat().st_mtime) > 21600:
        try:
            cpath.unlink()
        except FileNotFoundError:
            pass
    try:
        fd = os.open(str(cpath), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w") as f:
            json.dump(
                {
                    "worker": worker_id,
                    "host": socket.gethostname(),
                    "gpu": gpu_id,
                    "pid": os.getpid(),
                    "ts": time.time(),
                },
                f,
            )
        return cpath
    except FileExistsError:
        return None


def write_summary(nb_trials: int) -> None:
    ckpts = discover_checkpoints()
    lines = [
        f"# Unified Offline Evaluation Summary (τ²-bench 3-User + AgentNoiseBench 3-User x 12-Cond, max_steps={ACTIVE_MAX_STEPS})",
        "",
        f"Updated: {time.strftime('%Y-%m-%d %H:%M:%S')} | AgentNoiseBench dir: `{NB_OUT.name}` | `max_steps={ACTIVE_MAX_STEPS}`",
        "",
        "## 1. τ²-bench 3-User Matrix (`mean@4`, `max_steps=200`: Airline / Retail / All)",
        "",
        "| Checkpoint | qwen3-4b (A / R / All) | qwen35-4b (A / R / All) | qwen38-27b (A / R / All) | 3-User Macro (A / R / All) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for ckpt in ckpts:
        name = ckpt["name"]
        cols = []
        a_vals, r_vals, all_vals = [], [], []
        for u in ("qwen3-4b", "qwen35-4b", "qwen38-27b"):
            sp = tau2_cell_dir(name, u) / "summary.json"
            if sp.exists():
                d = json.loads(sp.read_text())
                if d.get("status") == "complete":
                    bd = d.get("by_domain", {})
                    a = bd.get("airline", {}).get("pass1_mean", float("nan"))
                    r = bd.get("retail", {}).get("pass1_mean", float("nan"))
                    ov = (
                        d.get("metrics", {})
                        .get("overall", {})
                        .get("mean_at_k", (a * 20 + r * 40) / 60)
                    )
                    a_vals.append(a)
                    r_vals.append(r)
                    all_vals.append(ov)
                    cols.append(f"{a:.3f} / {r:.3f} / {ov:.3f}")
                    continue
            cols.append("PENDING")
        macro = (
            f"**{sum(a_vals) / 3:.3f} / {sum(r_vals) / 3:.3f} / {sum(all_vals) / 3:.3f}**"
            if len(all_vals) == 3
            else "PENDING"
        )
        lines.append(f"| `{name}` | {cols[0]} | {cols[1]} | {cols[2]} | {macro} |")

    tool_names = [c[0] for c in NB_CONDITIONS if c[0].startswith("tool_")]
    user_names = [c[0] for c in NB_CONDITIONS if c[0].startswith("user_")]
    for nb_u in NB_USERS:
        lines.extend(
            [
                "",
                f"## 2. AgentNoiseBench 12-Condition Matrix — User: `{nb_u}` (Test Split: Airline 20 + Retail 40, Benchmark-Native `Excl`)",
                "",
                "| Checkpoint | Airline Clean | Airline Tool-5 Avg | Airline User-6 Avg | Retail Clean | Retail Tool-5 Avg | Retail User-6 Avg | IE% | Done |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for ckpt in ckpts:
            name = ckpt["name"]
            done = 0
            tot_sims = 0
            ie_sims = 0
            res = {}
            for dom in NB_DOMAINS:
                for c in NB_CONDITIONS:
                    p = nb_result_path(name, nb_u, dom, c[0])
                    if p.exists():
                        try:
                            d = json.loads(p.read_text())
                            sims = d.get("simulations", [])
                            valid = _valid_nb_sims(sims)
                            if (
                                len(sims) >= len(nb_split_ids(dom)) * nb_trials
                                and len(valid) > 0
                            ):
                                done += 1
                                tot_sims += len(sims)
                                ie_sims += len(sims) - len(valid)
                                rews = [
                                    float(
                                        (s.get("reward_info") or {}).get("reward", 0.0)
                                        or 0.0
                                    )
                                    for s in valid
                                ]
                                res[(dom, c[0])] = (
                                    sum(rews) / len(rews) if rews else 0.0
                                )
                        except Exception:
                            pass

            def fmt(dom: str, keys: list[str]) -> str:
                vs = [res[(dom, k)] for k in keys if (dom, k) in res]
                return (
                    f"{sum(vs) / len(vs):.3f}"
                    if len(vs) == len(keys)
                    else f"{len(vs)}/{len(keys)}"
                )

            ie_str = f"{100.0 * ie_sims / tot_sims:.1f}%" if tot_sims > 0 else "-"
            lines.append(
                f"| `{name}` | {fmt('airline', ['clean'])} | {fmt('airline', tool_names)} | {fmt('airline', user_names)} | "
                f"{fmt('retail', ['clean'])} | {fmt('retail', tool_names)} | {fmt('retail', user_names)} | {ie_str} | {done}/24 |"
            )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text("\n".join(lines) + "\n")


MAX_TAU2_RETRIES = 2
TAU2_FAIL_LOCK = threading.Lock()
TAU2_FAIL_COUNTS: dict[tuple[str, str], int] = {}


def tau2_worker_loop(
    gpu_id: int,
    worker_id: str,
    nb_trials: int,
    ckpt_prefixes: list[str] | None = None,
) -> None:
    port_base = 21000 + gpu_id * 100
    while True:
        ckpts = discover_checkpoints(ckpt_prefixes=ckpt_prefixes)
        claimed = None
        claimed_path = None
        for ckpt in ckpts:
            m_tau2, _ = pending_work(ckpt, nb_trials)
            if not m_tau2:
                continue
            for u in m_tau2:
                with TAU2_FAIL_LOCK:
                    if TAU2_FAIL_COUNTS.get((ckpt["name"], u), 0) >= MAX_TAU2_RETRIES:
                        continue
                cpath = try_claim(f"tau2__{ckpt['name']}__{u}", worker_id, gpu_id)
                if cpath is not None:
                    claimed = (ckpt, u)
                    claimed_path = cpath
                    break
            if claimed is not None:
                break
        if claimed is None:
            log(f"[Phase A GPU {gpu_id}] No more unclaimed τ² cells.")
            return
        ckpt, u = claimed
        try:
            run_tau2_cell(ckpt, u, gpu_id, port_base)
            if not is_tau2_done(ckpt["name"], u):
                with TAU2_FAIL_LOCK:
                    cnt = TAU2_FAIL_COUNTS.get((ckpt["name"], u), 0) + 1
                    TAU2_FAIL_COUNTS[(ckpt["name"], u)] = cnt
                if cnt >= MAX_TAU2_RETRIES:
                    log(
                        f"[Phase A GPU {gpu_id}] Giving up on {ckpt['name']} x {u} after {cnt} failed attempts."
                    )
            write_summary(nb_trials)
        except Exception as exc:
            with TAU2_FAIL_LOCK:
                TAU2_FAIL_COUNTS[(ckpt["name"], u)] = (
                    TAU2_FAIL_COUNTS.get((ckpt["name"], u), 0) + 1
                )
            log(f"[Phase A GPU {gpu_id}] ERROR on {ckpt['name']} x {u}: {exc}")
        finally:
            if claimed_path is not None:
                try:
                    claimed_path.unlink()
                except FileNotFoundError:
                    pass


def run_phase_b_v2(
    worker_id: str,
    gw_key: str,
    nb_trials: int,
    nb_conc: int,
    nb_global_parallel: int,
    extra_27b_max_bs: int,
    max_steps: int,
    nb_max_priority: int,
    extra_27b_gpus: list[int] | None = None,
    extra_4b_user_gpus: list[int] | None = None,
    extra_4b_user_max_bs: int = 128,
    policy_gpus: list[int] | None = None,
    policy_max_running: int = 64,
    policy_hicache_gb: int = 0,
    policy_hicache_write_policy: str = "write_back",
    policy_sglang_stack: str = "qwen38",
    perm_27b_weight: int = 16,
    ckpt_prefixes: list[str] | None = None,
) -> None:
    """V2 Phase B: (1+N)x 27B + (1+M)x 4B-user pools behind LB proxies + co-located 4B policies."""
    all_ckpts = discover_checkpoints(ckpt_prefixes=ckpt_prefixes)
    target_ckpts = filter_nb_checkpoints(all_ckpts, max_priority=nb_max_priority)
    pending_ckpts = [c for c in target_ckpts if pending_work(c, nb_trials)[1]]
    if not pending_ckpts:
        log(
            f"[Phase B V2] No pending AgentNoiseBench checkpoints (max_priority=P{nb_max_priority})."
        )
        return

    extra_specs = (
        [(g, 30000 + (g - 1) * 10) for g in extra_27b_gpus]
        if extra_27b_gpus is not None
        else list(EXTRA_27B_SPECS)
    )
    extra_4b_gpus = list(extra_4b_user_gpus) if extra_4b_user_gpus else []
    pol_gpus = list(policy_gpus) if policy_gpus is not None else list(NB_POLICY_GPUS)
    extra_27b_set = {g for g, _ in extra_specs}
    extra_4b_set = set(extra_4b_gpus)
    pol_set = set(pol_gpus)
    overlap = (
        (extra_27b_set & extra_4b_set)
        | (extra_27b_set & pol_set)
        | (extra_4b_set & pol_set)
    )
    if overlap:
        raise ValueError(
            f"Overlapping GPU assignments in Phase B V2: {sorted(overlap)}"
        )
    managed_gpus = sorted(extra_27b_set | extra_4b_set | pol_set)

    ensure_gpus_clean(managed_gpus, allow_kill=True, phase="Phase B V2 Pre-Flight")
    perm = check_permanent_services(gw_key)
    if not all(perm.values()):
        raise RuntimeError(f"Permanent GPU 0-1 services unhealthy: {perm}")

    waves = plan_policy_colocation(pending_ckpts, pol_gpus, NB_MAX_CKPTS_PER_GPU)
    log(
        f"[Phase B V2] {len(pending_ckpts)} pending checkpoints (P0..P{nb_max_priority}) -> "
        f"{len(waves)} wave(s) on policy GPUs {pol_gpus} + {1 + len(extra_specs)}x 27B "
        f"(GPU 0 w={perm_27b_weight} + GPUs {[g for g, _ in extra_specs]} bs={extra_27b_max_bs}) + "
        f"{1 + len(extra_4b_gpus)}x 4B-users (GPU 1 + GPUs {extra_4b_gpus} bs={extra_4b_user_max_bs}), "
        f"policy_stack={policy_sglang_stack}, policy_bs={policy_max_running}, "
        f"hicache={policy_hicache_gb}GB/{policy_hicache_write_policy}."
    )

    proxy: Local27BLBProxy | None = None
    proxy_3_4b: Local27BLBProxy | None = None
    proxy_35_4b: Local27BLBProxy | None = None
    extra_27b_procs: list[subprocess.Popen] = []
    extra_4b_procs: list[subprocess.Popen] = []
    extra_3_4b_endpoints: list[tuple[int, int]] = []
    extra_35_4b_endpoints: list[tuple[int, int]] = []
    total_fail = 0
    try:
        # Start extra 27B replicas and extra 4B user pairs in parallel
        boot_workers = len(extra_specs) + len(extra_4b_gpus)
        if boot_workers > 0:
            with ThreadPoolExecutor(max_workers=boot_workers) as ex:
                futs_27b = {
                    ex.submit(
                        start_extra_27b_server,
                        g,
                        port,
                        OUT_ROOT / f"extra_27b_{worker_id}_gpu{g}.log",
                        extra_27b_max_bs,
                        0.78,
                        65536,
                        True,
                    ): g
                    for g, port in extra_specs
                }
                futs_4b = {
                    ex.submit(
                        start_extra_4b_user_pair,
                        g,
                        OUT_ROOT,
                        worker_id,
                        extra_4b_user_max_bs,
                        0.44,
                        65536,
                    ): g
                    for g in extra_4b_gpus
                }
                for fut in as_completed(list(futs_27b) + list(futs_4b)):
                    if fut in futs_27b:
                        proc, _, _ = fut.result()
                        extra_27b_procs.append(proc)
                    else:
                        g = futs_4b[fut]
                        p3, port3, p35, port35 = fut.result()
                        extra_4b_procs.extend([p3, p35])
                        extra_3_4b_endpoints.append((g, port3))
                        extra_35_4b_endpoints.append((g, port35))

        backends = [
            {
                "name": "gpu0-27b",
                "url": LOCAL_27B_URL,
                "key": gw_key,
                "weight": perm_27b_weight,
            }
        ]
        for g, port in extra_specs:
            backends.append(
                {
                    "name": f"gpu{g}-27b",
                    "url": f"http://127.0.0.1:{port}",
                    "key": "EMPTY",
                    "weight": extra_27b_max_bs,
                }
            )
        proxy = Local27BLBProxy(
            backends=backends,
            port=PROXY_27B_PORT,
            force_disable_thinking=True,
            default_max_tokens=4096,
            default_temperature=0.0,
        )
        proxy.start()

        u3_url: str | None = None
        u35_url: str | None = None
        u3_key: str | None = None
        u35_key: str | None = None
        if extra_4b_gpus:
            backends_3_4b = [
                {
                    "name": "gpu1-3-4b",
                    "url": LOCAL_3_4B_URL,
                    "key": gw_key,
                    "weight": 128,
                }
            ]
            for g, port in sorted(extra_3_4b_endpoints):
                backends_3_4b.append(
                    {
                        "name": f"gpu{g}-3-4b",
                        "url": f"http://127.0.0.1:{port}",
                        "key": "EMPTY",
                        "weight": extra_4b_user_max_bs,
                    }
                )
            proxy_3_4b = Local27BLBProxy(
                backends=backends_3_4b,
                port=PROXY_3_4B_PORT,
                force_disable_thinking=False,
                default_max_tokens=4096,
                default_temperature=0.0,
            )
            proxy_3_4b.start()

            backends_35_4b = [
                {
                    "name": "gpu1-35-4b",
                    "url": LOCAL_35_4B_URL,
                    "key": gw_key,
                    "weight": 128,
                }
            ]
            for g, port in sorted(extra_35_4b_endpoints):
                backends_35_4b.append(
                    {
                        "name": f"gpu{g}-35-4b",
                        "url": f"http://127.0.0.1:{port}",
                        "key": "EMPTY",
                        "weight": extra_4b_user_max_bs,
                    }
                )
            proxy_35_4b = Local27BLBProxy(
                backends=backends_35_4b,
                port=PROXY_35_4B_PORT,
                force_disable_thinking=True,
                default_max_tokens=4096,
                default_temperature=0.0,
            )
            proxy_35_4b.start()

            u3_url = proxy_3_4b.base_url
            u35_url = proxy_35_4b.base_url
            u3_key = "EMPTY"
            u35_key = "EMPTY"

        for wave_idx, placements in enumerate(waves, 1):
            wave_names = [
                f"{p['ckpt']['name']}@G{p['gpu']}:{p['port']}" for p in placements
            ]
            log(
                f"[Phase B V2] Wave {wave_idx}/{len(waves)} launching {len(placements)} co-located 4B policies: {wave_names}"
            )
            policy_procs = launch_colocated_policy_wave(
                placements,
                OUT_ROOT / "_policy_logs",
                max_running_requests=policy_max_running,
                hicache_size_gb=policy_hicache_gb,
                hicache_write_policy=policy_hicache_write_policy,
                sglang_stack=policy_sglang_stack,
            )
            try:
                jobs = interleave_wave_jobs(placements, nb_trials)
                log(
                    f"[Phase B V2] Wave {wave_idx}/{len(waves)} running {len(jobs)} AgentNoiseBench runs "
                    f"(global_parallel={nb_global_parallel}, conc={nb_conc})"
                )
                t0 = time.time()
                done_ok, done_fail = 0, 0
                with ThreadPoolExecutor(max_workers=nb_global_parallel) as ex:
                    futs = [
                        ex.submit(
                            run_single_nb,
                            pl["ckpt"]["name"],
                            u,
                            dom,
                            cond,
                            pl["port"],
                            proxy.base_url,
                            gw_key,
                            nb_trials,
                            nb_conc,
                            max_steps,
                            None,
                            None,
                            u35_url,
                            u3_url,
                            u35_key,
                            u3_key,
                        )
                        for pl, u, dom, cond in jobs
                    ]
                    for fut in as_completed(futs):
                        cname, u, dom, cond_name, rc, dt, n_sims = fut.result()
                        if rc == 0 and is_nb_done(cname, u, dom, cond_name, nb_trials):
                            done_ok += 1
                        else:
                            done_fail += 1
                            log(
                                f"[Phase B V2] NB FAIL {cname} {u}/{dom}/{cond_name} "
                                f"rc={rc} sims={n_sims} ({dt:.0f}s)"
                            )
                        tot_done = done_ok + done_fail
                        if tot_done % 12 == 0 or tot_done == len(jobs):
                            write_summary(nb_trials)
                            elapsed_m = (time.time() - t0) / 60.0
                            log(
                                f"[Phase B V2] Wave {wave_idx} progress: {tot_done}/{len(jobs)} "
                                f"(ok={done_ok}, fail={done_fail}, elapsed={elapsed_m:.1f}m)"
                            )
                extra_stats = ""
                if proxy_3_4b is not None and proxy_35_4b is not None:
                    extra_stats = (
                        f" | proxy_3_4b={proxy_3_4b.pool.stats()}"
                        f" | proxy_35_4b={proxy_35_4b.pool.stats()}"
                    )
                log(
                    f"[Phase B V2] Wave {wave_idx} DONE: ok={done_ok} fail={done_fail} "
                    f"({(time.time() - t0) / 60:.1f}m) | proxy_27b={proxy.pool.stats()}{extra_stats}"
                )
                total_fail += done_fail
            finally:
                for p in policy_procs:
                    stop_process(p)
                time.sleep(3)
                ensure_gpus_clean(
                    pol_gpus,
                    allow_kill=True,
                    phase=f"Phase B Wave {wave_idx} Cleanup",
                )
    finally:
        if proxy_3_4b is not None:
            proxy_3_4b.stop()
        if proxy_35_4b is not None:
            proxy_35_4b.stop()
        if proxy is not None:
            proxy.stop()
        for p in extra_4b_procs:
            stop_process(p)
        for p in extra_27b_procs:
            stop_process(p)
        stop_all_active_procs()
        time.sleep(5)
        ensure_gpus_clean(
            managed_gpus, allow_kill=True, phase="Phase B V2 Post-Teardown"
        )
        log(
            f"[Phase B V2] All temporary servers stopped and GPUs {managed_gpus} reclaimed."
        )
    if total_fail > 0:
        raise RuntimeError(
            f"[Phase B V2] Completed with {total_fail} failed AgentNoiseBench run(s)"
        )


def run_gate_v2(worker_id: str, max_steps: int, extra_27b_max_bs: int = 32) -> None:
    """3-5 minute live 8-GPU V2 verification gate proving:
    1. Clean GPU 2-7 reclamation before & after without touching GPU 0-1 permanent services.
    2. 4x extra 27B (GPUs 2-5, NEXTN ON, bs=32) + 2x (3x co-located 4B policy on GPUs 6-7)
       all boot cleanly with VRAM headroom and pass chat-completion probes.
    3. Request-level LB proxy enforces `enable_thinking=false` on tool-noise & deviation audit,
       produces valid noise injections & non-null SGA verdicts, balances across all 5x 27B GPUs,
       and measures actual 8-GPU tasks/min throughput -> GATE_V2_REPORT.md.
    """
    gate_dir = OUT_ROOT / "_gate_v2"
    if gate_dir.exists():
        shutil.rmtree(gate_dir, ignore_errors=True)
    gate_dir.mkdir(parents=True, exist_ok=True)
    gw_key = load_gateway_key()
    mon = GPUMonitor(gate_dir / f"gpu_monitor_{worker_id}.csv", interval_sec=10.0)
    mon.start()

    report: list[str] = [
        "# Live 8-GPU Phase-B V2 Verification & Throughput Gate Report",
        "",
        f"- Host: `{socket.gethostname()}` (`{worker_id}`)",
        "- Topology: `5x Qwen3.8-27B-FP8 (GPU 0 + GPUs 2-5) + 1x 4B Users (GPU 1) + 6x Co-located 4B Policies (GPUs 6-7)`",
        f"- Started: `{time.strftime('%Y-%m-%d %H:%M:%S %Z')}`",
        "",
    ]
    all_passed = True
    proxy: Local27BLBProxy | None = None

    try:
        mon.set_phase("preflight")
        pre_stats = ensure_gpus_clean(
            [2, 3, 4, 5, 6, 7], allow_kill=True, phase="Gate V2 Pre-Flight"
        )
        perm_pre = check_permanent_services(gw_key)
        report.append("## 1. Pre-Flight GPU Clean & Permanent Service Check")
        report.append("")
        report.append(
            "- Permanent GPU 0-1 health: "
            + ", ".join(f"`{k}`={'OK' if v else 'FAIL'}" for k, v in perm_pre.items())
        )
        if not all(perm_pre.values()):
            raise RuntimeError(
                f"Permanent GPU 0-1 services unhealthy before gate: {perm_pre}"
            )
        report.append(
            "- Pre-flight VRAM (MiB): "
            + ", ".join(f"G{r['index']}={r['mem_used']}" for r in pre_stats)
        )
        report.append("")

        # Launch 4x extra 27B (GPUs 2-5) AND 6x co-located 4B policies (GPUs 6-7) in parallel!
        mon.set_phase("launch_all")
        ckpts = filter_nb_checkpoints(discover_checkpoints(), max_priority=1)[:6]
        if len(ckpts) < 6:
            while len(ckpts) < 6:
                ckpts.append(ckpts[0])
        placements = plan_policy_colocation(
            ckpts, NB_POLICY_GPUS, NB_MAX_CKPTS_PER_GPU
        )[0]

        t_boot0 = time.time()
        extra_rows: list[tuple[int, int, float, int]] = []
        with ThreadPoolExecutor(max_workers=2) as boot_ex:

            def _boot_27bs() -> None:
                with ThreadPoolExecutor(max_workers=len(EXTRA_27B_SPECS)) as ex:
                    futs = {
                        ex.submit(
                            start_extra_27b_server,
                            g,
                            port,
                            gate_dir / f"extra_27b_gpu{g}.log",
                            extra_27b_max_bs,
                            0.78,
                            65536,
                            True,
                        ): (g, port)
                        for g, port in EXTRA_27B_SPECS
                    }
                    for fut in as_completed(futs):
                        g, port = futs[fut]
                        _, dt, vram = fut.result()
                        extra_rows.append((g, port, dt, vram))

            f_27b = boot_ex.submit(_boot_27bs)
            f_pol = boot_ex.submit(
                launch_colocated_policy_wave, placements, gate_dir, 64
            )
            f_27b.result()
            f_pol.result()

        boot_wall = time.time() - t_boot0
        post_boot_stats = {r["index"]: r for r in query_gpu_stats()}
        report.append(
            f"## 2. Parallel Startup & VRAM Check (total boot wall = {boot_wall:.1f}s)"
        )
        report.append("")
        report.append(
            "| GPU | Role | VRAM Used (MiB) | VRAM Total (MiB) | Headroom (MiB) |"
        )
        report.append("| --- | --- | --- | --- | --- |")
        for g in range(8):
            r = post_boot_stats[g]
            role = (
                "Permanent 27B (bs=16)"
                if g == 0
                else "Permanent 4B Users"
                if g == 1
                else f"Temp 27B NEXTN (bs={extra_27b_max_bs})"
                if g in (2, 3, 4, 5)
                else "3x Co-located 4B Policies (mem=0.27)"
            )
            report.append(
                f"| GPU {g} | {role} | {r['mem_used']} | {r['mem_total']} | {r['mem_total'] - r['mem_used']} |"
            )
        report.append("")

        backends = [
            {"name": "gpu0-27b", "url": LOCAL_27B_URL, "key": gw_key, "weight": 16}
        ]
        for g, port in EXTRA_27B_SPECS:
            backends.append(
                {
                    "name": f"gpu{g}-27b",
                    "url": f"http://127.0.0.1:{port}",
                    "key": "EMPTY",
                    "weight": extra_27b_max_bs,
                }
            )
        proxy = Local27BLBProxy(
            backends=backends,
            port=PROXY_27B_PORT,
            force_disable_thinking=True,
            default_max_tokens=4096,
            default_temperature=0.0,
        )
        proxy.start()

        # Run 18 concurrent micro-jobs (3 per co-located checkpoint) x 16 tasks = 288 tasks!
        # Covers all 3 users, both domains, and heavy tool_induce / tool_wrong / user_ambiguity!
        cond_map = {c[0]: c for c in NB_CONDITIONS}
        micro_specs = []
        combos = [
            ("qwen38-27b", "retail", cond_map["tool_induce"]),
            ("qwen35-4b", "retail", cond_map["tool_wrong"]),
            ("qwen3-4b", "retail", cond_map["user_ambiguity"]),
            ("qwen38-27b", "airline", cond_map["tool_induce"]),
            ("qwen35-4b", "airline", cond_map["user_ambiguity"]),
            ("qwen3-4b", "retail", cond_map["tool_induce"]),
        ]
        for idx, pl in enumerate(placements):
            for k in range(3):
                u, dom, cond = combos[(idx + k) % len(combos)]
                micro_specs.append((pl, u, dom, cond))

        task_limit = 16
        conc = 16
        mon.reset_window()
        mon.set_phase("v2_micro_bench")
        t0 = time.time()
        ok_tasks = 0
        err_jobs = 0
        tool_jobs_checked = 0
        tool_inj_sims = 0
        tool_total_sims = 0
        tool_sga_valid = 0
        job_durs: dict[str, list[float]] = {}

        with ThreadPoolExecutor(max_workers=len(micro_specs)) as ex:
            futs = {
                ex.submit(
                    run_single_nb,
                    pl["ckpt"]["name"],
                    u,
                    dom,
                    cond,
                    pl["port"],
                    proxy.base_url,
                    gw_key,
                    1,
                    conc,
                    max_steps,
                    gate_dir / f"run_{i}_{pl['ckpt']['name']}",
                    task_limit,
                ): (i, pl, u, dom, cond)
                for i, (pl, u, dom, cond) in enumerate(micro_specs)
            }
            for fut in as_completed(futs):
                i, pl, u, dom, cond = futs[fut]
                cname, _u, _dom, cond_name, rc, dt, n_sims = fut.result()
                job_durs.setdefault(cond_name, []).append(dt)
                if rc == 0 and n_sims >= task_limit:
                    ok_tasks += n_sims
                    # Audit noise injection & deviation judge validity on tool_* runs
                    if cond_name.startswith("tool_"):
                        tool_jobs_checked += 1
                        res_p = (
                            gate_dir
                            / f"run_{i}_{cname}"
                            / u
                            / f"{dom}_{cond_name}.json"
                        )
                        if res_p.exists():
                            d = json.loads(res_p.read_text())
                            for sim in d.get("simulations", []):
                                tool_total_sims += 1
                                if sim.get("noise_injections"):
                                    tool_inj_sims += 1
                                ri = sim.get("reward_info") or {}
                                if (
                                    ri.get("sga") is not None
                                    or (ri.get("info") or {}).get("sga") is not None
                                ):
                                    tool_sga_valid += 1
                else:
                    err_jobs += 1
                    all_passed = False
                    log(
                        f"[Gate V2] JOB FAIL {cname} {u}/{dom}/{cond_name} rc={rc} sims={n_sims} ({dt:.1f}s)"
                    )

        wall = time.time() - t0
        tpm = (ok_tasks / wall) * 60.0 if wall > 0 else 0.0
        snap = mon.snapshot_summary()
        pstats = proxy.pool.stats()

        # Check validity gate assertions
        inj_rate = (tool_inj_sims / tool_total_sims) if tool_total_sims else 0.0
        if tool_total_sims > 0 and inj_rate < 0.25:
            all_passed = False

        report.append(
            f"## 3. V2 8-GPU Throughput & Quality Audit ({len(micro_specs)} jobs x {task_limit} tasks = {len(micro_specs) * task_limit} tasks)"
        )
        report.append("")
        report.append(f"- Wall time: **`{wall:.1f}s`** ({wall / 60:.2f} min)")
        report.append(
            f"- Measured throughput: **`{tpm:.1f} tasks/min`** (vs V1 `7.8 tasks/min` -> **`{tpm / 7.8:.1f}x` speedup**)"
        )
        report.append(
            f"- Completed tasks: `{ok_tasks}/{len(micro_specs) * task_limit}` (`err_jobs={err_jobs}`)"
        )
        report.append(
            f"- Non-thinking Tool-Noise Audit (`tool_induce` + `tool_wrong`): "
            f"jobs={tool_jobs_checked}, noise_injected={tool_inj_sims}/{tool_total_sims} ({inj_rate * 100:.1f}%), "
            f"sga_present={tool_sga_valid}/{tool_total_sims}"
        )
        for cname, durs in sorted(job_durs.items()):
            report.append(
                f"- Job wall `{cname}`: avg=`{sum(durs) / len(durs):.1f}s`, max=`{max(durs):.1f}s` (n={len(durs)})"
            )
        report.append("")
        report.append("### Per-GPU Utilization During Benchmark")
        report.append("")
        report.append("| GPU | Avg Util | Max Util | Max VRAM (MiB) |")
        report.append("| --- | --- | --- | --- |")
        for g in range(8):
            st = snap.get(g)
            if st:
                report.append(
                    f"| GPU {g} | {st['util_avg']:.1f}% | {st['util_max']:.0f}% | {st['mem_max']} |"
                )
        report.append("")
        report.append("### 27B Request-Level LB Proxy Stats")
        report.append("")
        report.append(
            "| Backend | Weight | Requests | Errors | Avg Latency (s) | Avg Comp Tokens |"
        )
        report.append("| --- | --- | --- | --- | --- | --- |")
        for bs in pstats:
            report.append(
                f"| `{bs['name']}` | {bs['weight']} | {bs['requests']} | {bs['errors']} | "
                f"{bs['avg_latency_s']:.2f} | {bs['avg_comp_tokens']:.1f} |"
            )
        report.append("")
    except Exception as exc:
        all_passed = False
        report.append(f"## ERROR\n\n`{exc}`\n")
        log(f"[Gate V2] FATAL ERROR: {exc}")
    finally:
        mon.set_phase("teardown")
        if proxy is not None:
            proxy.stop()
        stop_all_active_procs()
        time.sleep(5)
        try:
            post_stats = ensure_gpus_clean(
                [2, 3, 4, 5, 6, 7], allow_kill=True, phase="Gate V2 Post-Teardown"
            )
            perm_post = check_permanent_services(gw_key)
            report.append("## 4. Post-Teardown Reclamation & Permanent Service Check")
            report.append("")
            report.append(
                "- Post-teardown VRAM (MiB): "
                + ", ".join(f"G{r['index']}={r['mem_used']}" for r in post_stats)
            )
            report.append(
                "- Permanent GPU 0-1 health: "
                + ", ".join(
                    f"`{k}`={'OK' if v else 'FAIL'}" for k, v in perm_post.items()
                )
            )
            if not all(perm_post.values()):
                all_passed = False
        except Exception as exc:
            all_passed = False
            report.append(f"- Post-teardown check FAILED: `{exc}`")
        mon.stop()

    report.extend(
        [
            "",
            f"## Verdict: **{'PASS' if all_passed else 'FAIL'}**",
            f"- Finished: `{time.strftime('%Y-%m-%d %H:%M:%S %Z')}`",
        ]
    )
    rep_path = OUT_ROOT / "GATE_V2_REPORT.md"
    rep_path.write_text("\n".join(report) + "\n")
    log(f"[Gate V2] Wrote {rep_path} (verdict={'PASS' if all_passed else 'FAIL'})")
    if not all_passed:
        sys.exit(1)


def main() -> None:
    global NB_OUT, SUMMARY_PATH, ACTIVE_MAX_STEPS
    install_signal_handlers()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", default=socket.gethostname())
    ap.add_argument("--gpus", default="2,3,4,5,6,7")
    ap.add_argument("--extra-27b-gpus", default=None)
    ap.add_argument("--extra-4b-user-gpus", default=None)
    ap.add_argument("--extra-4b-user-max-bs", type=int, default=128)
    ap.add_argument("--policy-gpus", default=None)
    ap.add_argument("--perm-27b-weight", type=int, default=16)
    ap.add_argument("--policy-max-running", type=int, default=64)
    ap.add_argument("--policy-hicache-gb", type=int, default=0)
    ap.add_argument("--policy-hicache-write-policy", default="write_back")
    ap.add_argument(
        "--policy-sglang-stack", choices=("qwen38", "areal"), default="qwen38"
    )
    ap.add_argument("--tau2-conc-4b", type=int, default=None)
    ap.add_argument("--tau2-conc-27b", type=int, default=None)
    ap.add_argument("--ckpt-prefix", default=None)
    ap.add_argument("--nb-trials", type=int, default=1)
    ap.add_argument("--nb-conc", type=int, default=16)
    ap.add_argument("--nb-global-parallel", type=int, default=24)
    ap.add_argument("--nb-max-priority", type=int, default=1)
    ap.add_argument("--extra-27b-max-bs", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--nb-subdir", default=None)
    ap.add_argument("--summary-name", default=None)
    ap.add_argument("--skip-tau2", action="store_true")
    ap.add_argument("--skip-nb", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gate-v2", action="store_true")
    args = ap.parse_args()

    ACTIVE_MAX_STEPS = args.max_steps
    NB_OUT, SUMMARY_PATH = resolve_nb_output_paths(
        args.max_steps, args.nb_subdir, args.summary_name
    )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TAU2_OUT.mkdir(parents=True, exist_ok=True)
    NB_OUT.mkdir(parents=True, exist_ok=True)
    if not Path(BASE_CONFIG).exists():
        shutil.copy2(PREV_TAU2_ROOT / "eval_base_config.yaml", BASE_CONFIG)

    if args.gate_v2:
        run_gate_v2(args.worker_id, args.max_steps, args.extra_27b_max_bs)
        return

    if args.tau2_conc_4b is not None:
        USERS["qwen3-4b"]["concurrency"] = args.tau2_conc_4b
        USERS["qwen35-4b"]["concurrency"] = args.tau2_conc_4b
    if args.tau2_conc_27b is not None:
        USERS["qwen38-27b"]["concurrency"] = args.tau2_conc_27b

    ckpt_prefixes = (
        [p.strip() for p in args.ckpt_prefix.split(",") if p.strip()]
        if args.ckpt_prefix
        else None
    )
    extra_27b_gpus = (
        [int(x) for x in args.extra_27b_gpus.split(",") if x.strip()]
        if args.extra_27b_gpus is not None
        else None
    )
    extra_4b_user_gpus = (
        [int(x) for x in args.extra_4b_user_gpus.split(",") if x.strip()]
        if args.extra_4b_user_gpus is not None
        else None
    )
    policy_gpus = (
        [int(x) for x in args.policy_gpus.split(",") if x.strip()]
        if args.policy_gpus is not None
        else None
    )

    ckpts = discover_checkpoints(ckpt_prefixes=ckpt_prefixes)
    nb_ckpts = filter_nb_checkpoints(ckpts, max_priority=args.nb_max_priority)
    log(
        f"Discovered {len(ckpts)} checkpoints (Phase B target P0..P{args.nb_max_priority}: {len(nb_ckpts)} ckpts, "
        f"nb_trials={args.nb_trials}, nb_users={NB_USERS}, domains={NB_DOMAINS}):"
    )
    tot_t2, tot_nb = 0, 0
    nb_names = {c["name"] for c in nb_ckpts}
    for c in ckpts:
        m_t2, m_nb = pending_work(c, args.nb_trials)
        tot_t2 += len(m_t2)
        in_nb = c["name"] in nb_names
        if in_nb:
            tot_nb += len(m_nb)
        log(
            f"  - [P{c['priority']}] {c['name']:34s} parser={c['parser']:6s} "
            f"pending_tau2={len(m_t2)}/3 pending_nb={len(m_nb)}/72 {'(NB active)' if in_nb else '(NB skipped)'}"
        )
    log(
        f"TOTAL pending right now: tau2={tot_t2} cells, "
        f"noisebench={tot_nb} runs (P0..P{args.nb_max_priority}, 3 users x 24 conds)"
    )

    if args.dry_run:
        eff_27b = (
            extra_27b_gpus
            if extra_27b_gpus is not None
            else [g for g, _ in EXTRA_27B_SPECS]
        )
        eff_4b = extra_4b_user_gpus or []
        eff_pol = policy_gpus if policy_gpus is not None else NB_POLICY_GPUS
        waves = plan_policy_colocation(
            nb_ckpts,
            eff_pol,
            NB_MAX_CKPTS_PER_GPU,
        )
        log(
            f"Dry-run Phase B V2 topology: extra_27b={eff_27b}, extra_4b_users={eff_4b}, "
            f"policy_gpus={eff_pol}, policy_stack={args.policy_sglang_stack}, "
            f"policy_hicache={args.policy_hicache_gb}GB/{args.policy_hicache_write_policy}, waves={len(waves)}"
        )
        for idx, w in enumerate(waves, 1):
            log(
                f"  Wave {idx}: "
                + ", ".join(
                    f"{p['ckpt']['name']}@G{p['gpu']}:{p['port']}(mem={p['mem_fraction']})"
                    for p in w
                )
            )
            sample_jobs = interleave_wave_jobs(w, args.nb_trials)[:6]
            if sample_jobs:
                log(
                    "    First 6 scheduled jobs (LPT x cross-user): "
                    + ", ".join(
                        f"{pl['ckpt']['name']}:{u}/{dom}/{cond[0]}"
                        for pl, u, dom, cond in sample_jobs
                    )
                )
        write_summary(args.nb_trials)
        return

    gw_key = load_gateway_key()
    mon = GPUMonitor(OUT_ROOT / f"gpu_monitor_{args.worker_id}.csv", interval_sec=30.0)
    mon.start()
    try:
        if not args.skip_tau2:
            mon.set_phase("phase_a_tau2")
            gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
            ensure_gpus_clean(gpus, allow_kill=True, phase="Phase A Pre-Flight")
            perm = check_permanent_services(gw_key)
            if not all(perm.values()):
                raise RuntimeError(f"Permanent GPU 0-1 services unhealthy: {perm}")
            threads = [
                threading.Thread(
                    target=tau2_worker_loop,
                    args=(g, args.worker_id, args.nb_trials, ckpt_prefixes),
                    daemon=False,
                )
                for g in gpus
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        if not args.skip_nb:
            mon.set_phase("phase_b_noisebench_v2")
            run_phase_b_v2(
                worker_id=args.worker_id,
                gw_key=gw_key,
                nb_trials=args.nb_trials,
                nb_conc=args.nb_conc,
                nb_global_parallel=args.nb_global_parallel,
                extra_27b_max_bs=args.extra_27b_max_bs,
                max_steps=args.max_steps,
                nb_max_priority=args.nb_max_priority,
                extra_27b_gpus=extra_27b_gpus,
                extra_4b_user_gpus=extra_4b_user_gpus,
                extra_4b_user_max_bs=args.extra_4b_user_max_bs,
                policy_gpus=policy_gpus,
                policy_max_running=args.policy_max_running,
                policy_hicache_gb=args.policy_hicache_gb,
                policy_hicache_write_policy=args.policy_hicache_write_policy,
                policy_sglang_stack=args.policy_sglang_stack,
                perm_27b_weight=args.perm_27b_weight,
                ckpt_prefixes=ckpt_prefixes,
            )
    finally:
        mon.stop()

    write_summary(args.nb_trials)
    log(f"ALL DONE on {args.worker_id}. Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
