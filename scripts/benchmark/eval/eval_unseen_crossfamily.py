#!/usr/bin/env python3
"""1/2/3/4-GPU τ²-bench + AgentNoiseBench evaluation primitive.

Evaluates trained checkpoints against any selected user simulator pool (Seen-3
Qwen or Unseen cross-family users: Ministral-3-3B, Gemma-4-E4B, Gemma-4-12B,
GLM-4.7-Flash, GLM-4.6V-Flash, GPT-OSS-20B).

Supports three NL-judge / NoiseBench-judge backends:
  - external:  routes through a local normalizing proxy to a remote 27B-BF16
               gateway URL (or endpoint JSON) with `enable_thinking=false`.
  - local-fp8: self-contained local Qwen3.8-27B-FP8 judge.
  - local-8b:  self-contained lightweight local meta-llama/Llama-3.1-8B-Instruct judge.

Supports 1-GPU (serial), 2-GPU (user/policy split), 3-GPU (parallel), and
4-GPU (parallel with dedicated judge or 3 user GPUs + 1 policy GPU) layouts,
plus `--port-offset` so an 8-GPU pod can run two 4-GPU shards side-by-side.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.benchmark.eval import eval_unified_matrix as ev

D = ev.D
REPO = ev.REPO
PYTHON = ev.PYTHON
QWEN38_PYTHON = ev.QWEN38_PYTHON
SHARED_HF_HUB = Path("/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub")
DEFAULT_JUDGE_API_KEY_FILE = (
    "/root/phai-data/root-config/phai-dev/home/.config/phai-keys/sglang-gateway.key"
)
LOCAL_8B_JUDGE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LOCAL_8B_JUDGE_HUB_DIR = SHARED_HF_HUB / "models--meta-llama--Llama-3.1-8B-Instruct"
LOCAL_8B_JUDGE_FALLBACK_SNAPSHOT = str(
    LOCAL_8B_JUDGE_HUB_DIR / "snapshots" / "0e9e39f249a16976918f6564b8830bc894c89659"
)
SUPPORTED_JUDGE_MODES = ("external", "local-fp8", "local-8b")
DEFAULT_OUT_ROOT = D / "eval-runs/20261208-unseen-crossfamily"
DEFAULT_CKPTS = (
    "base-sft-step0",
    "retail-base-1user-27b-whiten-step120",
    "retail-base-3user-whiten-step120",
    "retail-m1-uacritic-bal-step120",
    "retail-grpo-3user-groupmixed-step120",
)

UNSEEN_USER_ORDER = ("ministral-3-3b", "gemma-4-e4b", "glm-4.7-flash")
EXTRA3_USER_ORDER = ("glm-4.6v-flash", "gpt-oss-20b", "gemma-4-12b")
SEEN_USER_ORDER = ("qwen3-4b", "qwen35-4b", "qwen38-27b")
_NON_WRITE_TOOLS = frozenset(
    {
        "calculate",
        "think",
        "transfer_to_human_agents",
        "find_user_id_by_email",
        "find_user_id_by_name_zip",
        "get_flight_status",
        "get_item_details",
        "get_order_details",
        "get_product_details",
        "get_reservation_details",
        "get_user_details",
        "list_all_airports",
        "list_all_product_types",
        "search_direct_flight",
        "search_onestop_flight",
    }
)
_NON_STOP_REASONS = frozenset(
    {"timeout", "max_steps", "context_limit", "too_many_errors"}
)


def compute_tau2_heterogeneity_profile(cell_dir: Path) -> dict[str, float] | None:
    """Compute per-user heterogeneity stats directly from saved τ² trajectories."""
    traj_dir = cell_dir / "trajectories"
    if not traj_dir.is_dir():
        return None
    n_eps = 0
    turns_all: list[int] = []
    asst_chars_all: list[int] = []
    asst_chars_win: list[int] = []
    asst_chars_loss: list[int] = []
    asst_toks_all: list[int] = []
    asst_toks_win: list[int] = []
    asst_toks_loss: list[int] = []
    non_stop = 0
    zero_write = 0
    empty_msg = 0
    transfer = 0
    for f in sorted(traj_dir.rglob("*.json")):
        try:
            rec = json.loads(f.read_text())
        except Exception:
            continue
        if rec.get("status") != "completed":
            continue
        msgs = rec.get("messages") or []
        n_eps += 1
        score = float(rec.get("official_score") or 0.0)
        win = score >= 0.5
        if rec.get("stop_reason") in _NON_STOP_REASONS:
            non_stop += 1
        turns_all.append(int(rec.get("policy_turns") or 0))
        ep_chars = 0
        ep_toks = 0
        has_tok_usage = False
        has_write = False
        has_empty = False
        has_transfer = False
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            c = m.get("content") or ""
            tcs = m.get("tool_calls") or []
            if not (isinstance(c, str) and c.strip()) and not tcs:
                has_empty = True
            ep_chars += len(c) if isinstance(c, str) else 0
            usage = m.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                ep_toks += int(usage["completion_tokens"])
                has_tok_usage = True
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                tname = fn.get("name") if isinstance(fn, dict) else tc.get("name")
                if not tname:
                    continue
                if tname == "transfer_to_human_agents":
                    has_transfer = True
                elif tname not in _NON_WRITE_TOOLS and not str(tname).startswith(
                    ("get_", "find_", "list_", "search_")
                ):
                    has_write = True
        asst_chars_all.append(ep_chars)
        (asst_chars_win if win else asst_chars_loss).append(ep_chars)
        if has_tok_usage:
            asst_toks_all.append(ep_toks)
            (asst_toks_win if win else asst_toks_loss).append(ep_toks)
        if not has_write:
            zero_write += 1
        if has_empty:
            empty_msg += 1
        if has_transfer:
            transfer += 1
    if n_eps == 0:
        return None
    w_ch = sum(asst_chars_win) / len(asst_chars_win) if asst_chars_win else 0.0
    l_ch = sum(asst_chars_loss) / len(asst_chars_loss) if asst_chars_loss else 0.0
    w_tk = sum(asst_toks_win) / len(asst_toks_win) if asst_toks_win else 0.0
    l_tk = sum(asst_toks_loss) / len(asst_toks_loss) if asst_toks_loss else 0.0
    return {
        "episodes": float(n_eps),
        "avg_turns": sum(turns_all) / n_eps,
        "asst_chars_mean": sum(asst_chars_all) / n_eps,
        "asst_chars_win": w_ch,
        "asst_chars_loss": l_ch,
        "asst_chars_lw_ratio": (l_ch / w_ch) if w_ch > 0 else 0.0,
        "asst_toks_mean": (sum(asst_toks_all) / len(asst_toks_all))
        if asst_toks_all
        else 0.0,
        "asst_toks_win": w_tk,
        "asst_toks_loss": l_tk,
        "non_stop_pct": 100.0 * non_stop / n_eps,
        "zero_write_pct": 100.0 * zero_write / n_eps,
        "empty_msg_pct": 100.0 * empty_msg / n_eps,
        "transfer_pct": 100.0 * transfer / n_eps,
    }


def resolve_hf_snapshot(hub_model_dir: Path) -> str:
    """Resolve an HF hub model cache directory to its active snapshot directory."""
    ref_main = hub_model_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text().strip()
        cand = hub_model_dir / "snapshots" / rev
        if (cand / "config.json").exists():
            return str(cand)
    snaps_dir = hub_model_dir / "snapshots"
    if snaps_dir.is_dir():
        for cand in sorted(snaps_dir.iterdir()):
            if (cand / "config.json").exists() and (
                (cand / "tokenizer.json").exists()
                or (cand / "tokenizer.model").exists()
            ):
                return str(cand)
    return str(snaps_dir)


def resolve_local_8b_judge_path(override: str | None = None) -> str:
    """Resolve local Llama-3.1-8B-Instruct snapshot path for `--judge-mode local-8b`."""
    if override:
        return str(override)
    cand = resolve_hf_snapshot(LOCAL_8B_JUDGE_HUB_DIR)
    if (Path(cand) / "config.json").exists():
        return cand
    return LOCAL_8B_JUDGE_FALLBACK_SNAPSHOT


def judge_requires_disable_thinking(
    judge_mode: str, judge_model: str | None = None
) -> bool:
    """Return True when the judge backend needs Qwen/Gemma `enable_thinking=false`."""
    if judge_mode == "local-8b":
        return False
    m = (judge_model or "").lower()
    if "llama" in m or "mistral" in m:
        return False
    return True


def _resolve_model_dir(local_name: str, hub_dir: Path) -> str:
    """Prefer $AREAL_MODELS_ROOT/<local_name> (B300/portable), else AiLab HF hub snapshot."""
    models_root = Path(os.environ.get("AREAL_MODELS_ROOT", str(D / "models")))
    direct = models_root / local_name
    if direct.exists():
        return str(direct)
    return resolve_hf_snapshot(hub_dir)


def get_unseen_user_specs() -> dict[str, dict]:
    """Return canonical serving specs for the 3 unseen cross-family user simulators."""
    models_root = Path(os.environ.get("AREAL_MODELS_ROOT", str(D / "models")))
    return {
        "ministral-3-3b": {
            "model_path": str(models_root / "Ministral-3-3B-Instruct-2512"),
            "served_name": "mistralai/Ministral-3-3B-Instruct-2512",
            "nb_alias": "user_ministral_3_3b",
            "tool_parser": "mistral",
            "reasoning_parser": None,
            "dtype": "auto",
            "kv_cache_dtype": "auto",
            "disable_thinking": False,
            "tau2_concurrency": 48,
            "context_length": 65536,
            "port": 31001,
        },
        "gemma-4-e4b": {
            "model_path": _resolve_model_dir(
                "gemma-4-E4B-it", SHARED_HF_HUB / "models--google--gemma-4-E4B-it"
            ),
            "served_name": "google/gemma-4-E4B-it",
            "nb_alias": "user_gemma_4_e4b",
            "tool_parser": "gemma4",
            "reasoning_parser": "gemma4",
            "dtype": "bfloat16",
            "kv_cache_dtype": "auto",
            "disable_thinking": True,
            "tau2_concurrency": 48,
            "context_length": 65536,
            "port": 31002,
        },
        "glm-4.7-flash": {
            "model_path": _resolve_model_dir(
                "GLM-4.7-Flash", SHARED_HF_HUB / "models--zai-org--GLM-4.7-Flash"
            ),
            "served_name": "zai-org/GLM-4.7-Flash",
            "nb_alias": "user_glm_4_7_flash",
            "tool_parser": "glm47",
            "reasoning_parser": "glm45",
            "dtype": "bfloat16",
            "kv_cache_dtype": "auto",
            "disable_thinking": True,
            "tau2_concurrency": 24,
            "context_length": 65536,
            "port": 31003,
        },
    }


def get_all_candidate_user_specs() -> dict[str, dict]:
    """Return serving specs for the primary 3 unseen users plus extra candidate models."""
    models_root = Path(os.environ.get("AREAL_MODELS_ROOT", str(D / "models")))
    specs = get_unseen_user_specs()
    specs.update(
        {
            "gemma-4-12b": {
                "model_path": str(models_root / "gemma-4-12B-it"),
                "served_name": "google/gemma-4-12B-it",
                "nb_alias": "user_gemma_4_12b",
                "tool_parser": "gemma4",
                "reasoning_parser": "gemma4",
                "dtype": "bfloat16",
                "kv_cache_dtype": "auto",
                "disable_thinking": True,
                "reasoning_effort": None,
                "tau2_concurrency": 64,
                "context_length": 65536,
                "port": 31004,
            },
            "glm-4.6v-flash": {
                "model_path": _resolve_model_dir(
                    "GLM-4.6V-Flash", SHARED_HF_HUB / "models--zai-org--GLM-4.6V-Flash"
                ),
                "served_name": "zai-org/GLM-4.6V-Flash",
                "nb_alias": "user_glm_4_6v_flash",
                "tool_parser": "glm45",
                "reasoning_parser": "glm45",
                "dtype": "bfloat16",
                "kv_cache_dtype": "auto",
                "disable_thinking": True,
                "reasoning_effort": None,
                "tau2_concurrency": 64,
                "context_length": 65536,
                "port": 31005,
            },
            "gpt-oss-20b": {
                "model_path": _resolve_model_dir(
                    "gpt-oss-20b", SHARED_HF_HUB / "models--openai--gpt-oss-20b"
                ),
                "served_name": "openai/gpt-oss-20b",
                "nb_alias": "user_gpt_oss_20b",
                "tool_parser": "gpt-oss",
                "reasoning_parser": "gpt-oss",
                "dtype": "auto",
                "kv_cache_dtype": "auto",
                "disable_thinking": False,
                "reasoning_effort": "low",
                "tau2_concurrency": 48,
                "context_length": 65536,
                "port": 31006,
            },
            "qwen3-4b": {
                "model_path": ev.LOCAL_3_4B_MODEL_PATH,
                "served_name": ev.LOCAL_3_4B_MODEL,
                "nb_alias": ev.NB_USER_ALIASES["qwen3-4b"],
                "tool_parser": "qwen",
                "reasoning_parser": None,
                "dtype": "bfloat16",
                "kv_cache_dtype": "auto",
                "disable_thinking": False,
                "reasoning_effort": None,
                "tau2_concurrency": 64,
                "context_length": 65536,
                "port": 31007,
            },
            "qwen35-4b": {
                "model_path": ev.LOCAL_35_4B_MODEL_PATH,
                "served_name": ev.LOCAL_35_4B_MODEL,
                "nb_alias": ev.NB_USER_ALIASES["qwen35-4b"],
                "tool_parser": "qwen3_coder",
                "reasoning_parser": "qwen3",
                "dtype": "bfloat16",
                "kv_cache_dtype": "auto",
                "disable_thinking": True,
                "reasoning_effort": None,
                "tau2_concurrency": 64,
                "context_length": 65536,
                "port": 31008,
            },
            "qwen38-27b": {
                "model_path": ev.QWEN38_MODEL_PATH,
                "served_name": ev.LOCAL_27B_MODEL,
                "nb_alias": ev.NB_USER_ALIASES["qwen38-27b"],
                "tool_parser": "qwen3_coder",
                "reasoning_parser": "qwen3",
                "quantization": "fp8",
                "dtype": "bfloat16",
                "kv_cache_dtype": "fp8_e4m3",
                "use_nextn": True,
                "disable_thinking": True,
                "reasoning_effort": None,
                "tau2_concurrency": 48,
                "context_length": 65536,
                "port": 31009,
            },
        }
    )
    return specs


_SERIAL_1GPU_USER_PLANS: dict[str, dict] = {
    "ministral-3-3b": {
        "user_mem": 0.20,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.46,
        "judge_bs": 16,
        "judge_ctx": 32768,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "gemma-4-e4b": {
        "user_mem": 0.26,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.42,
        "judge_bs": 16,
        "judge_ctx": 32768,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "glm-4.7-flash": {
        "user_mem": 0.47,
        "user_bs": 24,
        "user_ctx": 32768,
        "judge_mem": 0.30,
        "judge_bs": 8,
        "judge_ctx": 16384,
        "policy_mem": 0.15,
        "policy_bs": 32,
    },
    "gemma-4-12b": {
        "user_mem": 0.30,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.38,
        "judge_bs": 12,
        "judge_ctx": 32768,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "glm-4.6v-flash": {
        "user_mem": 0.28,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.40,
        "judge_bs": 12,
        "judge_ctx": 32768,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "gpt-oss-20b": {
        "user_mem": 0.28,
        "user_bs": 32,
        "user_ctx": 32768,
        "judge_mem": 0.40,
        "judge_bs": 12,
        "judge_ctx": 32768,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "qwen3-4b": {
        "user_mem": 0.22,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.44,
        "judge_bs": 16,
        "judge_ctx": 32768,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "qwen35-4b": {
        "user_mem": 0.22,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.44,
        "judge_bs": 16,
        "judge_ctx": 32768,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "qwen38-27b": {
        "user_mem": 0.36,
        "user_bs": 24,
        "user_ctx": 32768,
        "judge_mem": 0.34,
        "judge_bs": 12,
        "judge_ctx": 32768,
        "policy_mem": 0.20,
        "policy_bs": 48,
    },
}


_SERIAL_1GPU_EXTERNAL_JUDGE_PLANS: dict[str, dict] = {
    "ministral-3-3b": {
        "user_mem": 0.28,
        "user_bs": 64,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.58,
        "policy_bs": 96,
    },
    "gemma-4-e4b": {
        "user_mem": 0.36,
        "user_bs": 64,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.50,
        "policy_bs": 96,
    },
    "glm-4.7-flash": {
        "user_mem": 0.56,
        "user_bs": 32,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.34,
        "policy_bs": 64,
    },
    "gemma-4-12b": {
        "user_mem": 0.40,
        "user_bs": 64,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.48,
        "policy_bs": 96,
    },
    "glm-4.6v-flash": {
        "user_mem": 0.38,
        "user_bs": 64,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.50,
        "policy_bs": 96,
    },
    "gpt-oss-20b": {
        "user_mem": 0.36,
        "user_bs": 48,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.50,
        "policy_bs": 96,
    },
    "qwen3-4b": {
        "user_mem": 0.36,
        "user_bs": 64,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.52,
        "policy_bs": 96,
    },
    "qwen35-4b": {
        "user_mem": 0.36,
        "user_bs": 64,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.52,
        "policy_bs": 96,
    },
    "qwen38-27b": {
        "user_mem": 0.52,
        "user_bs": 32,
        "user_ctx": 65536,
        "judge_mem": 0.0,
        "judge_bs": 0,
        "judge_ctx": 0,
        "policy_mem": 0.36,
        "policy_bs": 64,
    },
}


_SERIAL_1GPU_LOCAL_8B_PLANS: dict[str, dict] = {
    "ministral-3-3b": {
        "user_mem": 0.26,
        "user_bs": 64,
        "user_ctx": 32768,
        "judge_mem": 0.22,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.40,
        "policy_bs": 64,
    },
    "gemma-4-e4b": {
        "user_mem": 0.30,
        "user_bs": 64,
        "user_ctx": 32768,
        "judge_mem": 0.22,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.36,
        "policy_bs": 64,
    },
    "glm-4.7-flash": {
        "user_mem": 0.50,
        "user_bs": 32,
        "user_ctx": 32768,
        "judge_mem": 0.18,
        "judge_bs": 16,
        "judge_ctx": 16384,
        "policy_mem": 0.22,
        "policy_bs": 48,
    },
    "gemma-4-12b": {
        "user_mem": 0.34,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.22,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.32,
        "policy_bs": 64,
    },
    "glm-4.6v-flash": {
        "user_mem": 0.32,
        "user_bs": 48,
        "user_ctx": 32768,
        "judge_mem": 0.22,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.34,
        "policy_bs": 64,
    },
    "gpt-oss-20b": {
        "user_mem": 0.32,
        "user_bs": 32,
        "user_ctx": 32768,
        "judge_mem": 0.22,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.34,
        "policy_bs": 64,
    },
    "qwen3-4b": {
        "user_mem": 0.26,
        "user_bs": 64,
        "user_ctx": 32768,
        "judge_mem": 0.22,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.40,
        "policy_bs": 64,
    },
    "qwen35-4b": {
        "user_mem": 0.26,
        "user_bs": 64,
        "user_ctx": 32768,
        "judge_mem": 0.22,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.40,
        "policy_bs": 64,
    },
    "qwen38-27b": {
        "user_mem": 0.42,
        "user_bs": 32,
        "user_ctx": 32768,
        "judge_mem": 0.20,
        "judge_bs": 24,
        "judge_ctx": 32768,
        "policy_mem": 0.26,
        "policy_bs": 48,
    },
}


def _build_2gpu_user_plans(
    judge_mode: str, user_order: tuple[str, ...]
) -> dict[str, dict]:
    """Build per-user VRAM plans when GPU 0 hosts User (+ optional local judge) and GPU 1 is dedicated to Policy."""
    plans: dict[str, dict] = {}
    for u in user_order:
        heavy = u in ("glm-4.7-flash", "qwen38-27b")
        if judge_mode == "external":
            plans[u] = {
                "user_mem": 0.78,
                "user_bs": 48 if heavy else 96,
                "user_ctx": 65536,
                "judge_mem": 0.0,
                "judge_bs": 0,
                "judge_ctx": 0,
                "judge_on_policy_gpu": False,
                "policy_mem": 0.80,
                "policy_bs": 96,
            }
        elif judge_mode == "local-8b":
            if u == "glm-4.7-flash":
                # Keep GLM-4.7-Flash solo on GPU 0 (78% VRAM) and pair 8B judge (16 GiB)
                # with 4B policy (8 GiB) on GPU 1 for huge KV headroom on both cards.
                plans[u] = {
                    "user_mem": 0.78,
                    "user_bs": 48,
                    "user_ctx": 65536,
                    "judge_mem": 0.26,
                    "judge_bs": 32,
                    "judge_ctx": 32768,
                    "judge_on_policy_gpu": True,
                    "policy_mem": 0.58,
                    "policy_bs": 80,
                }
            else:
                plans[u] = {
                    "user_mem": 0.56 if u == "qwen38-27b" else 0.58,
                    "user_bs": 48 if heavy else 80,
                    "user_ctx": 65536,
                    "judge_mem": 0.28,
                    "judge_bs": 32,
                    "judge_ctx": 32768,
                    "judge_on_policy_gpu": False,
                    "policy_mem": 0.80,
                    "policy_bs": 96,
                }
        elif u == "glm-4.7-flash":
            # GLM-4.7-Flash weights (~57 GiB BF16) + 27B-FP8 judge (~57 GiB) cannot
            # share one GPU with adequate KV cache; put the judge on policy_gpu
            # alongside the small 4B policy (8 GiB weights) so both GPUs have large
            # KV headroom.
            plans[u] = {
                "user_mem": 0.78,
                "user_bs": 48,
                "user_ctx": 65536,
                "judge_mem": 0.40,
                "judge_bs": 24,
                "judge_ctx": 32768,
                "judge_on_policy_gpu": True,
                "policy_mem": 0.50,
                "policy_bs": 64,
            }
        else:
            plans[u] = {
                "user_mem": 0.44 if u == "qwen38-27b" else 0.42,
                "user_bs": 32 if heavy else 64,
                "user_ctx": 65536 if not heavy else 32768,
                "judge_mem": 0.42 if u == "qwen38-27b" else 0.44,
                "judge_bs": 24,
                "judge_ctx": 65536,
                "judge_on_policy_gpu": False,
                "policy_mem": 0.80,
                "policy_bs": 96,
            }
    return plans


_USER_VRAM_WEIGHT: dict[str, tuple[float, int]] = {
    "glm-4.7-flash": (0.56, 32),
    "qwen38-27b": (0.44, 48),
    "gemma-4-12b": (0.34, 64),
    "gpt-oss-20b": (0.34, 48),
    "glm-4.6v-flash": (0.30, 64),
    "gemma-4-e4b": (0.28, 64),
    "qwen35-4b": (0.26, 64),
    "qwen3-4b": (0.24, 64),
    "ministral-3-3b": (0.24, 64),
}


def _pack_users_onto_gpus(
    user_order: tuple[str, ...],
    user_gpus: list[int],
    reserved_mem: dict[int, float] | None = None,
    max_gpu_mem: float = 0.86,
) -> dict[int, list[tuple[str, float, int]]]:
    """Greedy heaviest-first bin packing of users onto dedicated user GPUs."""
    res = dict(reserved_mem or {})
    avail: dict[int, float] = {
        g: round(max_gpu_mem - res.get(g, 0.0), 4) for g in user_gpus
    }
    buckets: dict[int, list[str]] = {g: [] for g in user_gpus}
    used: dict[int, float] = {g: 0.0 for g in user_gpus}

    # Place heaviest users first onto the GPU with the most free budget.
    ordered_by_size = sorted(
        user_order,
        key=lambda u: _USER_VRAM_WEIGHT.get(u, (0.30, 48))[0],
        reverse=True,
    )
    for u in ordered_by_size:
        w, _ = _USER_VRAM_WEIGHT.get(u, (0.30, 48))
        # Prefer an empty GPU first, otherwise the GPU with the largest remaining headroom.
        best_g = max(
            user_gpus,
            key=lambda g: (
                1 if not buckets[g] else 0,
                avail[g] - used[g],
                -len(buckets[g]),
            ),
        )
        buckets[best_g].append(u)
        used[best_g] += w

    slots: dict[int, list[tuple[str, float, int]]] = {}
    for g in user_gpus:
        items = buckets[g]
        if not items:
            continue
        cap = avail[g]
        if len(items) == 1:
            u = items[0]
            _, bs = _USER_VRAM_WEIGHT.get(u, (0.30, 64))
            slots[g] = [(u, round(min(cap, 0.82), 2), max(bs, 48))]
        else:
            raw_ws = [_USER_VRAM_WEIGHT.get(u, (0.30, 48))[0] for u in items]
            tot_w = sum(raw_ws)
            scale = cap / tot_w if tot_w > 0 else 1.0
            packed: list[tuple[str, float, int]] = []
            for u, rw in zip(items, raw_ws, strict=True):
                _, bs = _USER_VRAM_WEIGHT.get(u, (0.30, 48))
                frac = round(max(0.18, min(0.62, rw * scale)), 2)
                packed.append((u, frac, bs))
            # Clamp sum cleanly below cap so SGLang never OOMs on shared GPU.
            while sum(x[1] for x in packed) > cap + 1e-6:
                idx = max(range(len(packed)), key=lambda i: packed[i][1])
                u, frac, bs = packed[idx]
                packed[idx] = (u, round(frac - 0.02, 2), bs)
            slots[g] = packed
    return slots


def plan_eval_layout(
    judge_mode: str,
    gpus: list[int],
    user_order: tuple[str, ...] = UNSEEN_USER_ORDER,
    port_offset: int = 0,
) -> dict:
    """Plan GPU placements for 1-GPU serial, 2-GPU split, 3-GPU parallel, or 4-GPU parallel eval."""
    if judge_mode not in SUPPORTED_JUDGE_MODES:
        raise ValueError(f"Unsupported judge_mode: {judge_mode!r}")
    po = int(port_offset)
    if len(gpus) == 1:
        g0 = gpus[0]
        if judge_mode == "external":
            judge_slot = None
            plan_src = _SERIAL_1GPU_EXTERNAL_JUDGE_PLANS
        elif judge_mode == "local-8b":
            judge_slot = {
                "gpu": g0,
                "port": 31010 + po,
                "mem_fraction": 0.22,
                "max_bs": 24,
            }
            plan_src = _SERIAL_1GPU_LOCAL_8B_PLANS
        else:
            judge_slot = {
                "gpu": g0,
                "port": 31010 + po,
                "mem_fraction": 0.42,
                "max_bs": 16,
            }
            plan_src = _SERIAL_1GPU_USER_PLANS
        return {
            "gpus": [g0],
            "serial_1gpu": True,
            "serial_by_user": True,
            "user_gpu": g0,
            "policy_gpu": g0,
            "policy_port": 22020 + po,
            "judge_proxy_port": 30099 + po,
            "user_slots": {},
            "judge_slot": judge_slot,
            "serial_user_plans": {u: dict(plan_src[u]) for u in user_order},
        }
    if len(gpus) == 2:
        g0, g1 = gpus
        if judge_mode == "external":
            judge_slot = None
        elif judge_mode == "local-8b":
            judge_slot = {
                "gpu": g0,
                "port": 31010 + po,
                "mem_fraction": 0.28,
                "max_bs": 32,
            }
        else:
            judge_slot = {
                "gpu": g0,
                "port": 31010 + po,
                "mem_fraction": 0.44,
                "max_bs": 24,
            }
        return {
            "gpus": [g0, g1],
            "serial_1gpu": False,
            "serial_by_user": True,
            "user_gpu": g0,
            "policy_gpu": g1,
            "policy_port": 22020 + po,
            "judge_proxy_port": 30099 + po,
            "user_slots": {},
            "judge_slot": judge_slot,
            "serial_user_plans": _build_2gpu_user_plans(judge_mode, user_order),
        }
    if len(gpus) == 3:
        return plan_3gpu_layout(judge_mode, gpus, user_order=user_order, port_offset=po)
    if len(gpus) == 4:
        return plan_4gpu_layout(judge_mode, gpus, user_order=user_order, port_offset=po)
    if len(gpus) == 6:
        return plan_6gpu_layout(judge_mode, gpus, user_order=user_order, port_offset=po)
    raise ValueError(f"Expected 1, 2, 3, 4, or 6 GPUs, got {gpus}")


def plan_3gpu_layout(
    judge_mode: str,
    gpus: list[int],
    user_order: tuple[str, ...] = UNSEEN_USER_ORDER,
    port_offset: int = 0,
) -> dict:
    """Plan GPU placements for 3 GPUs: users + optional local judge + 1 policy GPU."""
    if len(gpus) != 3:
        raise ValueError(f"Expected 1 or 3 GPUs, got {gpus}")
    if judge_mode not in SUPPORTED_JUDGE_MODES:
        raise ValueError(f"Unsupported judge_mode: {judge_mode!r}")
    po = int(port_offset)
    g0, g1, g2 = gpus
    if user_order == UNSEEN_USER_ORDER and judge_mode == "external":
        user_slots = {
            g0: [("glm-4.7-flash", 0.72, 32)],
            g1: [("ministral-3-3b", 0.28, 64), ("gemma-4-e4b", 0.45, 64)],
        }
        judge_slot = None
    elif user_order == UNSEEN_USER_ORDER and judge_mode == "local-fp8":
        user_slots = {
            g0: [("ministral-3-3b", 0.26, 48)],
            g1: [("glm-4.7-flash", 0.60, 24), ("gemma-4-e4b", 0.25, 48)],
        }
        judge_slot = {
            "gpu": g0,
            "port": 31010 + po,
            "mem_fraction": 0.55,
            "max_bs": 24,
        }
    elif judge_mode == "external":
        user_slots = _pack_users_onto_gpus(user_order, [g0, g1], max_gpu_mem=0.84)
        judge_slot = None
    elif judge_mode == "local-8b":
        judge_slot = {
            "gpu": g0,
            "port": 31010 + po,
            "mem_fraction": 0.26,
            "max_bs": 32,
        }
        user_slots = _pack_users_onto_gpus(
            user_order, [g0, g1], reserved_mem={g0: 0.28}, max_gpu_mem=0.86
        )
    else:  # local-fp8 with non-default user_order
        judge_slot = {
            "gpu": g0,
            "port": 31010 + po,
            "mem_fraction": 0.48,
            "max_bs": 24,
        }
        user_slots = _pack_users_onto_gpus(
            user_order, [g0, g1], reserved_mem={g0: 0.50}, max_gpu_mem=0.86
        )
    return {
        "gpus": gpus,
        "serial_1gpu": False,
        "serial_by_user": False,
        "policy_gpu": g2,
        "policy_port": 22020 + po,
        "policy_mem": 0.80,
        "policy_bs": 96,
        "judge_proxy_port": 30099 + po,
        "user_slots": user_slots,
        "judge_slot": judge_slot,
    }


def card_to_sequential_sglang_fraction(
    card_frac: float, prior_card_frac_sum: float
) -> float:
    """Convert a whole-card VRAM share into SGLang 0.5.23's sequential free-VRAM fraction.

    SGLang computes `slack = pre_model_load_free_mem * (1 - mem_fraction_static)`.
    When prior co-located servers on the same GPU already occupy `prior_card_frac_sum`
    of the card, `pre_model_load_free_mem ~= (1 - prior_card_frac_sum) * total_mem`,
    so `mem_fraction_static` must be `card_frac / (1 - prior_card_frac_sum)`.
    """
    remaining = max(0.15, 1.0 - max(0.0, prior_card_frac_sum))
    return round(min(0.85, max(card_frac, card_frac / remaining)), 2)


def plan_4gpu_layout(
    judge_mode: str,
    gpus: list[int],
    user_order: tuple[str, ...] = UNSEEN_USER_ORDER,
    port_offset: int = 0,
) -> dict:
    """Plan GPU placements for 4 GPUs with multi-policy parallel slots:
    - Seen Qwen pool (<=3 users in SEEN_USER_ORDER): co-locate on 1 User GPU (g0),
      leaving 3 concurrent Policy GPUs (external judge) or 1 Judge GPU + 2 Policy GPUs.
    - Cross-family Unseen pool: pack onto 1..2 User GPUs, leaving 2 concurrent Policy
      GPUs (external judge) or 1 Judge GPU + 1 Policy GPU (local-fp8 / local-8b).
    """
    if len(gpus) != 4:
        raise ValueError(f"Expected 4 GPUs, got {gpus}")
    if judge_mode not in SUPPORTED_JUDGE_MODES:
        raise ValueError(f"Unsupported judge_mode: {judge_mode!r}")
    po = int(port_offset)
    g0, g1, g2, g3 = gpus
    is_seen_only = bool(user_order) and set(user_order) <= set(SEEN_USER_ORDER)

    if is_seen_only:
        if set(user_order) == set(SEEN_USER_ORDER):
            user_slots = {
                g0: [
                    ("qwen38-27b", 0.45, 32),
                    ("qwen35-4b", 0.22, 64),
                    ("qwen3-4b", 0.17, 64),
                ]
            }
        else:
            user_slots = _pack_users_onto_gpus(user_order, [g0], max_gpu_mem=0.86)
        if judge_mode == "external":
            judge_slot = None
            policy_gpus = [g1, g2, g3]
        elif judge_mode == "local-8b":
            judge_slot = {
                "gpu": g1,
                "port": 31010 + po,
                "mem_fraction": 0.75,
                "max_bs": 64,
            }
            policy_gpus = [g2, g3]
        else:  # local-fp8
            judge_slot = {
                "gpu": g1,
                "port": 31010 + po,
                "mem_fraction": 0.78,
                "max_bs": 48,
            }
            policy_gpus = [g2, g3]
    elif judge_mode == "external":
        n_user_gpus = 1 if len(user_order) <= 1 else 2
        user_gpus = list(gpus[:n_user_gpus])
        policy_gpus = list(gpus[n_user_gpus:])
        user_slots = _pack_users_onto_gpus(user_order, user_gpus, max_gpu_mem=0.86)
        judge_slot = None
    elif judge_mode == "local-8b":
        user_slots = _pack_users_onto_gpus(user_order, [g0, g1], max_gpu_mem=0.86)
        judge_slot = {
            "gpu": g2,
            "port": 31010 + po,
            "mem_fraction": 0.75,
            "max_bs": 64,
        }
        policy_gpus = [g3]
    else:  # local-fp8
        user_slots = _pack_users_onto_gpus(user_order, [g0, g1], max_gpu_mem=0.86)
        judge_slot = {
            "gpu": g2,
            "port": 31010 + po,
            "mem_fraction": 0.78,
            "max_bs": 48,
        }
        policy_gpus = [g3]

    policy_ports = [22020 + po + idx * 10 for idx in range(len(policy_gpus))]
    return {
        "gpus": list(gpus),
        "serial_1gpu": False,
        "serial_by_user": False,
        "policy_gpu": policy_gpus[0],
        "policy_port": policy_ports[0],
        "policy_gpus": policy_gpus,
        "policy_ports": policy_ports,
        "policy_mem": 0.82,
        "policy_bs": 128,
        "judge_proxy_port": 30099 + po,
        "user_slots": user_slots,
        "judge_slot": judge_slot,
    }


def plan_6gpu_layout(
    judge_mode: str,
    gpus: list[int],
    user_order: tuple[str, ...] = UNSEEN_USER_ORDER,
    port_offset: int = 0,
) -> dict:
    """Plan GPU placements for 6 GPUs with multi-policy parallel slots:
    - external: up to 4 dedicated User GPUs + remaining (2..5) concurrent Policy GPUs
    - local-fp8 / local-8b: 1..3 User GPUs + 1 dedicated Judge GPU + remaining (2..4) Policy GPUs
    """
    if len(gpus) != 6:
        raise ValueError(f"Expected 6 GPUs, got {gpus}")
    if judge_mode not in SUPPORTED_JUDGE_MODES:
        raise ValueError(f"Unsupported judge_mode: {judge_mode!r}")
    po = int(port_offset)
    n_users = max(1, len(user_order))
    if judge_mode == "external":
        n_user_gpus = min(n_users, 4)
        user_gpus = list(gpus[:n_user_gpus])
        policy_gpus = list(gpus[n_user_gpus:])
        user_slots = _pack_users_onto_gpus(user_order, user_gpus, max_gpu_mem=0.84)
        judge_slot = None
    else:
        if n_users == 1:
            n_user_gpus = 1
        elif n_users <= 3:
            n_user_gpus = 2
        else:
            n_user_gpus = 3
        user_gpus = list(gpus[:n_user_gpus])
        judge_gpu = gpus[n_user_gpus]
        policy_gpus = list(gpus[n_user_gpus + 1 :])
        user_slots = _pack_users_onto_gpus(user_order, user_gpus, max_gpu_mem=0.86)
        if judge_mode == "local-8b":
            judge_slot = {
                "gpu": judge_gpu,
                "port": 31010 + po,
                "mem_fraction": 0.78,
                "max_bs": 80,
            }
        else:  # local-fp8
            judge_slot = {
                "gpu": judge_gpu,
                "port": 31010 + po,
                "mem_fraction": 0.80,
                "max_bs": 64,
            }
    policy_ports = [22020 + po + idx * 10 for idx in range(len(policy_gpus))]
    return {
        "gpus": list(gpus),
        "serial_1gpu": False,
        "serial_by_user": False,
        "policy_gpu": policy_gpus[0],
        "policy_port": policy_ports[0],
        "policy_gpus": policy_gpus,
        "policy_ports": policy_ports,
        "policy_mem": 0.82,
        "policy_bs": 128,
        "judge_proxy_port": 30099 + po,
        "user_slots": user_slots,
        "judge_slot": judge_slot,
    }


def parse_user_max_tokens_map(raw: str | None) -> dict[str, int]:
    """Parse `user:tokens[,user:tokens]` (or `user=tokens`) into per-user max_tokens overrides."""
    if not raw or not raw.strip():
        return {}
    out: dict[str, int] = {}
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        sep = "=" if "=" in tok else ":"
        if sep not in tok:
            raise ValueError(
                f"Invalid --user-max-tokens-map entry {tok!r}; expected USER:TOKENS"
            )
        u, val = tok.split(sep, 1)
        u = u.strip()
        mt = int(val.strip())
        if not u or mt <= 0:
            raise ValueError(
                f"Invalid --user-max-tokens-map entry {tok!r}; tokens must be > 0"
            )
        out[u] = mt
    return out


def parse_user_out_roots(raw: str | None) -> dict[str, Path]:
    """Parse `user=path[,user=path]` into per-user output root directories."""
    if not raw or not raw.strip():
        return {}
    out: dict[str, Path] = {}
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(
                f"Invalid --user-out-roots entry {tok!r}; expected USER=PATH"
            )
        u, p = tok.split("=", 1)
        u = u.strip()
        p = p.strip()
        if not u or not p:
            raise ValueError(
                f"Invalid --user-out-roots entry {tok!r}; expected non-empty USER=PATH"
            )
        out[u] = Path(p)
    return out


def normalize_base_url(url: str) -> str:
    """Strip trailing slashes and optional /v1 suffix for Local27BLBProxy."""
    u = url.strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


def resolve_external_judge(
    judge_url: str | None,
    judge_endpoint_json: str | None,
    judge_model: str | None,
    judge_api_key_file: str | None,
) -> tuple[str, str, str]:
    """Resolve external judge (base_url, served_model_name, api_key) without logging secrets."""
    resolved_url = judge_url
    resolved_model = judge_model
    if judge_endpoint_json:
        ep = json.loads(Path(judge_endpoint_json).read_text())
        if not resolved_url:
            resolved_url = ep.get("base_url") or ep.get("url")
        if not resolved_model:
            resolved_model = ep.get("model") or ep.get("served_model_name")
    if not resolved_url:
        raise ValueError(
            "--judge-mode external requires --judge-url or --judge-endpoint-json"
        )
    if not resolved_model:
        resolved_model = "Qwen/Qwen3.8-27B-BF16"
    api_key = "EMPTY"
    if judge_api_key_file:
        kp = Path(judge_api_key_file)
        if not kp.is_file():
            raise FileNotFoundError(f"Judge API key file not found: {kp}")
        api_key = kp.read_text().strip()
    return normalize_base_url(resolved_url), resolved_model, api_key


def read_endpoint_key(key_file: str | None) -> str:
    if not key_file:
        return "EMPTY"
    p = Path(key_file)
    return p.read_text().strip() if p.is_file() else "EMPTY"


def smoke_probe_strict(
    base_url: str,
    model_name: str,
    api_key: str = "EMPTY",
    disable_thinking: bool = False,
    reasoning_effort: str | None = None,
) -> float:
    """Verify HTTP 200 chat completion has non-empty content and no leaked thinking."""
    payload: dict = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": 128 if reasoning_effort else 16,
        "temperature": 0.0,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.time()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        if resp.status != 200 or not body.get("choices"):
            raise RuntimeError(f"Probe failed on {base_url}: {body}")
        msg = body["choices"][0].get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = msg.get("reasoning_content")
        if not content:
            raise RuntimeError(f"Probe returned empty content on {model_name}: {msg}")
        if disable_thinking and reasoning:
            raise RuntimeError(
                f"Probe leaked reasoning_content with enable_thinking=false on {model_name}"
            )
        if "<think>" in content:
            raise RuntimeError(
                f"Probe leaked <think> tag into content on {model_name}: {content!r}"
            )
    return time.time() - t0


def start_user_sglang_server(
    user_name: str,
    spec: dict,
    gpu_id: int,
    mem_fraction: float,
    max_bs: int,
    log_path: Path,
    context_length: int | None = None,
) -> subprocess.Popen:
    """Launch an unseen user-simulator SGLang 0.5.23 instance on `gpu_id`."""
    env = ev.build_qwen38_env(gpu_id)
    ctx_len = int(context_length or spec["context_length"])
    cmd = [
        QWEN38_PYTHON,
        "-m",
        "sglang.launch_server",
        "--model-path",
        spec["model_path"],
        "--served-model-name",
        spec["served_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(spec["port"]),
        "--tp-size",
        "1",
        "--dp-size",
        "1",
        "--context-length",
        str(ctx_len),
        "--dtype",
        spec["dtype"],
        "--kv-cache-dtype",
        spec["kv_cache_dtype"],
        "--mem-fraction-static",
        f"{mem_fraction:.2f}",
        "--max-running-requests",
        str(max_bs),
        "--cuda-graph-max-bs-decode",
        str(max_bs),
        "--log-level",
        "warning",
    ]
    if spec.get("tool_parser"):
        cmd.extend(["--tool-call-parser", spec["tool_parser"]])
    if spec.get("reasoning_parser"):
        cmd.extend(["--reasoning-parser", spec["reasoning_parser"]])
    if spec.get("quantization"):
        cmd.extend(["--quantization", spec["quantization"]])
    if spec.get("use_nextn"):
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
    ev.register_proc(proc)
    url = f"http://127.0.0.1:{spec['port']}/v1/models"
    deadline = time.time() + 420
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            ev.unregister_proc(proc)
            raise RuntimeError(
                f"User server {user_name} on GPU {gpu_id} exited rc={proc.returncode}, see {log_path}"
            )
        try:
            with opener.open(url, timeout=2) as resp:
                if resp.status == 200:
                    lat = smoke_probe_strict(
                        f"http://127.0.0.1:{spec['port']}",
                        spec["served_name"],
                        "EMPTY",
                        spec["disable_thinking"],
                        spec.get("reasoning_effort"),
                    )
                    dt = time.time() - t0
                    ev.log(
                        f"[GPU {gpu_id}] User READY {user_name} ({spec['served_name']}, "
                        f":{spec['port']}, mem={mem_fraction:.2f}, bs={max_bs}, "
                        f"startup={dt:.1f}s, probe={lat:.2f}s)"
                    )
                    return proc
        except Exception:
            time.sleep(3)
    ev.stop_process(proc)
    lf.close()
    raise RuntimeError(
        f"User server {user_name} health timeout on GPU {gpu_id}, see {log_path}"
    )


def start_local_judge_server(
    judge_mode: str,
    gpu_id: int,
    port: int,
    log_path: Path,
    max_bs: int,
    mem_fraction: float,
    context_length: int = 32768,
    use_nextn: bool = False,
    judge_model_override: str | None = None,
    judge_path_override: str | None = None,
) -> subprocess.Popen:
    """Launch either local Qwen3.8-27B-FP8 or local Llama-3.1-8B-Instruct judge server."""
    if judge_mode == "local-fp8":
        proc, _, _ = ev.start_extra_27b_server(
            gpu_id=gpu_id,
            port=port,
            log_path=log_path,
            max_bs=max_bs,
            mem_fraction=mem_fraction,
            context_length=context_length,
            use_nextn=use_nextn,
        )
        return proc
    if judge_mode == "local-8b":
        served = judge_model_override or LOCAL_8B_JUDGE_MODEL
        model_path = resolve_local_8b_judge_path(judge_path_override)
        spec = {
            "model_path": model_path,
            "served_name": served,
            "port": port,
            "tool_parser": None,
            "reasoning_parser": None,
            "dtype": "bfloat16",
            "kv_cache_dtype": "auto",
            "disable_thinking": False,
            "reasoning_effort": None,
            "context_length": context_length,
        }
        return start_user_sglang_server(
            "local-8b-judge",
            spec,
            gpu_id,
            mem_fraction,
            max_bs,
            log_path,
            context_length=context_length,
        )
    raise ValueError(f"Cannot start local judge for judge_mode={judge_mode!r}")


def write_unseen_nb_models_yaml(
    cfg_path: Path,
    ckpt_name: str,
    policy_port: int,
    user_specs: dict[str, dict],
    judge_proxy_url: str,
    judge_model_name: str,
    user_order: tuple[str, ...] | None = None,
    judge_disable_thinking: bool = True,
) -> None:
    """Write AgentNoiseBench models.yaml mapping policy, selected users, and gpt-4o-mini."""
    u_ord = user_order or tuple(user_specs.keys())
    lines = [
        "default:",
        "  temperature: 0.0",
        "  max_input_tokens: 32768",
        "  headers:",
        '    Content-Type: "application/json"',
        "",
        "models:",
        "  - name: policy_agent",
        f"    model: {ckpt_name}",
        f"    base_url: http://127.0.0.1:{policy_port}/v1/chat/completions",
        "    max_tokens: 4096",
        "    chat_template_kwargs:",
        "      enable_thinking: false",
        "    headers:",
        '      Authorization: "Bearer EMPTY"',
        "",
    ]
    for uname in u_ord:
        sp = user_specs[uname]
        lines.extend(
            [
                f"  - name: {sp['nb_alias']}",
                f"    model: {sp['served_name']}",
                f"    base_url: http://127.0.0.1:{sp['port']}/v1/chat/completions",
                f"    max_tokens: {int(sp.get('max_tokens') or 4096)}",
            ]
        )
        if sp["disable_thinking"]:
            lines.extend(
                [
                    "    chat_template_kwargs:",
                    "      enable_thinking: false",
                ]
            )
        if sp.get("reasoning_effort"):
            lines.append(f"    reasoning_effort: {sp['reasoning_effort']}")
        lines.extend(
            [
                "    headers:",
                '      Authorization: "Bearer EMPTY"',
                "",
            ]
        )
    lines.extend(
        [
            "  - name: gpt-4o-mini",
            f"    model: {judge_model_name}",
            f"    base_url: {judge_proxy_url}/v1/chat/completions",
            "    max_tokens: 4096",
        ]
    )
    if judge_disable_thinking:
        lines.extend(
            [
                "    chat_template_kwargs:",
                "      enable_thinking: false",
            ]
        )
    lines.extend(
        [
            "    headers:",
            '      Authorization: "Bearer EMPTY"',
            "",
        ]
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(cfg_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines))


def make_pod_areal_env(gpu_id: int, port_base: int) -> dict[str, str]:
    """Build AReaL subprocess environment inside a 3-GPU pod with local EMPTY key."""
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
    cuda_home = ev.QWEN38_STACK / "toolchain-nvcc130/nvidia/cu13"
    cu13_inc = ev.QWEN38_STACK / "venv/lib/python3.12/site-packages/nvidia/cu13/include"
    env["CUDA_HOME"] = str(cuda_home)
    env["NVCC_PREPEND_FLAGS"] = (
        f"-Xcompiler -idirafter,{cu13_inc}/cccl -Xcompiler -idirafter,{cu13_inc}"
    )
    env["PATH"] = (
        f"{REPO / '.venv/bin'}:{cuda_home / 'bin'}:{D / 'bin'}:{env.get('PATH', '')}"
    )
    env["VIRTUAL_ENV"] = str(REPO / ".venv")
    env["LD_LIBRARY_PATH"] = (
        f"{ev.DRIVER_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    ).rstrip(":")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["AREAL_PORT_RANGE"] = f"{port_base}:{port_base + 199}"
    env["PYTHONPATH"] = str(REPO)
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["HF_HUB_CACHE"] = str(D / "_artifacts/sao/env/hf/hub")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TAU2_DATA_DIR"] = str(D / "datasets/tau2-data-fixed-v3/data")
    env["AREAL_ALLOW_DEFAULT_ADMIN_KEY"] = "1"
    env["TAU2_LOCAL_USER_API_KEY"] = "EMPTY"
    return env


def _adjust_serial_plan_for_policy(uplan: dict, ckpts: list[dict]) -> dict:
    """Ensure adequate policy VRAM on 1-GPU colocated stages when evaluating an 8B policy."""
    has_8b = any(
        "8b"
        in f"{c.get('name', '')} {c.get('sglang_model', '')} {c.get('tau2_model', '')}".lower()
        for c in ckpts
    )
    out = dict(uplan)
    if not has_8b:
        return out
    colocated_judge = out.get("judge_mem", 0.0) > 0 and not out.get(
        "judge_on_policy_gpu"
    )
    # 3-way 1-GPU colocation with ~56 GiB GLM-4.7-Flash + ~27 GiB FP8 Judge + 15.3 GiB 8B Policy:
    if (
        colocated_judge
        and out.get("user_mem", 0.0) >= 0.45
        and out["judge_mem"] >= 0.28
    ):
        out["user_mem"] = 0.46
        out["judge_mem"] = 0.24
        out["policy_mem"] = max(out["policy_mem"], 0.20)
        return out
    target_pol = 0.28
    if out["policy_mem"] >= target_pol:
        return out
    delta = round(target_pol - out["policy_mem"], 2)
    out["policy_mem"] = target_pol
    if colocated_judge:
        min_judge = 0.28 if out["judge_mem"] >= 0.30 else 0.18
        if out["judge_mem"] > min_judge:
            take_j = min(delta, round(out["judge_mem"] - min_judge, 2))
            out["judge_mem"] = round(out["judge_mem"] - take_j, 2)
            delta = round(delta - take_j, 2)
    if delta > 0:
        min_user = 0.46 if out["user_mem"] >= 0.46 else 0.18
        out["user_mem"] = round(max(min_user, out["user_mem"] - delta), 2)
    if not out.get("judge_on_policy_gpu"):
        max_pol = round(0.90 - out["user_mem"] - out.get("judge_mem", 0.0), 2)
        if out["policy_mem"] > max_pol:
            out["policy_mem"] = max(0.20, max_pol)
    return out


def is_tau2_done(
    tau2_out: Path,
    ckpt_name: str,
    user_name: str,
    tau2_domains: tuple[str, ...] = ev.NB_DOMAINS,
) -> bool:
    sp = tau2_out / f"{ckpt_name}__{user_name}" / "summary.json"
    if not sp.exists():
        return False
    try:
        d = json.loads(sp.read_text())
        if d.get("status") != "complete":
            return False
        bd = d.get("by_domain") or {}
        off_bd = (d.get("official") or {}).get("by_domain") or {}
        return all(dom in bd or dom in off_bd for dom in tau2_domains)
    except Exception:
        return False


def is_nb_done(
    nb_out: Path,
    ckpt_name: str,
    user_name: str,
    domain: str,
    cond_name: str,
    nb_trials: int,
) -> bool:
    p = nb_out / ckpt_name / user_name / f"{domain}_{cond_name}.json"
    if not p.exists():
        return False
    try:
        sims = json.loads(p.read_text()).get("simulations", [])
        valid = ev._valid_nb_sims(sims)
        expected = len(ev.nb_split_ids(domain)) * nb_trials
        return len(sims) >= expected and len(valid) > 0 and expected > 0
    except Exception:
        return False


def run_tau2_attached(
    ckpt: dict,
    user_name: str,
    spec: dict,
    policy_gpu: int,
    policy_port: int,
    judge_proxy_url: str,
    judge_model_name: str,
    base_config: Path,
    tau2_out: Path,
    repeats: int,
    port_base: int,
    tasks_filter: str | None = None,
    judge_disable_thinking: bool = True,
    tau2_domains: tuple[str, ...] = ev.NB_DOMAINS,
) -> bool:
    """Run scripts.tau2.evaluate attaching to the already-running policy server."""
    out_dir = tau2_out / f"{ckpt['name']}__{user_name}"
    if out_dir.exists() and not is_tau2_done(
        tau2_out, ckpt["name"], user_name, tau2_domains=tau2_domains
    ):
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    dom_csv = ",".join(tau2_domains)
    econfig_dom = tau2_domains[0] if len(tau2_domains) == 1 else "mixed"
    extra_user_args: list[str] = [
        f"domains=[{dom_csv}]",
        f"eval_domains=[{dom_csv}]",
        f"econfig.domain={econfig_dom}",
    ]
    if spec["disable_thinking"]:
        extra_user_args.append(
            "++econfig.user_llm_args.extra_body.chat_template_kwargs.enable_thinking=false"
        )
    else:
        extra_user_args.append("~econfig.user_llm_args.extra_body")
    if spec.get("reasoning_effort"):
        extra_user_args.append(
            f"++econfig.user_llm_args.reasoning_effort={spec['reasoning_effort']}"
        )
    if spec.get("max_tokens"):
        extra_user_args.append(
            f"++econfig.user_llm_args.max_tokens={int(spec['max_tokens'])}"
        )
    cmd = [
        PYTHON,
        "-m",
        "scripts.tau2.evaluate",
        "--config",
        str(base_config),
        "--model-path",
        ckpt["tau2_model"],
        "--output-root",
        str(out_dir),
        "--task-set",
        "test",
        "--repeats",
        str(repeats),
        "--temperature",
        "0.0",
        "--policy-url",
        f"http://127.0.0.1:{policy_port}",
    ]
    if tasks_filter:
        cmd.extend(["--tasks", tasks_filter])
    cmd.extend(
        [
            f"cluster.fileroot={out_dir}",
            f"cluster.name_resolve.nfs_record_root={out_dir / 'name-resolve'}",
            "experiment_name=tau2-unseen-crossfamily",
            f"trial_name={ckpt['name']}__{user_name}",
            f"evaluation_rollout.agent.tool_call_parser={ckpt['parser']}",
            f"econfig.user_llm=openai/{spec['served_name']}",
            f"econfig.user_llm_base_url=http://127.0.0.1:{spec['port']}/v1",
            f"econfig.nl_judge_llm=openai/{judge_model_name}",
            f"econfig.nl_judge_llm_base_url={judge_proxy_url}/v1",
            f"evaluation_rollout.max_concurrent_rollouts={spec['tau2_concurrency']}",
            (
                "++econfig.nl_judge_llm_args.extra_body.chat_template_kwargs.enable_thinking=false"
                if judge_disable_thinking
                else "~econfig.nl_judge_llm_args.extra_body"
            ),
            *extra_user_args,
        ]
    )
    t0 = time.time()
    ev.log(f"[τ²] START {ckpt['name']} x {user_name}")
    with open(out_dir / "runner.log", "w") as lf:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO),
            env=make_pod_areal_env(policy_gpu, port_base),
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    ok = proc.returncode == 0 and is_tau2_done(
        tau2_out, ckpt["name"], user_name, tau2_domains=tau2_domains
    )
    ev.log(
        f"[τ² ({','.join(tau2_domains)})] {'DONE' if ok else 'FAIL'} {ckpt['name']} x {user_name} "
        f"rc={proc.returncode} ({time.time() - t0:.1f}s)"
    )
    return ok


def run_nb_unseen(
    ckpt_name: str,
    user_name: str,
    spec: dict,
    user_specs: dict[str, dict],
    domain: str,
    cond: tuple[str, str, str, int],
    policy_port: int,
    judge_proxy_url: str,
    judge_model_name: str,
    nb_out: Path,
    nb_trials: int,
    nb_conc: int,
    max_steps: int,
    task_limit: int | None = None,
    judge_disable_thinking: bool = True,
) -> tuple[str, str, str, str, int, float, int]:
    cond_name, noise_cat, user_noise, max_stn = cond
    out_dir = nb_out / ckpt_name / user_name
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    save_prefix = out_dir / f"{domain}_{cond_name}"
    if save_prefix.with_suffix(".json").exists():
        save_prefix.with_suffix(".json").unlink()

    task_ids = ev.nb_split_ids(domain)
    if task_limit is not None:
        task_ids = task_ids[:task_limit]

    cfg_path = logs_dir / f"models_{domain}_{cond_name}.yaml"
    write_unseen_nb_models_yaml(
        cfg_path,
        ckpt_name,
        policy_port,
        user_specs,
        judge_proxy_url,
        judge_model_name,
        judge_disable_thinking=judge_disable_thinking,
    )
    cmd = [
        ev.NB_TAU2_BIN,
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
        spec["nb_alias"],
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
    env["TAU2_DATA_DIR"] = ev.NB_DATA_DIR
    env["TAU2_MODEL_CONFIG_PATH"] = str(cfg_path)
    env["NOISE_ENV_PATH"] = "/dev/null"
    env["API_KEY"] = "EMPTY"
    env["BASE_URL"] = f"{judge_proxy_url}/v1"
    env["MODEL"] = judge_model_name
    env["EVAL"] = judge_model_name
    env["OPENAI_API_KEY"] = "EMPTY"
    env["OPENAI_API_BASE"] = f"{judge_proxy_url}/v1"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

    t0 = time.time()
    with open(logs_dir / f"{domain}_{cond_name}.log", "w") as lf:
        proc = subprocess.run(
            cmd,
            env=env,
            input="y\n" * 200,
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
            n_valid = len(ev._valid_nb_sims(sims))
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


def write_summary(
    out_root: Path,
    tau2_out: Path,
    nb_out: Path,
    ckpts: list[dict],
    nb_trials: int,
    max_steps: int,
    user_order: tuple[str, ...] = UNSEEN_USER_ORDER,
    user_out_roots: dict[str, Path] | None = None,
    summary_json_path: Path | None = None,
    skip_tau2: bool = False,
    skip_nb: bool = False,
    nb_domains: tuple[str, ...] = ev.NB_DOMAINS,
    tau2_domains: tuple[str, ...] = ev.NB_DOMAINS,
) -> Path:
    """Write incremental Markdown (+ optional JSON) summary across τ² and AgentNoiseBench users."""

    def _u_tau2(u: str) -> Path:
        if user_out_roots and u in user_out_roots:
            return user_out_roots[u] / "tau2"
        return tau2_out

    def _u_nb(u: str) -> Path:
        if user_out_roots and u in user_out_roots:
            return user_out_roots[u] / f"noisebench-ms{max_steps}"
        return nb_out

    hdr_cols = " | ".join(f"{u} (A / R / All)" for u in user_order)
    sep_cols = " | ".join("---" for _ in user_order)
    lines = [
        f"# Unseen Cross-Family {len(user_order)}-User Evaluation Summary (max_steps={max_steps})",
        "",
        f"Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"## 1. τ²-bench Unseen {len(user_order)}-User Matrix (`mean@4`: Airline / Retail / All)",
        "",
        f"| Checkpoint | {hdr_cols} | Unseen Macro (A / R / All) |",
        f"| --- | {sep_cols} | --- |",
    ]
    ckpt_records: list[dict] = []
    all_tau2_complete = True
    for c in ckpts:
        name = c["name"]
        cells = []
        vals = {"a": [], "r": [], "all": []}
        per_user_json: dict[str, dict] = {}
        completed_u = 0
        for u in user_order:
            sp = _u_tau2(u) / f"{name}__{u}" / "summary.json"
            if sp.exists():
                try:
                    d = json.loads(sp.read_text())
                    bd = d.get("by_domain", {})
                    off = d.get("official", {})
                    off_bd = off.get("by_domain", {})
                    a = bd.get("airline", {}).get("pass1_mean")
                    if a is None:
                        a = off_bd.get("airline", {}).get("avg_reward")
                    r = bd.get("retail", {}).get("pass1_mean")
                    if r is None:
                        r = off_bd.get("retail", {}).get("avg_reward")
                    all_v = off.get("overall", {}).get("avg_reward")
                    if all_v is None:
                        all_v = off.get("pass1_mean")
                    has_req_doms = all(
                        (dom == "airline" and a is not None)
                        or (dom == "retail" and r is not None)
                        for dom in tau2_domains
                    )
                    if has_req_doms and all_v is not None:
                        is_comp = d.get("status") == "complete"
                        if is_comp:
                            completed_u += 1
                        if a is not None:
                            vals["a"].append(float(a))
                        if r is not None:
                            vals["r"].append(float(r))
                        vals["all"].append(float(all_v))
                        per_user_json[u] = {
                            "airline": round(float(a), 6) if a is not None else None,
                            "retail": round(float(r), 6) if r is not None else None,
                            "all": round(float(all_v), 6),
                            "complete": bool(is_comp),
                        }
                        tag = "" if is_comp else "*"
                        a_str = f"{float(a):.3f}" if a is not None else "-"
                        r_str = f"{float(r):.3f}" if r is not None else "-"
                        cells.append(f"{a_str} / {r_str} / {float(all_v):.3f}{tag}")
                        continue
                except Exception:
                    pass
            cells.append("-")
        nu = len(user_order)
        if completed_u < nu:
            all_tau2_complete = False
        if len(vals["all"]) == nu and nu > 0:
            ma = (sum(vals["a"]) / nu) if len(vals["a"]) == nu else None
            mr = (sum(vals["r"]) / nu) if len(vals["r"]) == nu else None
            mall = sum(vals["all"]) / nu
            ma_s = f"{ma:.3f}" if ma is not None else "-"
            mr_s = f"{mr:.3f}" if mr is not None else "-"
            macro = f"**{ma_s} / {mr_s} / {mall:.3f}**"
        else:
            ma = mr = mall = None
            macro = "-"
        lines.append(f"| `{name}` | {' | '.join(cells)} | {macro} |")
        ckpt_records.append(
            {
                "name": name,
                "completed_users": completed_u,
                "total_users": nu,
                "macro_airline": round(ma, 6) if ma is not None else None,
                "macro_retail": round(mr, 6) if mr is not None else None,
                "macro_all": round(mall, 6) if mall is not None else None,
                "per_user": per_user_json,
            }
        )

    lines.extend(
        [
            "",
            "## 1b. Unseen User Heterogeneity Profile (τ² trajectories: Turns, Asst Len Win/Loss, Failures)",
            "",
            "| Checkpoint | User | Eps | Avg Turns | Asst Tok (All / W / L) | Asst Chars (All / L:W) | Non-Stop% | Zero-Write% | Empty-Msg% | Transfer% |",
            "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in ckpts:
        name = c["name"]
        for u in user_order:
            prof = compute_tau2_heterogeneity_profile(_u_tau2(u) / f"{name}__{u}")
            if prof is None:
                continue
            tok_str = (
                f"{prof['asst_toks_mean']:.0f} / {prof['asst_toks_win']:.0f} / {prof['asst_toks_loss']:.0f}"
                if prof["asst_toks_mean"] > 0
                else "-"
            )
            ch_str = (
                f"{prof['asst_chars_mean']:.0f} / {prof['asst_chars_lw_ratio']:.2f}x"
            )
            lines.append(
                f"| `{name}` | `{u}` | {int(prof['episodes'])} | {prof['avg_turns']:.1f} | "
                f"{tok_str} | {ch_str} | {prof['non_stop_pct']:.1f}% | "
                f"{prof['zero_write_pct']:.1f}% | {prof['empty_msg_pct']:.1f}% | {prof['transfer_pct']:.1f}% |"
            )

    tool_names = [n for n, _, _, _ in ev.NB_CONDITIONS if n.startswith("tool_")]
    user_names = [n for n, _, _, _ in ev.NB_CONDITIONS if n.startswith("user_")]
    all_nb_complete = True
    for u in user_order:
        u_nb_dir = _u_nb(u)
        lines.extend(
            [
                "",
                f"## 2. AgentNoiseBench — Unseen User: `{u}` (Excl)",
                "",
                "| Checkpoint | Airline Clean | Airline Tool-5 | Airline User-6 | Retail Clean | Retail Tool-5 | Retail User-6 | IE% | Done |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in ckpts:
            name = c["name"]
            res = {}
            done = tot_sims = ie_sims = 0
            expected_nb = len(nb_domains) * len(ev.NB_CONDITIONS)
            for dom in nb_domains:
                for cond_name, _, _, _ in ev.NB_CONDITIONS:
                    p = u_nb_dir / name / u / f"{dom}_{cond_name}.json"
                    if is_nb_done(u_nb_dir, name, u, dom, cond_name, nb_trials):
                        done += 1
                        sims = json.loads(p.read_text()).get("simulations", [])
                        tot_sims += len(sims)
                        valid = ev._valid_nb_sims(sims)
                        ie_sims += len(sims) - len(valid)
                        rews = [
                            float((s.get("reward_info") or {}).get("reward") or 0.0)
                            for s in valid
                        ]
                        res[(dom, cond_name)] = sum(rews) / len(rews) if rews else 0.0
            if done < expected_nb:
                all_nb_complete = False

            def fmt(dom: str, keys: list[str]) -> str:
                if dom not in nb_domains:
                    return "-"
                vs = [res[(dom, k)] for k in keys if (dom, k) in res]
                return (
                    f"{sum(vs) / len(vs):.3f}"
                    if len(vs) == len(keys)
                    else f"{len(vs)}/{len(keys)}"
                )

            ie_str = f"{100.0 * ie_sims / tot_sims:.1f}%" if tot_sims > 0 else "-"
            lines.append(
                f"| `{name}` | {fmt('airline', ['clean'])} | {fmt('airline', tool_names)} | {fmt('airline', user_names)} | "
                f"{fmt('retail', ['clean'])} | {fmt('retail', tool_names)} | {fmt('retail', user_names)} | {ie_str} | {done}/{expected_nb} |"
            )

    md_text = "\n".join(lines) + "\n"
    out_path = out_root / "SUMMARY.md"
    out_root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md_text)
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        overall_complete = bool(
            len(ckpts) > 0
            and (skip_tau2 or all_tau2_complete)
            and (skip_nb or all_nb_complete)
        )
        payload = {
            "complete": overall_complete,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "users": list(user_order),
            "tau2_domains": list(tau2_domains),
            "nb_domains": list(nb_domains),
            "skip_tau2": bool(skip_tau2),
            "skip_nb": bool(skip_nb),
            "checkpoints": ckpt_records,
        }
        tmp_json = summary_json_path.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(payload, indent=2) + "\n")
        tmp_json.replace(summary_json_path)
        summary_json_path.with_suffix(".md").write_text(md_text)
    return out_path


def discover_arm_checkpoints(arm_run_root: Path) -> list[dict]:
    """Discover ALL saved Actor checkpoints (`default/epoch*globalstep*`) under one arm run root."""
    arm = arm_run_root.name
    prefix = ev.ARM_ALIASES.get(arm, arm)
    ckpt_dirs = sorted(
        (
            p
            for p in arm_run_root.glob("checkpoints/root/*/*/default/epoch*globalstep*")
            if p.is_dir() and (p / "config.json").exists()
        ),
        key=ev.parse_step_num,
        reverse=True,
    )
    return [
        {
            "name": f"{prefix}-step{ev.parse_step_num(cdir)}",
            "tau2_model": str(cdir),
            "sglang_model": str(cdir),
            "parser": "qwen",
            "priority": 0,
            "step_num": ev.parse_step_num(cdir),
            "checkpoint_name": cdir.name,
        }
        for cdir in ckpt_dirs
    ]


def resolve_checkpoints(
    ckpt_names: list[str], arm_run_root: Path | None = None
) -> list[dict]:
    if arm_run_root is not None:
        all_arm = discover_arm_checkpoints(arm_run_root)
        if not ckpt_names:
            return all_arm
        by_name = {c["name"]: c for c in all_arm}
        selected = []
        for name in ckpt_names:
            if name not in by_name:
                raise KeyError(f"Checkpoint {name!r} not found under {arm_run_root}")
            selected.append(by_name[name])
        return selected

    found = {c["name"]: c for c in ev.discover_checkpoints()}
    selected = []
    study_root = D / "ppo-runs/user-aware-ppo"
    for name in ckpt_names:
        if name in found:
            selected.append(found[name])
            continue
        # Fallback: resolve intermediate steps (<step100) directly from user-aware-ppo/<arm>
        if "-step" in name and study_root.is_dir():
            arm_guess, _, step_str = name.rpartition("-step")
            if step_str.isdigit():
                arm_dir = study_root / arm_guess
                if arm_dir.is_dir():
                    arm_map = {c["name"]: c for c in discover_arm_checkpoints(arm_dir)}
                    if name in arm_map:
                        selected.append(arm_map[name])
                        continue
        raise KeyError(f"Checkpoint {name!r} not found under {D / 'ppo-runs'}")
    return selected


def ensure_target_gpus_clean(target_gpus: list[int]) -> None:
    """Assert every pod GPU in `target_gpus` starts below CLEAN_VRAM_LIMIT_MIB."""
    by_idx = {r["index"]: r for r in ev.query_gpu_stats()}
    dirty = [
        (g, by_idx[g]["mem_used"])
        for g in target_gpus
        if g in by_idx and by_idx[g]["mem_used"] >= ev.CLEAN_VRAM_LIMIT_MIB
    ]
    if dirty:
        raise RuntimeError(f"Pod GPUs not clean before start: {dirty}")


def install_handlers() -> None:
    def _sig(signum: int, _frame: object) -> None:
        ev.log(f"Signal {signum}; stopping spawned processes...")
        ev.stop_all_active_procs()
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)


def main() -> None:
    install_handlers()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument(
        "--ckpts",
        default=",".join(DEFAULT_CKPTS),
        help="Comma-separated checkpoint names to evaluate (ignored if --arm-run-root is set and --ckpts is empty).",
    )
    ap.add_argument(
        "--arm-run-root",
        type=Path,
        default=None,
        help="Optional τ² arm run root; discovers ALL saved Actor checkpoints (`step20..step120`) under it.",
    )
    ap.add_argument(
        "--gpus",
        default="0,1,2",
        help="GPU indices inside pod (`0` 1G serial, `0,1` 2G split, `0,1,2` 3G parallel, `0,1,2,3` 4G parallel).",
    )
    ap.add_argument(
        "--port-offset",
        type=int,
        default=0,
        help="Port offset for multi-shard co-existence on 8-GPU pods (e.g. 0 and 4000).",
    )
    ap.add_argument(
        "--policy-hicache-gb",
        type=int,
        default=0,
        help="Optional L2 Host-RAM HiCache GB for 4B policy (default: 0 = L1 RadixCache only).",
    )
    ap.add_argument("--policy-hicache-policy", default="write_back")
    ap.add_argument(
        "--judge-mode",
        choices=SUPPORTED_JUDGE_MODES,
        default="local-fp8",
        help=(
            "external: connect to remote 27B-BF16 gateway; "
            "local-fp8: host local Qwen3.8-27B-FP8 judge; "
            "local-8b: host lightweight local meta-llama/Llama-3.1-8B-Instruct judge."
        ),
    )
    ap.add_argument("--judge-url", default=None, help="External judge gateway URL.")
    ap.add_argument(
        "--judge-endpoint-json",
        default=None,
        help="Optional JSON file containing base_url & model for external judge.",
    )
    ap.add_argument(
        "--judge-model",
        default=None,
        help="Optional served judge model name override (external or local-8b).",
    )
    ap.add_argument(
        "--judge-path",
        default=None,
        help="Optional local model path override for `--judge-mode local-8b`.",
    )
    ap.add_argument(
        "--judge-api-key-file",
        default=DEFAULT_JUDGE_API_KEY_FILE,
        help="File containing bearer token for external judge gateway.",
    )
    ap.add_argument(
        "--users",
        default=",".join(UNSEEN_USER_ORDER),
        help=(
            "Comma-separated user simulator names to evaluate "
            "(available: ministral-3-3b,gemma-4-e4b,glm-4.7-flash,gemma-4-12b,glm-4.6v-flash,gpt-oss-20b)."
        ),
    )
    ap.add_argument("--tau2-repeats", type=int, default=4)
    ap.add_argument("--tau2-tasks", default=None, help="Optional subset for smoke.")
    ap.add_argument(
        "--tau2-domains",
        default=",".join(ev.NB_DOMAINS),
        help="Comma-separated τ²-bench domains to evaluate (e.g. `retail` or `airline,retail`).",
    )
    ap.add_argument("--nb-trials", type=int, default=1)
    ap.add_argument("--nb-conc", type=int, default=12)
    ap.add_argument("--nb-parallel", type=int, default=6)
    ap.add_argument("--nb-task-limit", type=int, default=None)
    ap.add_argument(
        "--nb-domains",
        default=",".join(ev.NB_DOMAINS),
        help="Comma-separated AgentNoiseBench domains to run (e.g. `retail` or `airline,retail`).",
    )
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument(
        "--user-max-tokens",
        type=int,
        default=None,
        help="Optional per-turn max_tokens cap for user simulator LLM calls (applies to both τ² and AgentNoiseBench).",
    )
    ap.add_argument(
        "--user-max-tokens-map",
        default=None,
        help="Optional per-user max_tokens overrides (`USER:TOKENS[,USER:TOKENS]`, e.g. `glm-4.7-flash:512`).",
    )
    ap.add_argument(
        "--user-out-roots",
        default=None,
        help="Optional per-user output root overrides (`USER=PATH[,USER=PATH]`) for single-pass multi-user runs.",
    )
    ap.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional JSON path (plus sibling .md) to record self-contained run summary.",
    )
    ap.add_argument(
        "--archive-mode",
        choices=("move", "copy_only", "none"),
        default=os.environ.get("POST_EVAL_ARCHIVE_MODE", "move"),
        help="Post-eval Google Drive archive mode when --arm-run-root and --summary-json complete (default: move).",
    )
    ap.add_argument("--skip-tau2", action="store_true")
    ap.add_argument("--skip-nb", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_specs = get_all_candidate_user_specs()
    tau2_domains = tuple(x.strip() for x in args.tau2_domains.split(",") if x.strip())
    if not tau2_domains or any(d not in ev.NB_DOMAINS for d in tau2_domains):
        raise ValueError(
            f"Invalid --tau2-domains={args.tau2_domains!r}; expected subset of {ev.NB_DOMAINS}"
        )
    nb_domains = tuple(x.strip() for x in args.nb_domains.split(",") if x.strip())
    if not nb_domains or any(d not in ev.NB_DOMAINS for d in nb_domains):
        raise ValueError(
            f"Invalid --nb-domains={args.nb_domains!r}; expected subset of {ev.NB_DOMAINS}"
        )
    user_order = tuple(x.strip() for x in args.users.split(",") if x.strip())
    unknown_u = [u for u in user_order if u not in all_specs]
    if unknown_u:
        raise ValueError(
            f"Unknown users: {unknown_u}; available: {sorted(all_specs.keys())}"
        )
    user_mt_map = parse_user_max_tokens_map(args.user_max_tokens_map)
    unknown_mt = [u for u in user_mt_map if u not in all_specs]
    if unknown_mt:
        raise ValueError(
            f"Unknown users in --user-max-tokens-map: {unknown_mt}; available: {sorted(all_specs.keys())}"
        )
    user_out_roots = parse_user_out_roots(args.user_out_roots)
    unknown_roots = [u for u in user_out_roots if u not in all_specs]
    if unknown_roots:
        raise ValueError(
            f"Unknown users in --user-out-roots: {unknown_roots}; available: {sorted(all_specs.keys())}"
        )
    port_offset = int(args.port_offset or 0)
    user_specs = {}
    for u in user_order:
        sp = dict(all_specs[u])
        sp["port"] = int(sp["port"]) + port_offset
        if args.user_max_tokens is not None:
            sp["max_tokens"] = int(args.user_max_tokens)
        if u in user_mt_map:
            sp["max_tokens"] = int(user_mt_map[u])
        user_specs[u] = sp
    layout = plan_eval_layout(
        args.judge_mode, gpus, user_order=user_order, port_offset=port_offset
    )
    policy_hicache_gb = int(args.policy_hicache_gb or 0)
    ckpt_names = [x.strip() for x in args.ckpts.split(",") if x.strip()]
    if args.arm_run_root is not None and args.ckpts == ",".join(DEFAULT_CKPTS):
        ckpt_names = []

    if args.judge_mode == "external":
        ext_url, judge_model_name, ext_key = resolve_external_judge(
            args.judge_url,
            args.judge_endpoint_json,
            args.judge_model,
            args.judge_api_key_file,
        )
        judge_backend_spec = {
            "name": "external-judge",
            "url": ext_url,
            "key": ext_key,
            "weight": 32,
        }
    elif args.judge_mode == "local-8b":
        judge_model_name = args.judge_model or LOCAL_8B_JUDGE_MODEL
        judge_backend_spec = {
            "name": "local-8b-judge",
            "url": f"http://127.0.0.1:{layout['judge_slot']['port']}",
            "key": "EMPTY",
            "weight": layout["judge_slot"]["max_bs"],
        }
    else:
        judge_model_name = ev.LOCAL_27B_MODEL
        judge_backend_spec = {
            "name": "local-fp8-27b",
            "url": f"http://127.0.0.1:{layout['judge_slot']['port']}",
            "key": "EMPTY",
            "weight": layout["judge_slot"]["max_bs"],
        }
    judge_disable_thinking = judge_requires_disable_thinking(
        args.judge_mode, judge_model_name
    )

    ev.log(
        f"Plan judge_mode={args.judge_mode} model={judge_model_name} "
        f"disable_thinking={judge_disable_thinking} port_offset={port_offset} layout={layout}"
    )
    for u in user_order:
        sp = user_specs[u]
        ev.log(
            f"  User {u:15s}: served={sp['served_name']} path={sp['model_path']} "
            f"disable_thinking={sp['disable_thinking']} reasoning_effort={sp.get('reasoning_effort')}"
        )

    ckpts = resolve_checkpoints(ckpt_names, arm_run_root=args.arm_run_root)
    tau2_out = args.out_root / "tau2"
    nb_out = args.out_root / f"noisebench-ms{args.max_steps}"

    def tau2_out_for_user(u: str) -> Path:
        return (user_out_roots[u] / "tau2") if u in user_out_roots else tau2_out

    def nb_out_for_user(u: str) -> Path:
        return (
            (user_out_roots[u] / f"noisebench-ms{args.max_steps}")
            if u in user_out_roots
            else nb_out
        )

    summary_lock = threading.Lock()

    def sync_summary() -> Path:
        with summary_lock:
            return write_summary(
                args.out_root,
                tau2_out,
                nb_out,
                ckpts,
                args.nb_trials,
                args.max_steps,
                user_order=user_order,
                user_out_roots=user_out_roots or None,
                summary_json_path=args.summary_json,
                skip_tau2=args.skip_tau2,
                skip_nb=args.skip_nb,
                nb_domains=nb_domains,
                tau2_domains=tau2_domains,
            )

    for c in ckpts:
        m_t2 = [
            u
            for u in user_order
            if not is_tau2_done(
                tau2_out_for_user(u), c["name"], u, tau2_domains=tau2_domains
            )
        ]
        m_nb = [
            (u, d, cond[0])
            for u in user_order
            for d in nb_domains
            for cond in ev.NB_CONDITIONS
            if not is_nb_done(
                nb_out_for_user(u), c["name"], u, d, cond[0], args.nb_trials
            )
        ]
        ev.log(
            f"  Ckpt {c['name']:36s}: pending_tau2={len(m_t2)}/{len(user_order)} "
            f"pending_nb={len(m_nb)}/{len(user_order) * len(nb_domains) * len(ev.NB_CONDITIONS)}"
        )

    if args.dry_run:
        return

    ensure_target_gpus_clean(gpus)
    for root_dir in {args.out_root} | set(user_out_roots.values()):
        root_dir.mkdir(parents=True, exist_ok=True)
        (root_dir / "tau2").mkdir(parents=True, exist_ok=True)
        (root_dir / f"noisebench-ms{args.max_steps}").mkdir(parents=True, exist_ok=True)
    base_config = args.out_root / "eval_base_config.yaml"
    if not base_config.exists():
        shutil.copy2(ev.PREV_TAU2_ROOT / "eval_base_config.yaml", base_config)

    # Probe external judge before starting GPU user servers
    if args.judge_mode == "external":
        smoke_probe_strict(
            judge_backend_spec["url"],
            judge_model_name,
            judge_backend_spec["key"],
            disable_thinking=judge_disable_thinking,
        )

    logs_dir = args.out_root / "_server_logs"
    judge_proxy: ev.Local27BLBProxy | None = None
    try:
        judge_proxy = ev.Local27BLBProxy(
            backends=[judge_backend_spec],
            port=layout["judge_proxy_port"],
            force_disable_thinking=judge_disable_thinking,
            default_max_tokens=4096,
            default_temperature=0.0,
        )
        judge_proxy.start()

        pol_gpu = layout["policy_gpu"]
        pol_port = layout["policy_port"]
        user_gpu = layout.get("user_gpu", pol_gpu)
        is_2gpu = len(layout["gpus"]) == 2
        stage_tag = "2-GPU" if is_2gpu else "1-GPU"

        if layout.get("serial_by_user", layout["serial_1gpu"]):
            # 1-GPU serial or 2-GPU split mode: outer loop by user so User (+ optional local
            # FP8 Judge) boot once per user on `user_gpu` while 4B Policy runs on `pol_gpu`.
            for u_idx, u in enumerate(user_order):
                u_tau2_out = tau2_out_for_user(u)
                u_nb_out = nb_out_for_user(u)
                user_ckpts: list[tuple[dict, bool, list[tuple[str, str, tuple]]]] = []
                for c in ckpts:
                    need_t2 = not args.skip_tau2 and not is_tau2_done(
                        u_tau2_out, c["name"], u, tau2_domains=tau2_domains
                    )
                    need_nb = [
                        (u, dom, cond)
                        for dom in nb_domains
                        for cond in ev.NB_CONDITIONS
                        if not args.skip_nb
                        and not is_nb_done(
                            u_nb_out, c["name"], u, dom, cond[0], args.nb_trials
                        )
                    ]
                    if need_t2 or need_nb:
                        user_ckpts.append((c, need_t2, need_nb))
                if not user_ckpts:
                    ev.log(f"[{stage_tag}] SKIP user {u} (all ckpts complete)")
                    continue

                uplan = _adjust_serial_plan_for_policy(
                    layout["serial_user_plans"][u], [c for c, _, _ in user_ckpts]
                )
                ev.log(
                    f"[{stage_tag}] User stage {u} ({len(user_ckpts)} ckpts pending): "
                    f"user_gpu={user_gpu} policy_gpu={pol_gpu} "
                    f"user_mem={uplan['user_mem']} judge_mem={uplan['judge_mem']} "
                    f"policy_mem={uplan['policy_mem']} policy_hicache={policy_hicache_gb}G"
                )
                j_proc: subprocess.Popen | None = None
                u_proc: subprocess.Popen | None = None
                try:
                    if layout["judge_slot"]:
                        js = layout["judge_slot"]
                        judge_gpu = (
                            pol_gpu if uplan.get("judge_on_policy_gpu") else user_gpu
                        )
                        j_proc = start_local_judge_server(
                            judge_mode=args.judge_mode,
                            gpu_id=judge_gpu,
                            port=js["port"],
                            log_path=logs_dir
                            / f"judge_{args.judge_mode}_{u}_gpu{judge_gpu}.log",
                            max_bs=uplan["judge_bs"],
                            mem_fraction=uplan["judge_mem"],
                            context_length=uplan["judge_ctx"],
                            use_nextn=False,
                            judge_model_override=args.judge_model,
                            judge_path_override=args.judge_path,
                        )
                    u_spec_launch = dict(user_specs[u])
                    if layout["judge_slot"] is not None and not uplan.get(
                        "judge_on_policy_gpu"
                    ):
                        # Avoid NEXTN draft graph overhead when sharing GPU 0 with local FP8 judge
                        u_spec_launch["use_nextn"] = False
                    u_proc = start_user_sglang_server(
                        u,
                        u_spec_launch,
                        user_gpu,
                        uplan["user_mem"],
                        uplan["user_bs"],
                        logs_dir / f"user_{u}_gpu{user_gpu}.log",
                        context_length=uplan["user_ctx"],
                    )
                    for c_idx, (c, need_t2, need_nb) in enumerate(user_ckpts):
                        pol_proc = ev.start_sglang_server(
                            c,
                            pol_gpu,
                            pol_port,
                            logs_dir / f"policy_{c['name']}_{u}_gpu{pol_gpu}.log",
                            mem_fraction=uplan["policy_mem"],
                            max_running_requests=uplan["policy_bs"],
                            hicache_size_gb=policy_hicache_gb,
                            hicache_write_policy=args.policy_hicache_policy,
                            sglang_stack="qwen38",
                        )
                        try:
                            if need_t2:
                                u_spec = dict(user_specs[u])
                                u_spec["tau2_concurrency"] = min(
                                    u_spec["tau2_concurrency"], uplan["policy_bs"]
                                )
                                ok = run_tau2_attached(
                                    ckpt=c,
                                    user_name=u,
                                    spec=u_spec,
                                    policy_gpu=pol_gpu,
                                    policy_port=pol_port,
                                    judge_proxy_url=judge_proxy.base_url,
                                    judge_model_name=judge_model_name,
                                    base_config=base_config,
                                    tau2_out=u_tau2_out,
                                    repeats=args.tau2_repeats,
                                    port_base=24000
                                    + port_offset
                                    + (u_idx * max(len(ckpts), 4) + c_idx) * 200,
                                    tasks_filter=args.tau2_tasks,
                                    judge_disable_thinking=judge_disable_thinking,
                                    tau2_domains=tau2_domains,
                                )
                                sync_summary()
                                if not ok:
                                    raise RuntimeError(
                                        f"τ² failed for {c['name']} x {u}"
                                    )
                            if need_nb:
                                ordered = sorted(
                                    need_nb,
                                    key=lambda item: (
                                        ev.NB_DOMAIN_LPT_RANK.get(item[1], 99),
                                        ev.NB_COND_LPT_RANK.get(item[2][0], 99),
                                    ),
                                )
                                if is_2gpu:
                                    nb_par = (
                                        min(args.nb_parallel, 12)
                                        if layout["judge_slot"] is None
                                        else min(args.nb_parallel, 8)
                                    )
                                    nb_c = (
                                        min(args.nb_conc, 16)
                                        if layout["judge_slot"] is None
                                        else min(
                                            args.nb_conc,
                                            10 if u == "glm-4.7-flash" else 14,
                                        )
                                    )
                                else:
                                    nb_par = (
                                        min(args.nb_parallel, 6)
                                        if layout["judge_slot"] is None
                                        else min(args.nb_parallel, 4)
                                    )
                                    nb_c = (
                                        min(args.nb_conc, 12)
                                        if layout["judge_slot"] is None
                                        else min(
                                            args.nb_conc,
                                            8 if u == "glm-4.7-flash" else 12,
                                        )
                                    )
                                ev.log(
                                    f"[{stage_tag} NB] Running {len(ordered)} jobs for {c['name']} x {u} "
                                    f"(parallel={nb_par}, conc={nb_c})"
                                )
                                fails = 0
                                with ThreadPoolExecutor(max_workers=nb_par) as ex:
                                    futs = [
                                        ex.submit(
                                            run_nb_unseen,
                                            c["name"],
                                            u_name,
                                            user_specs[u_name],
                                            user_specs,
                                            dom,
                                            cond,
                                            pol_port,
                                            judge_proxy.base_url,
                                            judge_model_name,
                                            u_nb_out,
                                            args.nb_trials,
                                            nb_c,
                                            args.max_steps,
                                            args.nb_task_limit,
                                            judge_disable_thinking,
                                        )
                                        for u_name, dom, cond in ordered
                                    ]
                                    for done_i, fut in enumerate(as_completed(futs), 1):
                                        cname, uname, dom, cond_name, rc, dt, n_sims = (
                                            fut.result()
                                        )
                                        if rc != 0 or not is_nb_done(
                                            u_nb_out,
                                            cname,
                                            uname,
                                            dom,
                                            cond_name,
                                            args.nb_trials,
                                        ):
                                            fails += 1
                                            ev.log(
                                                f"[NB] FAIL {cname} {uname}/{dom}/{cond_name} "
                                                f"rc={rc} sims={n_sims} ({dt:.1f}s)"
                                            )
                                        if done_i % 6 == 0 or done_i == len(ordered):
                                            sync_summary()
                                if fails:
                                    raise RuntimeError(
                                        f"{fails} AgentNoiseBench runs failed for {c['name']} x {u}"
                                    )
                        finally:
                            ev.stop_process(pol_proc)
                            time.sleep(3)
                finally:
                    if u_proc is not None:
                        ev.stop_process(u_proc)
                    if j_proc is not None:
                        ev.stop_process(j_proc)
                    time.sleep(3)
        else:
            # Boot user servers (+ local judge if selected) sequentially per GPU, parallel across GPUs
            def _boot_gpu(g: int) -> None:
                prior_card_frac = 0.0
                if layout["judge_slot"] and layout["judge_slot"]["gpu"] == g:
                    js = layout["judge_slot"]
                    start_local_judge_server(
                        judge_mode=args.judge_mode,
                        gpu_id=g,
                        port=js["port"],
                        log_path=logs_dir / f"judge_{args.judge_mode}_gpu{g}.log",
                        max_bs=js["max_bs"],
                        mem_fraction=js["mem_fraction"],
                        context_length=65536
                        if args.judge_mode == "local-fp8"
                        else 32768,
                        use_nextn=(args.judge_mode == "local-fp8"),
                        judge_model_override=args.judge_model,
                        judge_path_override=args.judge_path,
                    )
                    prior_card_frac += float(js["mem_fraction"])
                for uname, card_frac, bs in layout["user_slots"].get(g, []):
                    seq_frac = card_to_sequential_sglang_fraction(
                        float(card_frac), prior_card_frac
                    )
                    start_user_sglang_server(
                        uname,
                        user_specs[uname],
                        g,
                        seq_frac,
                        bs,
                        logs_dir / f"user_{uname}_gpu{g}.log",
                    )
                    prior_card_frac += float(card_frac)

            boot_gpus = sorted(
                set(layout["user_slots"])
                | ({layout["judge_slot"]["gpu"]} if layout["judge_slot"] else set())
            )
            with ThreadPoolExecutor(max_workers=max(len(boot_gpus), 1)) as boot_ex:
                futs = [boot_ex.submit(_boot_gpu, g) for g in boot_gpus]
                for f in as_completed(futs):
                    f.result()

            pending_ckpts: list[
                tuple[dict, list[str], list[tuple[str, str, tuple]]]
            ] = []
            for c in ckpts:
                need_t2 = [
                    u
                    for u in user_order
                    if not args.skip_tau2
                    and not is_tau2_done(
                        tau2_out_for_user(u), c["name"], u, tau2_domains=tau2_domains
                    )
                ]
                need_nb = [
                    (u, dom, cond)
                    for u in user_order
                    for dom in nb_domains
                    for cond in ev.NB_CONDITIONS
                    if not args.skip_nb
                    and not is_nb_done(
                        nb_out_for_user(u),
                        c["name"],
                        u,
                        dom,
                        cond[0],
                        args.nb_trials,
                    )
                ]
                if need_t2 or need_nb:
                    pending_ckpts.append((c, need_t2, need_nb))

            policy_gpus = list(layout.get("policy_gpus") or [pol_gpu])
            policy_ports = list(layout.get("policy_ports") or [pol_port])
            policy_mem = float(layout.get("policy_mem", 0.80))
            policy_bs = int(layout.get("policy_bs", 96))
            areal_base_root = 11000 + (port_offset % 4000)

            def _order_nb_jobs(
                nb_items: list[tuple[str, str, tuple]],
            ) -> list[tuple[str, str, tuple]]:
                by_user: dict[str, list[tuple[str, str, tuple]]] = {
                    u: [] for u in user_order
                }
                for u, dom, cond in nb_items:
                    by_user[u].append((u, dom, cond))
                for lst in by_user.values():
                    lst.sort(
                        key=lambda item: (
                            ev.NB_DOMAIN_LPT_RANK.get(item[1], 99),
                            ev.NB_COND_LPT_RANK.get(item[2][0], 99),
                        )
                    )
                ordered_nb: list[tuple[str, str, tuple]] = []
                max_n = max((len(v) for v in by_user.values()), default=0)
                for i in range(max_n):
                    for u in user_order:
                        if i < len(by_user[u]):
                            ordered_nb.append(by_user[u][i])
                return ordered_nb

            if len(pending_ckpts) == 1 and len(policy_gpus) >= 2:
                # Single pending checkpoint (e.g. best == latest on Unseen-4) across K >= 2 Policy GPUs:
                # replicate the checkpoint across K Policy GPUs and parallelize across users / NB jobs.
                c, need_t2, need_nb = pending_ckpts[0]
                n_rep = min(
                    len(policy_gpus),
                    max(len(need_t2), len(policy_gpus) if need_nb else 1),
                )
                rep_gpus = policy_gpus[:n_rep]
                rep_ports = policy_ports[:n_rep]
                ev.log(
                    f"[Multi-Policy Replica x{n_rep}] Replicating {c['name']} on GPUs {rep_gpus} (ports {rep_ports})"
                )
                rep_procs: list[subprocess.Popen] = []
                try:
                    with ThreadPoolExecutor(max_workers=n_rep) as boot_pol_ex:
                        pfuts = [
                            boot_pol_ex.submit(
                                ev.start_sglang_server,
                                c,
                                rg,
                                rp,
                                logs_dir / f"policy_{c['name']}_rep{wi}_gpu{rg}.log",
                                mem_fraction=policy_mem,
                                max_running_requests=policy_bs,
                                hicache_size_gb=policy_hicache_gb,
                                hicache_write_policy=args.policy_hicache_policy,
                                sglang_stack="qwen38",
                            )
                            for wi, (rg, rp) in enumerate(
                                zip(rep_gpus, rep_ports, strict=True)
                            )
                        ]
                        for pf in pfuts:
                            rep_procs.append(pf.result())

                    if need_t2:
                        u_queue: queue.Queue[tuple[int, str]] = queue.Queue()
                        for u_i, u_name in enumerate(need_t2):
                            u_queue.put((u_i, u_name))

                        def _rep_tau2_worker(w_idx: int) -> None:
                            rg = rep_gpus[w_idx]
                            rp = rep_ports[w_idx]
                            while True:
                                try:
                                    u_i, u_name = u_queue.get_nowait()
                                except queue.Empty:
                                    return
                                ok = run_tau2_attached(
                                    ckpt=c,
                                    user_name=u_name,
                                    spec=user_specs[u_name],
                                    policy_gpu=rg,
                                    policy_port=rp,
                                    judge_proxy_url=judge_proxy.base_url,
                                    judge_model_name=judge_model_name,
                                    base_config=base_config,
                                    tau2_out=tau2_out_for_user(u_name),
                                    repeats=args.tau2_repeats,
                                    port_base=areal_base_root
                                    + w_idx * 1600
                                    + u_i * 200,
                                    tasks_filter=args.tau2_tasks,
                                    judge_disable_thinking=judge_disable_thinking,
                                    tau2_domains=tau2_domains,
                                )
                                sync_summary()
                                if not ok:
                                    raise RuntimeError(
                                        f"τ² failed for {c['name']} x {u_name}"
                                    )

                        with ThreadPoolExecutor(max_workers=n_rep) as t2_ex:
                            tfuts = [
                                t2_ex.submit(_rep_tau2_worker, wi)
                                for wi in range(n_rep)
                            ]
                            for tf in as_completed(tfuts):
                                tf.result()

                    if need_nb:
                        ordered = _order_nb_jobs(need_nb)
                        ev.log(
                            f"[NB x{n_rep} Replicas] Running {len(ordered)} jobs for {c['name']} "
                            f"(parallel={args.nb_parallel}, conc={args.nb_conc})"
                        )
                        fails = 0
                        with ThreadPoolExecutor(max_workers=args.nb_parallel) as ex:
                            futs = [
                                ex.submit(
                                    run_nb_unseen,
                                    c["name"],
                                    u,
                                    user_specs[u],
                                    user_specs,
                                    dom,
                                    cond,
                                    rep_ports[job_i % n_rep],
                                    judge_proxy.base_url,
                                    judge_model_name,
                                    nb_out_for_user(u),
                                    args.nb_trials,
                                    args.nb_conc,
                                    args.max_steps,
                                    args.nb_task_limit,
                                    judge_disable_thinking,
                                )
                                for job_i, (u, dom, cond) in enumerate(ordered)
                            ]
                            for done_i, fut in enumerate(as_completed(futs), 1):
                                cname, u, dom, cond_name, rc, dt, n_sims = fut.result()
                                if rc != 0 or not is_nb_done(
                                    nb_out_for_user(u),
                                    cname,
                                    u,
                                    dom,
                                    cond_name,
                                    args.nb_trials,
                                ):
                                    fails += 1
                                    ev.log(
                                        f"[NB] FAIL {cname} {u}/{dom}/{cond_name} rc={rc} sims={n_sims} ({dt:.1f}s)"
                                    )
                                if done_i % 6 == 0 or done_i == len(ordered):
                                    sync_summary()
                        if fails:
                            raise RuntimeError(
                                f"{fails} AgentNoiseBench runs failed for {c['name']}"
                            )
                finally:
                    for rp_proc in rep_procs:
                        ev.stop_process(rp_proc)
                    time.sleep(3)
            elif len(pending_ckpts) >= 1:
                num_workers = min(len(policy_gpus), len(pending_ckpts))
                ckpt_queue: queue.Queue[
                    tuple[int, dict, list[str], list[tuple[str, str, tuple]]]
                ] = queue.Queue()
                for c_idx, (c, need_t2, need_nb) in enumerate(pending_ckpts):
                    ckpt_queue.put((c_idx, c, need_t2, need_nb))
                nb_par_per_worker = max(1, args.nb_parallel // num_workers)

                def _ckpt_policy_worker(w_idx: int) -> None:
                    my_gpu = policy_gpus[w_idx]
                    my_port = policy_ports[w_idx]
                    while True:
                        try:
                            _c_idx, c, need_t2, need_nb = ckpt_queue.get_nowait()
                        except queue.Empty:
                            return
                        pol_proc = ev.start_sglang_server(
                            c,
                            my_gpu,
                            my_port,
                            logs_dir / f"policy_{c['name']}_gpu{my_gpu}.log",
                            mem_fraction=policy_mem,
                            max_running_requests=policy_bs,
                            hicache_size_gb=policy_hicache_gb,
                            hicache_write_policy=args.policy_hicache_policy,
                            sglang_stack="qwen38",
                        )
                        try:
                            if need_t2:
                                # Stagger starting user across concurrent workers so all User GPUs stay saturated
                                shift = w_idx % len(need_t2)
                                staggered_t2 = need_t2[shift:] + need_t2[:shift]
                                for idx, u in enumerate(staggered_t2):
                                    ok = run_tau2_attached(
                                        ckpt=c,
                                        user_name=u,
                                        spec=user_specs[u],
                                        policy_gpu=my_gpu,
                                        policy_port=my_port,
                                        judge_proxy_url=judge_proxy.base_url,
                                        judge_model_name=judge_model_name,
                                        base_config=base_config,
                                        tau2_out=tau2_out_for_user(u),
                                        repeats=args.tau2_repeats,
                                        port_base=areal_base_root
                                        + w_idx * 1600
                                        + idx * 200,
                                        tasks_filter=args.tau2_tasks,
                                        judge_disable_thinking=judge_disable_thinking,
                                        tau2_domains=tau2_domains,
                                    )
                                    sync_summary()
                                    if not ok:
                                        raise RuntimeError(
                                            f"τ² failed for {c['name']} x {u}"
                                        )

                            if need_nb:
                                ordered = _order_nb_jobs(need_nb)
                                ev.log(
                                    f"[NB GPU {my_gpu}] Running {len(ordered)} jobs for {c['name']} "
                                    f"(parallel={nb_par_per_worker}, conc={args.nb_conc})"
                                )
                                fails = 0
                                with ThreadPoolExecutor(
                                    max_workers=nb_par_per_worker
                                ) as ex:
                                    futs = [
                                        ex.submit(
                                            run_nb_unseen,
                                            c["name"],
                                            u,
                                            user_specs[u],
                                            user_specs,
                                            dom,
                                            cond,
                                            my_port,
                                            judge_proxy.base_url,
                                            judge_model_name,
                                            nb_out_for_user(u),
                                            args.nb_trials,
                                            args.nb_conc,
                                            args.max_steps,
                                            args.nb_task_limit,
                                            judge_disable_thinking,
                                        )
                                        for u, dom, cond in ordered
                                    ]
                                    for done_i, fut in enumerate(as_completed(futs), 1):
                                        (
                                            cname,
                                            u,
                                            dom,
                                            cond_name,
                                            rc,
                                            dt,
                                            n_sims,
                                        ) = fut.result()
                                        if rc != 0 or not is_nb_done(
                                            nb_out_for_user(u),
                                            cname,
                                            u,
                                            dom,
                                            cond_name,
                                            args.nb_trials,
                                        ):
                                            fails += 1
                                            ev.log(
                                                f"[NB] FAIL {cname} {u}/{dom}/{cond_name} rc={rc} sims={n_sims} ({dt:.1f}s)"
                                            )
                                        if done_i % 6 == 0 or done_i == len(ordered):
                                            sync_summary()
                                if fails:
                                    raise RuntimeError(
                                        f"{fails} AgentNoiseBench runs failed for {c['name']}"
                                    )
                        finally:
                            ev.stop_process(pol_proc)
                            time.sleep(3)

                if num_workers == 1:
                    _ckpt_policy_worker(0)
                else:
                    ev.log(
                        f"[Multi-Policy Pool x{num_workers}] Evaluating {len(pending_ckpts)} ckpts across Policy GPUs {policy_gpus[:num_workers]}"
                    )
                    with ThreadPoolExecutor(max_workers=num_workers) as ckpt_ex:
                        cfuts = [
                            ckpt_ex.submit(_ckpt_policy_worker, wi)
                            for wi in range(num_workers)
                        ]
                        for cf in as_completed(cfuts):
                            cf.result()

        sp = sync_summary()
        ev.log(f"ALL DONE. Summary written to {sp}")
        if (
            not args.dry_run
            and args.arm_run_root is not None
            and args.summary_json is not None
            and not args.skip_tau2
            and args.archive_mode != "none"
        ):
            arm_root = args.arm_run_root.resolve()
            if arm_root.name.startswith(("warmup-", "mixed-warmup-")):
                ev.log(
                    f"[Archive] SKIP post-eval archive for warmup arm: {arm_root.name}"
                )
            else:
                try:
                    summary_payload = json.loads(
                        args.summary_json.read_text(encoding="utf-8")
                    )
                except Exception as exc:
                    summary_payload = {}
                    ev.log(f"[Archive] WARN failed reading {args.summary_json}: {exc}")
                if summary_payload.get("complete") is True:
                    sweeper = REPO / "scripts/ailab/checkpoint_stage_sweeper.sh"
                    action = (
                        "finalize-move" if args.archive_mode == "move" else "finalize"
                    )
                    if sweeper.is_file():
                        res = subprocess.run(
                            ["bash", str(sweeper), action, str(arm_root)],
                            env={**os.environ, "REQUIRE_EVAL_EVIDENCE": "0"},
                            check=False,
                        )
                        if res.returncode == 0:
                            ev.log(
                                f"[Archive] Queued post-eval archive ({args.archive_mode} -> {action}) for {arm_root}"
                            )
                        else:
                            ev.log(
                                f"[Archive] WARN sweeper {action} exited rc={res.returncode} for {arm_root}"
                            )
    finally:
        if judge_proxy is not None:
            judge_proxy.stop()
        ev.stop_all_active_procs()


if __name__ == "__main__":
    main()
