#!/usr/bin/env python3
"""Offline ColBench-Backend (SWEET-RL) evaluator for pre-training & RL actors.

Evaluates 1,000 test tasks (n=1, T=0.0, max_steps=10) from
`/root/phai-data/lgx/datasets/colbench/backend_tasks/test.jsonl` using CPU
subprocess-isolated Python unit-test grading (ZERO Judge GPU required).

GPU requirements:
  - 3 GPUs (self-contained parallel):
      GPU 0: Strong user (GLM-4.7-Flash or Qwen3.8-27B-FP8)
      GPU 1: Weak + Mid users co-located
      GPU 2: Actor model (default: base-sft-step0 / Qwen3-4B-Instruct-2507)
  - 2 GPUs (when `--external-strong-url` points to a running gateway):
      GPU 0: Weak + Mid users co-located
      GPU 1: Actor model
  - 1 GPU (serial per-user mode for single-card H200 slots):
      GPU 0: Actor model (mem=0.26, L1 RadixCache ON) + 1 user simulator at a time
             (mem=0.30..0.62, swapped serially; Qwen strong user is local FP8)
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from examples.colbench.env import (
    AGENT_LEGACY_PROMPT,
    AGENT_SYSTEM_PROMPT,
    HUMAN_RESPONSE_CHAR_LIMIT,
    HUMAN_SIMULATOR_PROMPT,
    VALID_PROMPT_FORMATS,
    apply_answer_format_gate,
    build_agent_messages,
    build_user_simulator_messages,
    check_scoring_protocol,
    extract_explicit_answer_tag,
    extract_python_code,
    format_dialogue_history,
    grade_python_solution,
    parse_agent_reply,
)
from scripts.benchmark.eval import eval_unified_matrix as ev
from scripts.benchmark.eval import eval_unseen_crossfamily as uc

D = ev.D
DEFAULT_DATASET = D / "datasets/colbench/backend_tasks/test.jsonl"
DEFAULT_OUT_ROOT = D / "eval-runs/20261211-colbench-backend"
AGENT_PROMPT = AGENT_LEGACY_PROMPT
UNSEEN4_USER_ORDER = (
    "ministral-3-3b",
    "gemma-4-e4b",
    "glm-4.7-flash",
    "gemma-4-12b",
)
UNSEEN5_USER_ORDER = (
    "ministral-3-3b",
    "gemma-4-e4b",
    "glm-4.7-flash",
    "glm-4.6v-flash",
    "gemma-4-12b",
)
UNSEEN7_USER_ORDER = (
    "qwen3-4b",
    "qwen35-4b",
    *UNSEEN5_USER_ORDER,
)
__all__ = [
    "AGENT_LEGACY_PROMPT",
    "AGENT_PROMPT",
    "AGENT_SYSTEM_PROMPT",
    "HUMAN_RESPONSE_CHAR_LIMIT",
    "HUMAN_SIMULATOR_PROMPT",
    "UNSEEN4_USER_ORDER",
    "UNSEEN5_USER_ORDER",
    "UNSEEN7_USER_ORDER",
    "VALID_PROMPT_FORMATS",
    "build_agent_messages",
    "deduplicate_checkpoints",
    "extract_python_code",
    "format_dialogue_history",
    "grade_python_solution",
    "plan_colbench_layout",
    "resolve_colbench_checkpoints",
    "run_single_episode",
    "summarize_records",
    "write_summary",
]


def get_user_pool_specs(pool_name: str) -> tuple[tuple[str, ...], dict[str, dict]]:
    """Return ordered user names and SGLang 0.5.23 specs for ColBench user pools."""
    if pool_name == "unseen":
        return uc.UNSEEN_USER_ORDER, uc.get_unseen_user_specs()
    if pool_name == "unseen4":
        all_sp = uc.get_all_candidate_user_specs()
        merged4: dict[str, dict] = {}
        for idx, uname in enumerate(UNSEEN4_USER_ORDER):
            sp = dict(all_sp[uname])
            sp["port"] = 31021 + idx
            merged4[uname] = sp
        return UNSEEN4_USER_ORDER, merged4
    if pool_name == "unseen5":
        all_sp = uc.get_all_candidate_user_specs()
        merged: dict[str, dict] = {}
        for idx, uname in enumerate(UNSEEN5_USER_ORDER):
            sp = dict(all_sp[uname])
            sp["port"] = 31021 + idx
            merged[uname] = sp
        return UNSEEN5_USER_ORDER, merged
    if pool_name == "unseen7":
        _, q_sp = get_user_pool_specs("qwen")
        _, u_sp = get_user_pool_specs("unseen5")
        merged7: dict[str, dict] = {}
        for idx, uname in enumerate(UNSEEN7_USER_ORDER):
            src = q_sp[uname] if uname in q_sp else u_sp[uname]
            sp = dict(src)
            sp["port"] = 31021 + idx
            merged7[uname] = sp
        return UNSEEN7_USER_ORDER, merged7
    if pool_name == "qwen":
        order = ("qwen3-4b", "qwen35-4b", "qwen38-27b")
        specs = {
            "qwen3-4b": {
                "model_path": ev.LOCAL_3_4B_MODEL_PATH,
                "served_name": ev.LOCAL_3_4B_MODEL,
                "tool_parser": "qwen",
                "reasoning_parser": None,
                "dtype": "bfloat16",
                "kv_cache_dtype": "auto",
                "disable_thinking": False,
                "context_length": 65536,
                "port": 31001,
            },
            "qwen35-4b": {
                "model_path": ev.LOCAL_35_4B_MODEL_PATH,
                "served_name": ev.LOCAL_35_4B_MODEL,
                "tool_parser": "qwen3_coder",
                "reasoning_parser": "qwen3",
                "dtype": "bfloat16",
                "kv_cache_dtype": "auto",
                "disable_thinking": True,
                "context_length": 65536,
                "port": 31002,
            },
            "qwen38-27b": {
                "model_path": ev.QWEN38_MODEL_PATH,
                "served_name": ev.LOCAL_27B_MODEL,
                "tool_parser": "qwen3_coder",
                "reasoning_parser": "qwen3",
                "dtype": "bfloat16",
                "kv_cache_dtype": "fp8_e4m3",
                "quantization": "fp8",
                "use_nextn": True,
                "disable_thinking": True,
                "context_length": 65536,
                "port": 31003,
            },
        }
        return order, specs
    if pool_name == "extra3":
        all_sp = uc.get_all_candidate_user_specs()
        return uc.EXTRA3_USER_ORDER, {u: all_sp[u] for u in uc.EXTRA3_USER_ORDER}
    if pool_name == "all_clean":
        u_ord, u_sp = get_user_pool_specs("unseen5")
        q_ord, q_sp = get_user_pool_specs("qwen")
        merged = dict(u_sp)
        for idx, name in enumerate(q_ord):
            sp = dict(q_sp[name])
            sp["port"] = 31031 + idx
            merged[name] = sp
        return (*u_ord, *q_ord), merged
    if pool_name == "all":
        u_ord, u_sp = get_user_pool_specs("unseen")
        q_ord, q_sp = get_user_pool_specs("qwen")
        merged = dict(u_sp)
        for idx, name in enumerate(q_ord):
            sp = dict(q_sp[name])
            sp["port"] = 31011 + idx
            merged[name] = sp
        return (*u_ord, *q_ord), merged
    raise ValueError(f"Unsupported user pool: {pool_name!r}")


_SERIAL_1GPU_USER_BUDGETS: dict[str, tuple[float, int]] = {
    "ministral-3-3b": (0.40, 96),
    "gemma-4-e4b": (0.48, 96),
    "glm-4.7-flash": (0.62, 48),
    "gemma-4-12b": (0.48, 64),
    "glm-4.6v-flash": (0.44, 64),
    "gpt-oss-20b": (0.44, 48),
    "qwen3-4b": (0.48, 96),
    "qwen35-4b": (0.50, 96),
    "qwen38-27b": (0.62, 48),
}


def _is_8b_policy_ckpt(ckpt: dict) -> bool:
    hay = f"{ckpt.get('name', '')} {ckpt.get('sglang_model', '')} {ckpt.get('tau2_model', '')}".lower()
    return "8b" in hay


def plan_colbench_layout(
    pool_name: str,
    gpus: list[int],
    external_strong_url: str | None = None,
    *,
    is_8b_policy: bool = False,
) -> dict:
    """Plan GPU layout: 1-GPU serial, 2-GPU (with external strong), or 3/4-GPU self-contained waves."""
    order, _ = get_user_pool_specs(pool_name)
    if len(gpus) == 1:
        if external_strong_url:
            raise ValueError(
                "1-GPU serial mode is self-contained; omit --external-strong-url"
            )
        g0 = gpus[0]
        pol_frac = 0.32 if is_8b_policy else 0.26
        max_user_frac = round(0.88 - pol_frac, 2)
        serial_budgets: dict[str, tuple[float, int]] = {}
        for u in order:
            uf, ubs = _SERIAL_1GPU_USER_BUDGETS.get(u, (0.50, 48))
            serial_budgets[u] = (min(uf, max_user_frac), ubs)
        return {
            "gpus": [g0],
            "serial_1gpu": True,
            "policy_gpu": g0,
            "policy_port": 22020,
            "policy_mem_fraction": pol_frac,
            "policy_max_bs": 96 if is_8b_policy else 128,
            "user_slots": {},
            "user_waves": [],
            "serial_user_budgets": serial_budgets,
            "external_strong_user": None,
        }
    if len(order) == 3:
        weak_u, mid_u, strong_u = order
        if external_strong_url:
            if len(gpus) < 2:
                raise ValueError(f"External-strong mode needs >=2 GPUs, got {gpus}")
            g_small, g_pol = gpus[0], gpus[1]
            slots = {g_small: [(weak_u, 0.32, 64), (mid_u, 0.45, 64)]}
            return {
                "gpus": gpus[:2],
                "serial_1gpu": False,
                "policy_gpu": g_pol,
                "policy_port": 22020,
                "policy_mem_fraction": 0.80,
                "policy_max_bs": 128,
                "user_slots": slots,
                "user_waves": [slots],
                "serial_user_budgets": {},
                "external_strong_user": strong_u,
            }
        if len(gpus) < 3:
            raise ValueError(
                f"Self-contained multi-GPU mode needs 1 or >=3 GPUs, got {gpus}"
            )
        if len(gpus) >= 4:
            # 3 dedicated User GPUs + 1 dedicated Policy GPU
            g0, g1, g2, g_pol = gpus[0], gpus[1], gpus[2], gpus[3]
            slots = {
                g0: [(strong_u, 0.80, 96)],
                g1: [(mid_u, 0.80, 128)],
                g2: [(weak_u, 0.80, 128)],
            }
            return {
                "gpus": gpus[:4],
                "serial_1gpu": False,
                "policy_gpu": g_pol,
                "policy_port": 22020,
                "policy_mem_fraction": 0.82,
                "policy_max_bs": 192,
                "user_slots": slots,
                "user_waves": [slots],
                "serial_user_budgets": {},
                "external_strong_user": None,
            }
        g_strong, g_small, g_pol = gpus[0], gpus[1], gpus[2]
        slots = {
            g_strong: [(strong_u, 0.75, 48)],
            g_small: [(weak_u, 0.32, 64), (mid_u, 0.45, 64)],
        }
        return {
            "gpus": gpus[:3],
            "serial_1gpu": False,
            "policy_gpu": g_pol,
            "policy_port": 22020,
            "policy_mem_fraction": 0.80,
            "policy_max_bs": 128,
            "user_slots": slots,
            "user_waves": [slots],
            "serial_user_budgets": {},
            "external_strong_user": None,
        }

    # Multi-user pools (>3 users: unseen5, unseen7, all, all_clean) on >=3 GPUs:
    # reserve the last GPU exclusively for Policy and pack users onto user_gpus in 1-2 waves.
    if external_strong_url:
        raise ValueError(
            f"--external-strong-url is not supported with --user-pool {pool_name}"
        )
    if len(gpus) < 3:
        raise ValueError(
            f"Self-contained multi-GPU mode for --user-pool {pool_name} needs 1 or >=3 GPUs, got {gpus}"
        )
    used_gpus = gpus[:4] if len(gpus) >= 4 else gpus[:3]
    user_gpus = used_gpus[:-1]
    g_pol = used_gpus[-1]
    seen_set = {"qwen3-4b", "qwen35-4b", "qwen38-27b"}
    seen_part = tuple(u for u in order if u in seen_set)
    unseen_part = tuple(u for u in order if u not in seen_set)
    groups: list[tuple[str, ...]] = []
    if seen_part and unseen_part:
        groups = [seen_part, unseen_part]
    else:
        groups = [order]
    max_per_wave = 5 if len(user_gpus) >= 3 else 3
    waves: list[dict[int, list[tuple[str, float, int]]]] = []
    for grp in groups:
        for start in range(0, len(grp), max_per_wave):
            chunk = grp[start : start + max_per_wave]
            waves.append(uc._pack_users_onto_gpus(chunk, user_gpus, max_gpu_mem=0.84))
    return {
        "gpus": used_gpus,
        "serial_1gpu": False,
        "policy_gpu": g_pol,
        "policy_port": 22020,
        "policy_mem_fraction": 0.82 if len(used_gpus) >= 4 else 0.80,
        "policy_max_bs": 192 if len(used_gpus) >= 4 else 128,
        "user_slots": waves[0] if waves else {},
        "user_waves": waves,
        "serial_user_budgets": {},
        "external_strong_user": None,
    }


def _chat_complete(
    base_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    api_key: str = "EMPTY",
    max_tokens: int = 2048,
    temperature: float = 0.0,
    disable_thinking: bool = False,
    reasoning_effort: str | None = None,
    timeout_s: float = 120.0,
) -> tuple[str, int, int]:
    """Call OpenAI-compatible /v1/chat/completions, returning (content, prompt_toks, comp_toks)."""
    payload: dict = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    data = json.dumps(payload).encode("utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_exc: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                msg = (body.get("choices") or [{}])[0].get("message") or {}
                content = msg.get("content") or ""
                usage = body.get("usage") or {}
                return (
                    str(content),
                    int(usage.get("prompt_tokens") or 0),
                    int(usage.get("completion_tokens") or 0),
                )
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Chat completion failed on {base_url}: {last_exc}")


def _find_best_ckpt_name(arm_dir: Path, metric: str = "eval/reward_mean") -> str | None:
    """Resolve the best checkpoint folder name from online-eval or async-eval JSONs."""
    best_score: float | None = None
    best_step = -1
    best_name: str | None = None
    for sub in ("evidence/online-eval", "evidence/async-eval"):
        ev_dir = arm_dir / sub
        if not ev_dir.is_dir():
            continue
        for jf in sorted(ev_dir.glob("*.json")):
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("status") != "completed":
                continue
            val = (rec.get("metrics") or {}).get(metric)
            if not isinstance(val, int | float) or isinstance(val, bool):
                continue
            cname = str(rec.get("checkpoint_name") or "").strip()
            if not cname:
                cpath = str(rec.get("checkpoint_path") or "").rstrip("/")
                cname = Path(cpath).name if cpath else ""
            if not cname:
                continue
            step_num = int(rec.get("step_num") or rec.get("version") or 0)
            score = float(val)
            if (
                best_score is None
                or score > best_score
                or (score == best_score and step_num > best_step)
            ):
                best_score = score
                best_step = step_num
                best_name = cname
    return best_name


def resolve_colbench_checkpoints(
    ckpt_specs: list[str],
    *,
    ppo_runs_root: Path | None = None,
    auto_restore_gdrive: bool = False,
) -> list[dict]:
    """Resolve ColBench/τ² checkpoint names, `<arm>-latest`/`-best`, or `name=/abs/path`."""
    runs_root = ppo_runs_root or (D / "ppo-runs")
    discovered: dict[str, dict] = {
        "base-sft-step0": {
            "name": "base-sft-step0",
            "tau2_model": ev.BASE_MODEL_SPEC,
            "sglang_model": ev.BASE_MODEL_SNAPSHOT,
            "parser": "qwen",
            "priority": 0,
        },
        "qwen3-8b-step0": {
            "name": "qwen3-8b-step0",
            "tau2_model": ev.QWEN3_8B_MODEL_SPEC,
            "sglang_model": ev.QWEN3_8B_MODEL_SNAPSHOT,
            "parser": "qwen",
            "priority": 0,
        },
    }
    try:
        for c in ev.discover_checkpoints():
            discovered[c["name"]] = c
    except PermissionError:
        pass

    for study_name in ("colbench-user-aware-ppo", "user-aware-ppo"):
        sroot = runs_root / study_name
        try:
            is_sroot = sroot.is_dir()
        except PermissionError:
            is_sroot = False
        if not is_sroot:
            continue
        for arm_dir in sorted(sroot.iterdir()):
            if not arm_dir.is_dir() or arm_dir.name.startswith((".", "_")):
                continue
            arm = arm_dir.name
            cdirs = sorted(
                (
                    p
                    for p in arm_dir.glob("checkpoints/*/*/*/default/epoch*globalstep*")
                    if p.is_dir() and (p / "config.json").exists()
                ),
                key=ev.parse_step_num,
            )
            best_folder = _find_best_ckpt_name(arm_dir)
            for cdir in cdirs:
                step_num = ev.parse_step_num(cdir)
                entry = {
                    "name": f"{arm}-step{step_num}",
                    "tau2_model": str(cdir),
                    "sglang_model": str(cdir),
                    "parser": "qwen",
                    "priority": 0,
                }
                discovered[entry["name"]] = entry
                if best_folder and cdir.name == best_folder:
                    discovered[f"{arm}-best"] = {
                        **entry,
                        "name": f"{arm}-best",
                    }
            if cdirs:
                latest_dir = cdirs[-1]
                discovered[f"{arm}-latest"] = {
                    "name": f"{arm}-latest",
                    "tau2_model": str(latest_dir),
                    "sglang_model": str(latest_dir),
                    "parser": "qwen",
                    "priority": 0,
                }
            if auto_restore_gdrive:
                for bc in sorted(
                    arm_dir.glob(
                        "checkpoints/*/*/*/default/.ARCHIVED_epoch*globalstep*.txt"
                    )
                ):
                    cname = bc.name[len(".ARCHIVED_") : -len(".txt")]
                    target_dir = bc.parent / cname
                    step_num = ev.parse_step_num(target_dir)
                    sname = f"{arm}-step{step_num}"
                    if sname in discovered:
                        continue
                    rel_path = (
                        target_dir.resolve().relative_to(runs_root.resolve()).as_posix()
                    )
                    arch_entry = {
                        "name": sname,
                        "tau2_model": str(target_dir),
                        "sglang_model": str(target_dir),
                        "parser": "qwen",
                        "priority": 0,
                        "ephemeral_restore": True,
                        "archived_rel_path": rel_path,
                        "breadcrumb_path": str(bc),
                        "breadcrumb_text": bc.read_text(encoding="utf-8"),
                    }
                    discovered[sname] = arch_entry
                    if (
                        best_folder
                        and cname == best_folder
                        and f"{arm}-best" not in discovered
                    ):
                        discovered[f"{arm}-best"] = {
                            **arch_entry,
                            "name": f"{arm}-best",
                        }

    selected: list[dict] = []
    for spec in ckpt_specs:
        if "=" in spec:
            alias, raw_path = spec.split("=", 1)
            cpath = Path(raw_path).expanduser().resolve()
            if not cpath.is_dir():
                raise FileNotFoundError(
                    f"Explicit checkpoint directory not found for {alias!r}: {cpath}"
                )
            selected.append(
                {
                    "name": alias.strip(),
                    "tau2_model": str(cpath),
                    "sglang_model": str(cpath),
                    "parser": "qwen",
                    "priority": 0,
                }
            )
        elif spec in discovered:
            selected.append(discovered[spec])
        else:
            p = Path(spec).expanduser()
            if p.is_dir() and (p / "config.json").exists():
                resolved_p = p.resolve()
                selected.append(
                    {
                        "name": resolved_p.name,
                        "tau2_model": str(resolved_p),
                        "sglang_model": str(resolved_p),
                        "parser": "qwen",
                        "priority": 0,
                    }
                )
            else:
                selected.extend(uc.resolve_checkpoints([spec]))
    return selected


def deduplicate_checkpoints(
    ckpts: list[dict],
) -> tuple[list[dict], dict[str, list[str]]]:
    """Collapse aliases pointing to the exact same physical checkpoint directory.

    Returns ``(unique_ckpts, aliases_by_primary_name)`` so e.g. ``<arm>-best``
    and ``<arm>-latest`` pointing to ``step160`` only boot and run once while
    still populating JSONLs and ``SUMMARY.md`` rows for both names.
    """
    by_model_path: dict[str, str] = {}
    unique: list[dict] = []
    aliases: dict[str, list[str]] = {}
    for c in ckpts:
        mpath = str(c["sglang_model"])
        cname = str(c["name"])
        if mpath not in by_model_path:
            by_model_path[mpath] = cname
            unique.append(c)
            aliases[cname] = []
        else:
            primary = by_model_path[mpath]
            if cname != primary and cname not in aliases[primary]:
                aliases[primary].append(cname)
    return unique, aliases


def run_single_episode(
    task_idx: int,
    task: dict,
    *,
    agent_url: str,
    agent_model: str,
    user_url: str,
    user_model: str,
    user_api_key: str,
    user_disable_thinking: bool,
    user_reasoning_effort: str | None = None,
    max_steps: int = 10,
    temperature: float = 0.0,
    prompt_format: str = "chat",
    agent_max_tokens: int = 2048,
    require_answer_format: bool = True,
) -> dict:
    """Run one ColBench-Backend episode (up to max_steps turns) and grade unit tests."""
    if prompt_format not in VALID_PROMPT_FORMATS:
        raise ValueError(
            f"Unsupported prompt_format={prompt_format!r}, expected {sorted(VALID_PROMPT_FORMATS)}"
        )
    problem_desc = str(task["problem_description"])
    hidden_info = str(task["ground_truth"])
    test_cases = task["test_cases"]
    if isinstance(test_cases, str):
        test_cases = json.loads(test_cases)

    history: list[dict[str, str]] = [{"role": "user", "content": problem_desc}]
    asst_tokens = 0
    user_tokens = 0
    asst_chars = 0
    user_chars = 0
    empty_asst = False
    answered_early = False
    has_answer_format = False
    answer_code = ""
    steps = 0

    for step_idx in range(1, max_steps + 1):
        steps = step_idx
        agent_messages = build_agent_messages(history, prompt_format=prompt_format)
        raw_reply, _, comp_t = _chat_complete(
            agent_url,
            agent_model,
            agent_messages,
            max_tokens=agent_max_tokens,
            temperature=temperature,
            disable_thinking=True,
        )
        asst_tokens += comp_t
        reply, is_final, extracted_answer = parse_agent_reply(raw_reply)
        if not reply.strip():
            empty_asst = True
        asst_chars += len(reply)
        history.append({"role": "assistant", "content": reply})

        if is_final:
            answered_early = True
            has_answer_format = True
            answer_code = extracted_answer
            break
        if step_idx >= max_steps:
            tag_ok, tag_code = extract_explicit_answer_tag(raw_reply)
            has_answer_format = tag_ok
            answer_code = tag_code if tag_ok else reply
            break

        user_messages = build_user_simulator_messages(
            problem_description=problem_desc,
            hidden_information=hidden_info,
            history=history,
        )
        u_reply, _, u_comp_t = _chat_complete(
            user_url,
            user_model,
            user_messages,
            api_key=user_api_key,
            max_tokens=1024 if user_reasoning_effort else 512,
            temperature=0.0,
            disable_thinking=user_disable_thinking,
            reasoning_effort=user_reasoning_effort,
        )
        user_tokens += u_comp_t
        u_trunc = u_reply[:HUMAN_RESPONSE_CHAR_LIMIT]
        user_chars += len(u_trunc)
        history.append({"role": "user", "content": u_trunc})

    raw_pass_frac, raw_strict_pass = grade_python_solution(
        hidden_info, answer_code, test_cases
    )
    pass_frac, strict_pass = apply_answer_format_gate(
        raw_pass_frac,
        raw_strict_pass,
        require_answer_format=require_answer_format,
        has_answer_format=has_answer_format,
    )
    return {
        "task_idx": task_idx,
        "prompt_format": prompt_format,
        "pass_frac": pass_frac,
        "strict_pass": 1.0 if strict_pass else 0.0,
        "raw_pass_frac": float(raw_pass_frac),
        "raw_strict_pass": 1.0 if raw_strict_pass else 0.0,
        "has_answer_format": bool(has_answer_format),
        "require_answer_format": bool(require_answer_format),
        "steps": steps,
        "hit_max_steps": not answered_early,
        "empty_asst": empty_asst,
        "asst_tokens": asst_tokens,
        "user_tokens": user_tokens,
        "asst_chars": asst_chars,
        "user_chars": user_chars,
        "answer": answer_code,
        "dialogue_history": history,
    }


def summarize_records(records: list[dict]) -> dict[str, float]:
    """Compute heterogeneity & pass-rate metrics from completed ColBench records.

    Deduplicates by ``task_idx`` (preserving first occurrence) if an interrupted/concurrent
    resumed evaluator appended duplicate lines for the same task.
    """
    if not records:
        return {}
    deduped: list[dict] = []
    seen_ids: set[int] = set()
    for r in records:
        tid = r.get("task_idx")
        if isinstance(tid, int) and not isinstance(tid, bool):
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
        deduped.append(r)
    records = deduped
    n = len(records)
    if n == 0:
        return {}
    wins = [r for r in records if r["strict_pass"] >= 0.5]
    losses = [r for r in records if r["strict_pass"] < 0.5]
    w_tok = sum(r["asst_tokens"] for r in wins) / len(wins) if wins else 0.0
    l_tok = sum(r["asst_tokens"] for r in losses) / len(losses) if losses else 0.0

    def _has_fmt(rec: dict) -> bool:
        if "has_answer_format" in rec:
            return bool(rec["has_answer_format"])
        return not bool(rec.get("hit_max_steps", False))

    return {
        "n": float(n),
        "strict_pass": sum(r["strict_pass"] for r in records) / n,
        "pass_frac": sum(r["pass_frac"] for r in records) / n,
        "raw_strict_pass": sum(
            r.get("raw_strict_pass", r["strict_pass"]) for r in records
        )
        / n,
        "raw_pass_frac": sum(r.get("raw_pass_frac", r["pass_frac"]) for r in records)
        / n,
        "format_valid_pct": 100.0 * sum(1 for r in records if _has_fmt(r)) / n,
        "format_strict_pass": sum(
            r["strict_pass"] if _has_fmt(r) else 0.0 for r in records
        )
        / n,
        "format_pass_frac": sum(r["pass_frac"] if _has_fmt(r) else 0.0 for r in records)
        / n,
        "avg_steps": sum(r["steps"] for r in records) / n,
        "asst_tok_mean": sum(r["asst_tokens"] for r in records) / n,
        "asst_tok_win": w_tok,
        "asst_tok_loss": l_tok,
        "asst_tok_lw_ratio": (l_tok / w_tok) if w_tok > 0 else 0.0,
        "user_chars_mean": sum(r["user_chars"] for r in records) / n,
        "hit_max_steps_pct": 100.0 * sum(1 for r in records if r["hit_max_steps"]) / n,
        "empty_asst_pct": 100.0 * sum(1 for r in records if r["empty_asst"]) / n,
    }


def write_summary(
    out_root: Path,
    ckpts: list[dict],
    user_order: tuple[str, ...],
    num_tasks: int,
    *,
    prompt_format: str = "chat",
    require_answer_format: bool = True,
) -> Path:
    lines = [
        f"# ColBench-Backend Offline Evaluation Summary (n={num_tasks} tasks, T=0, max_steps=10, prompt_format={prompt_format})",
        "",
        f"Explicit submission required: {require_answer_format}",
        f"Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Checkpoint | User | Done | Strict Pass@1 | Avg Test Frac | Avg Steps | Asst Tok (All / W / L / L:W) | User Chars | HitMax% | Empty% |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for c in ckpts:
        for u in user_order:
            jp = out_root / f"{c['name']}__{u}.jsonl"
            if not jp.exists():
                lines.append(
                    f"| `{c['name']}` | `{u}` | 0/{num_tasks} | - | - | - | - | - | - | - |"
                )
                continue
            recs = [json.loads(ln) for ln in jp.read_text().splitlines() if ln.strip()]
            for row in recs:
                check_scoring_protocol(row, require_answer_format, jp)
            st = summarize_records(recs)
            if not st:
                continue
            tok_s = (
                f"{st['asst_tok_mean']:.0f} / {st['asst_tok_win']:.0f} / "
                f"{st['asst_tok_loss']:.0f} / {st['asst_tok_lw_ratio']:.2f}x"
            )
            lines.append(
                f"| `{c['name']}` | `{u}` | {int(st['n'])}/{num_tasks} | "
                f"{st['strict_pass']:.4f} | {st['pass_frac']:.4f} | {st['avg_steps']:.2f} | "
                f"{tok_s} | {st['user_chars_mean']:.0f} | {st['hit_max_steps_pct']:.1f}% | "
                f"{st['empty_asst_pct']:.1f}% |"
            )
    sp = out_root / "SUMMARY.md"
    out_root.mkdir(parents=True, exist_ok=True)
    sp.write_text("\n".join(lines) + "\n")
    return sp


def _start_colbench_user(
    user_name: str,
    spec: dict,
    gpu_id: int,
    mem_fraction: float,
    max_bs: int,
    log_path: Path,
) -> subprocess.Popen:
    if spec.get("quantization") == "fp8" and spec.get("use_nextn"):
        proc, _, _ = ev.start_extra_27b_server(
            gpu_id=gpu_id,
            port=spec["port"],
            log_path=log_path,
            max_bs=max_bs,
            mem_fraction=mem_fraction,
            context_length=spec["context_length"],
            use_nextn=True,
        )
        return proc
    return uc.start_user_sglang_server(
        user_name, spec, gpu_id, mem_fraction, max_bs, log_path
    )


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
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--out-root", type=Path)
    ap.add_argument(
        "--require-answer-format", action=argparse.BooleanOptionalAction, default=True
    )
    ap.add_argument(
        "--ckpts",
        default="base-sft-step0",
        help="Comma-separated checkpoint names (default: pre-training base-sft-step0).",
    )
    ap.add_argument(
        "--user-pool",
        choices=("unseen", "unseen4", "unseen5", "qwen", "extra3", "all_clean", "all"),
        default="unseen4",
        help="User simulator pool (`unseen4` = 4 paper unseen users; `unseen5` adds glm-4.6v-flash).",
    )
    ap.add_argument(
        "--gpus",
        default="0,1,2",
        help="GPU indices inside pod (e.g. `0` for 1-GPU serial).",
    )
    ap.add_argument(
        "--policy-hicache-gb",
        type=int,
        default=0,
        help="Optional L2 Host-RAM HiCache GB for 4B policy server (0 = L1 RadixCache only).",
    )
    ap.add_argument("--policy-hicache-policy", default="write_back")
    ap.add_argument(
        "--external-strong-url",
        default=None,
        help="Optional external strong-user URL (enables 2-GPU mode).",
    )
    ap.add_argument("--external-strong-model", default=None)
    ap.add_argument("--external-strong-key-file", default=uc.DEFAULT_JUDGE_API_KEY_FILE)
    ap.add_argument("--num-tasks", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--prompt-format",
        choices=("chat", "legacy"),
        default="chat",
        help="Multi-turn prompt format: 'chat' (matches RL training) or 'legacy' (single-turn text completion).",
    )
    ap.add_argument(
        "--agent-max-tokens",
        type=int,
        default=2048,
        help="Per-turn generation max_tokens for the policy actor (default: 2048).",
    )
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument(
        "--auto-restore-gdrive",
        action="store_true",
        help="Automatically pull archived intermediate checkpoints from Google Drive via ppo_gdrive_restore.sh.",
    )
    ap.add_argument(
        "--cleanup-restored",
        action="store_true",
        help="Remove ephemerally restored Google Drive checkpoints after evaluation (never deletes in-place best/latest).",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.out_root is None:
        args.out_root = (
            DEFAULT_OUT_ROOT.with_name(DEFAULT_OUT_ROOT.name + "-fmt")
            if args.require_answer_format
            else DEFAULT_OUT_ROOT
        )

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    user_order, user_specs = get_user_pool_specs(args.user_pool)
    ckpt_names = [x.strip() for x in args.ckpts.split(",") if x.strip()]
    all_ckpts = resolve_colbench_checkpoints(
        ckpt_names,
        auto_restore_gdrive=args.auto_restore_gdrive,
    )
    unique_ckpts, ckpt_aliases = deduplicate_checkpoints(all_ckpts)
    any_8b = any(_is_8b_policy_ckpt(c) for c in unique_ckpts)
    layout = plan_colbench_layout(
        args.user_pool,
        gpus,
        args.external_strong_url,
        is_8b_policy=any_8b,
    )

    ev.log(
        f"ColBench-Backend plan: require_answer_format={args.require_answer_format} pool={args.user_pool} num_tasks={args.num_tasks} "
        f"max_steps={args.max_steps} T={args.temperature} fmt={args.prompt_format} "
        f"conc={args.concurrency} layout={layout}"
    )
    ev.log(f"  Dataset: {args.dataset} (exists={args.dataset.is_file()})")
    for c in unique_ckpts:
        als = ckpt_aliases.get(c["name"]) or []
        al_str = f" (aliases={als})" if als else ""
        ep_str = " [GDRIVE_RESTORE]" if c.get("ephemeral_restore") else ""
        ev.log(f"  Ckpt: {c['name']} -> {c['sglang_model']}{al_str}{ep_str}")
    for u in user_order:
        sp = user_specs[u]
        ev.log(f"  User {u:15s}: served={sp['served_name']} path={sp['model_path']}")
    if args.dry_run:
        return

    if not args.dataset.is_file():
        raise FileNotFoundError(f"ColBench dataset not found: {args.dataset}")
    tasks: list[dict] = []
    with open(args.dataset, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                tasks.append(json.loads(line))
                if len(tasks) >= args.num_tasks:
                    break
    ev.log(f"Loaded {len(tasks)} ColBench-Backend test tasks from {args.dataset}")

    uc.ensure_target_gpus_clean(layout["gpus"])
    args.out_root.mkdir(parents=True, exist_ok=True)
    logs_dir = args.out_root / "_server_logs"

    ext_strong_key = "EMPTY"
    ext_strong_url = None
    if layout["external_strong_user"]:
        ext_strong_url = uc.normalize_base_url(args.external_strong_url)
        ext_strong_key = uc.read_endpoint_key(args.external_strong_key_file)
        su = layout["external_strong_user"]
        if args.external_strong_model:
            user_specs[su]["served_name"] = args.external_strong_model
        uc.smoke_probe_strict(
            ext_strong_url,
            user_specs[su]["served_name"],
            ext_strong_key,
            disable_thinking=user_specs[su]["disable_thinking"],
        )

    user_waves: list[dict[int, list[tuple[str, float, int]]]] = layout.get(
        "user_waves"
    ) or ([layout["user_slots"]] if layout.get("user_slots") else [])
    single_static_wave = not layout["serial_1gpu"] and len(user_waves) == 1

    try:
        if single_static_wave:

            def _boot_gpu(g: int) -> None:
                for uname, frac, bs in user_waves[0].get(g, []):
                    _start_colbench_user(
                        uname,
                        user_specs[uname],
                        g,
                        frac,
                        bs,
                        logs_dir / f"user_{uname}_gpu{g}.log",
                    )

            with ThreadPoolExecutor(max_workers=max(len(user_waves[0]), 1)) as ex:
                futs = [ex.submit(_boot_gpu, g) for g in sorted(user_waves[0])]
                for f in as_completed(futs):
                    f.result()

        pol_gpu = layout["policy_gpu"]
        pol_port = layout["policy_port"]
        agent_url = f"http://127.0.0.1:{pol_port}"
        summary_lock = threading.Lock()

        restore_script = ev.REPO / "scripts/ailab/ppo_gdrive_restore.sh"
        for c in unique_ckpts:
            # Copy completed JSONLs to any deduplicated aliases right away
            def _sync_aliases(primary_name: str) -> None:
                for al in ckpt_aliases.get(primary_name, []):
                    for u_al in user_order:
                        src_j = args.out_root / f"{primary_name}__{u_al}.jsonl"
                        dst_j = args.out_root / f"{al}__{u_al}.jsonl"
                        if src_j.is_file():
                            shutil.copyfile(src_j, dst_j)

            def _sync_and_write_summary(primary_name: str) -> None:
                with summary_lock:
                    _sync_aliases(primary_name)
                    write_summary(
                        args.out_root,
                        all_ckpts,
                        user_order,
                        len(tasks),
                        require_answer_format=args.require_answer_format,
                        prompt_format=args.prompt_format,
                    )

            # Check if any user still has pending tasks before booting policy
            pending_by_user: dict[
                str, tuple[list[tuple[int, dict]], set[int], Path]
            ] = {}
            for u in user_order:
                out_jsonl = args.out_root / f"{c['name']}__{u}.jsonl"
                done_ids: set[int] = set()
                if out_jsonl.exists():
                    for ln in out_jsonl.read_text().splitlines():
                        if ln.strip():
                            record = json.loads(ln)
                            check_scoring_protocol(
                                record, args.require_answer_format, out_jsonl
                            )
                            done_ids.add(int(record["task_idx"]))
                todo = [(idx, t) for idx, t in enumerate(tasks) if idx not in done_ids]
                if todo:
                    pending_by_user[u] = (todo, done_ids, out_jsonl)
                else:
                    ev.log(f"[ColBench] SKIP {c['name']} x {u} (all {len(tasks)} done)")
            if not pending_by_user:
                _sync_aliases(c["name"])
                continue

            did_ephemeral_restore = False
            if c.get("ephemeral_restore") and not Path(c["sglang_model"]).is_dir():
                ev.log(
                    f"[ColBench] Restoring archived checkpoint from Google Drive: {c['archived_rel_path']}"
                )
                subprocess.run(
                    ["bash", str(restore_script), str(c["archived_rel_path"])],
                    check=True,
                )
                did_ephemeral_restore = True

            pol_proc = ev.start_sglang_server(
                c,
                pol_gpu,
                pol_port,
                logs_dir / f"policy_{c['name']}_gpu{pol_gpu}.log",
                mem_fraction=layout["policy_mem_fraction"],
                max_running_requests=layout["policy_max_bs"],
                hicache_size_gb=args.policy_hicache_gb,
                hicache_write_policy=args.policy_hicache_policy,
                sglang_stack="qwen38",
            )

            def _eval_one_user(u: str, per_user_conc: int) -> None:
                todo, done_ids, out_jsonl = pending_by_user[u]
                sp = user_specs[u]
                u_url = (
                    ext_strong_url
                    if u == layout["external_strong_user"]
                    else f"http://127.0.0.1:{sp['port']}"
                )
                u_key = (
                    ext_strong_key if u == layout["external_strong_user"] else "EMPTY"
                )
                ev.log(
                    f"[ColBench] START {c['name']} x {u}: {len(todo)}/{len(tasks)} pending (conc={per_user_conc})"
                )
                t0 = time.time()
                write_lock = threading.Lock()
                completed = 0
                with (
                    open(out_jsonl, "a", encoding="utf-8") as wf,
                    ThreadPoolExecutor(max_workers=per_user_conc) as ex,
                ):
                    futs = {
                        ex.submit(
                            run_single_episode,
                            idx,
                            t,
                            agent_url=agent_url,
                            agent_model=c["name"],
                            user_url=u_url,
                            user_model=sp["served_name"],
                            user_api_key=u_key,
                            user_disable_thinking=sp["disable_thinking"],
                            user_reasoning_effort=sp.get("reasoning_effort"),
                            max_steps=args.max_steps,
                            temperature=args.temperature,
                            prompt_format=args.prompt_format,
                            agent_max_tokens=args.agent_max_tokens,
                            require_answer_format=args.require_answer_format,
                        ): idx
                        for idx, t in todo
                    }
                    for fut in as_completed(futs):
                        rec = fut.result()
                        with write_lock:
                            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            wf.flush()
                            completed += 1
                        if completed % 50 == 0 or completed == len(todo):
                            ev.log(
                                f"[ColBench] {c['name']} x {u}: "
                                f"{len(done_ids) + completed}/{len(tasks)} "
                                f"({(time.time() - t0) / 60:.1f}m)"
                            )
                            _sync_and_write_summary(c["name"])
                _sync_and_write_summary(c["name"])

            try:
                if layout["serial_1gpu"]:
                    for u in user_order:
                        if u not in pending_by_user:
                            continue
                        sp = user_specs[u]
                        u_frac, u_bs = layout["serial_user_budgets"][u]
                        u_proc = _start_colbench_user(
                            u,
                            sp,
                            pol_gpu,
                            u_frac,
                            u_bs,
                            logs_dir / f"user_{u}_gpu{pol_gpu}.log",
                        )
                        try:
                            _eval_one_user(u, args.concurrency)
                        finally:
                            ev.stop_process(u_proc)
                            time.sleep(3)
                elif single_static_wave:
                    active_users = [u for u in user_order if u in pending_by_user]
                    per_u_conc = max(32, args.concurrency // max(len(active_users), 1))
                    with ThreadPoolExecutor(
                        max_workers=max(len(active_users), 1)
                    ) as w_ex:
                        wfuts = [
                            w_ex.submit(_eval_one_user, u, per_u_conc)
                            for u in active_users
                        ]
                        for wf_item in as_completed(wfuts):
                            wf_item.result()
                else:
                    for w_idx, wave_slots in enumerate(user_waves, start=1):
                        wave_users = [
                            uname
                            for g in sorted(wave_slots)
                            for uname, _, _ in wave_slots[g]
                            if uname in pending_by_user
                        ]
                        if not wave_users:
                            continue
                        ev.log(
                            f"[ColBench] Wave {w_idx}/{len(user_waves)} for {c['name']}: users={wave_users}"
                        )
                        wave_procs: list[subprocess.Popen] = []
                        proc_lock = threading.Lock()
                        try:

                            def _boot_wave_gpu(
                                g: int, slots_for_g: list[tuple[str, float, int]]
                            ) -> None:
                                for uname, frac, bs in slots_for_g:
                                    if uname not in pending_by_user:
                                        continue
                                    p = _start_colbench_user(
                                        uname,
                                        user_specs[uname],
                                        g,
                                        frac,
                                        bs,
                                        logs_dir / f"user_{uname}_gpu{g}.log",
                                    )
                                    with proc_lock:
                                        wave_procs.append(p)

                            with ThreadPoolExecutor(
                                max_workers=max(len(wave_slots), 1)
                            ) as b_ex:
                                bfuts = [
                                    b_ex.submit(_boot_wave_gpu, g, wave_slots[g])
                                    for g in sorted(wave_slots)
                                ]
                                for bf in as_completed(bfuts):
                                    bf.result()

                            per_u_conc = max(
                                32, args.concurrency // max(len(wave_users), 1)
                            )
                            with ThreadPoolExecutor(
                                max_workers=max(len(wave_users), 1)
                            ) as w_ex:
                                wfuts = [
                                    w_ex.submit(_eval_one_user, u, per_u_conc)
                                    for u in wave_users
                                ]
                                for wf_item in as_completed(wfuts):
                                    wf_item.result()
                        finally:
                            for p in wave_procs:
                                ev.stop_process(p)
                            time.sleep(3)
            finally:
                ev.stop_process(pol_proc)
                time.sleep(3)
                if did_ephemeral_restore and args.cleanup_restored:
                    rdir = Path(c["sglang_model"])
                    if rdir.is_dir():
                        ev.log(
                            f"[ColBench] Cleaning up ephemerally restored checkpoint: {rdir}"
                        )
                        shutil.rmtree(rdir)
                        bc_p = Path(c["breadcrumb_path"])
                        bc_p.write_text(str(c["breadcrumb_text"]), encoding="utf-8")

        sp_path = write_summary(
            args.out_root,
            all_ckpts,
            user_order,
            len(tasks),
            require_answer_format=args.require_answer_format,
            prompt_format=args.prompt_format,
        )
        ev.log(f"ALL DONE. Summary written to {sp_path}")
    finally:
        ev.stop_all_active_procs()


if __name__ == "__main__":
    main()
