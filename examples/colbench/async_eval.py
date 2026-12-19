# SPDX-License-Identifier: Apache-2.0
"""Non-blocking background 3-user ColBench-Backend evaluator running on GPU 0.

Hot-swaps saved HF policy checkpoints into a dedicated SGLang server co-located
on GPU 0 via ``POST /update_weights_from_disk`` (~1.5s, zero restart) and
evaluates ``test.jsonl[:num_eval_tasks]`` across all 3 Seen Qwen user simulators
in a background thread while GPUs 1..3 continue training non-stop.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from examples.colbench.env import (
    HUMAN_RESPONSE_CHAR_LIMIT,
    apply_answer_format_gate,
    build_agent_messages,
    build_user_simulator_messages,
    compute_colbench_reward,
    extract_explicit_answer_tag,
    grade_python_solution,
    parse_agent_reply,
)
from examples.colbench.workflow import build_openai_chat_payload, strip_provider_prefix
from examples.tau2.user_memory import UserPoolEntry

DEFAULT_SEEN_EVAL_USER_POOL: tuple[dict[str, Any], ...] = (
    {
        "name": "qwen3-4b",
        "user_llm": "openai/Qwen/Qwen3-4B-Instruct-2507",
        "user_llm_base_url": "http://127.0.0.1:23001/v1",
        "user_llm_api_key_env": "TAU2_LOCAL_USER_API_KEY",
        "user_llm_args": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 256,
        },
    },
    {
        "name": "qwen35-4b",
        "user_llm": "openai/Qwen/Qwen3.5-4B",
        "user_llm_base_url": "http://127.0.0.1:23002/v1",
        "user_llm_api_key_env": "TAU2_LOCAL_USER_API_KEY",
        "user_llm_args": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 256,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    },
    {
        "name": "qwen38-27b",
        "user_llm": "openai/Qwen/Qwen3.8-27B-FP8",
        "user_llm_base_url": "http://127.0.0.1:23000/v1",
        "user_llm_api_key_env": "TAU2_LOCAL_USER_API_KEY",
        "user_llm_args": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 256,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    },
)


def _http_post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    api_key: str = "EMPTY",
    timeout_s: float = 180.0,
    retries: int = 3,
) -> dict[str, Any]:
    data = json.dumps(dict(payload)).encode("utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} from {url}: {raw[:300]}")
                return json.loads(raw) if raw.strip() else {}
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < max(1, retries):
                time.sleep(min(1.0 * (attempt + 1), 4.0))
    raise RuntimeError(f"POST {url} failed after {retries} attempts: {last_exc}")


def update_sglang_weights_from_disk(
    policy_base_url: str,
    checkpoint_path: str | Path,
    *,
    api_key: str = "EMPTY",
    timeout_s: float = 300.0,
) -> None:
    """Hot-reload HF checkpoint weights on the dedicated GPU 0 eval SGLang server."""
    base = policy_base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    resp = _http_post_json(
        f"{base}/update_weights_from_disk",
        {
            "model_path": str(checkpoint_path),
            "abort_all_requests": True,
        },
        api_key=api_key,
        timeout_s=timeout_s,
        retries=2,
    )
    if resp.get("success") is False:
        raise RuntimeError(
            f"SGLang /update_weights_from_disk rejected {checkpoint_path}: {resp}"
        )


def _eval_one_task(
    task_idx: int,
    task: Mapping[str, Any],
    *,
    policy_base_url: str,
    policy_model_name: str,
    policy_api_key: str,
    user_entry: UserPoolEntry,
    max_steps: int,
    max_completion_tokens: int,
    temperature: float,
    prompt_format: str,
    human_char_limit: int,
    unit_test_timeout: float,
    request_timeout: float,
    require_answer_format: bool = True,
) -> dict[str, Any]:
    problem_desc = str(task["problem_description"])
    hidden_info = str(task["ground_truth"])
    raw_tests = task["test_cases"]
    test_cases = (
        json.loads(raw_tests) if isinstance(raw_tests, str) else dict(raw_tests)
    )

    pol_url = policy_base_url.rstrip("/")
    if not pol_url.endswith("/v1"):
        pol_url = f"{pol_url}/v1"
    pol_chat_url = f"{pol_url}/chat/completions"

    u_url = user_entry.user_llm_base_url.rstrip("/")
    if not u_url.endswith("/v1"):
        u_url = f"{u_url}/v1"
    u_chat_url = f"{u_url}/chat/completions"
    u_api_key = os.environ.get(user_entry.user_llm_api_key_env, "").strip() or "EMPTY"

    history: list[dict[str, str]] = [{"role": "user", "content": problem_desc}]
    steps = 0
    asst_tokens = 0
    user_chars = 0
    answered_early = False
    has_answer_format = False
    empty_asst = False
    answer_code = ""

    for step_idx in range(1, max_steps + 1):
        steps = step_idx
        agent_msgs = build_agent_messages(history, prompt_format=prompt_format)
        pol_body = _http_post_json(
            pol_chat_url,
            {
                "model": strip_provider_prefix(policy_model_name),
                "messages": agent_msgs,
                "max_tokens": max_completion_tokens,
                "temperature": temperature,
                "top_p": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            api_key=policy_api_key,
            timeout_s=request_timeout,
            retries=3,
        )
        msg = ((pol_body.get("choices") or [{}])[0].get("message")) or {}
        raw_reply = str(msg.get("content") or "")
        asst_tokens += int((pol_body.get("usage") or {}).get("completion_tokens") or 0)
        reply, is_final, extracted = parse_agent_reply(raw_reply)
        if not reply.strip():
            empty_asst = True
        history.append({"role": "assistant", "content": reply})

        if is_final:
            answered_early = True
            has_answer_format = True
            answer_code = extracted
            break
        if step_idx >= max_steps:
            tag_ok, tag_code = extract_explicit_answer_tag(raw_reply)
            has_answer_format = tag_ok
            answer_code = tag_code if tag_ok else reply
            break

        u_msgs = build_user_simulator_messages(
            problem_description=problem_desc,
            hidden_information=hidden_info,
            history=history,
        )
        u_payload = build_openai_chat_payload(
            user_llm=user_entry.user_llm,
            messages=u_msgs,
            user_llm_args=user_entry.user_llm_args,
        )
        u_body = _http_post_json(
            u_chat_url,
            u_payload,
            api_key=u_api_key,
            timeout_s=request_timeout,
            retries=3,
        )
        u_msg = ((u_body.get("choices") or [{}])[0].get("message")) or {}
        u_reply = str(u_msg.get("content") or "")
        u_trunc = u_reply[:human_char_limit]
        user_chars += len(u_trunc)
        history.append({"role": "user", "content": u_trunc})

    raw_pass_frac, raw_strict_pass = grade_python_solution(
        hidden_info,
        answer_code,
        test_cases,
        timeout_s=unit_test_timeout,
    )
    pass_frac, strict_pass = apply_answer_format_gate(
        raw_pass_frac,
        raw_strict_pass,
        require_answer_format=require_answer_format,
        has_answer_format=has_answer_format,
    )
    return {
        "task_idx": task_idx,
        "user": user_entry.name,
        "pass_frac": float(pass_frac),
        "strict_pass": 1.0 if strict_pass else 0.0,
        "raw_pass_frac": float(raw_pass_frac),
        "raw_strict_pass": 1.0 if raw_strict_pass else 0.0,
        "has_answer_format": bool(has_answer_format),
        "steps": steps,
        "hit_max_steps": 0.0 if answered_early else 1.0,
        "empty_asst": 1.0 if empty_asst else 0.0,
        "asst_tokens": float(asst_tokens),
        "user_chars": float(user_chars),
    }


def evaluate_seen_users_on_dedicated_server(
    *,
    checkpoint_path: str | Path,
    policy_base_url: str,
    policy_model_name: str,
    tasks: Sequence[Mapping[str, Any]],
    eval_users: Sequence[UserPoolEntry],
    reward_mode: str = "pass_frac",
    prompt_format: str = "chat",
    max_steps: int = 10,
    max_completion_tokens: int = 1024,
    temperature: float = 0.0,
    concurrency: int = 24,
    human_char_limit: int = HUMAN_RESPONSE_CHAR_LIMIT,
    unit_test_timeout: float = 5.0,
    request_timeout: float = 120.0,
    policy_api_key: str = "EMPTY",
    skip_weight_reload: bool = False,
    require_answer_format: bool = True,
) -> dict[str, Any]:
    """Reload checkpoint weights on GPU 0 and evaluate all Seen users in parallel."""
    t0 = time.time()
    if not skip_weight_reload:
        update_sglang_weights_from_disk(
            policy_base_url,
            checkpoint_path,
            api_key=policy_api_key,
        )
    reload_sec = time.time() - t0

    if not tasks or not eval_users:
        raise ValueError(
            "Async online evaluation requires non-empty tasks and eval_users"
        )

    by_user_records: dict[str, list[dict[str, Any]]] = {u.name: [] for u in eval_users}
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futures = [
            pool.submit(
                _eval_one_task,
                idx,
                task,
                policy_base_url=policy_base_url,
                policy_model_name=policy_model_name,
                policy_api_key=policy_api_key,
                user_entry=u_entry,
                max_steps=max_steps,
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
                prompt_format=prompt_format,
                human_char_limit=human_char_limit,
                unit_test_timeout=unit_test_timeout,
                request_timeout=request_timeout,
                require_answer_format=require_answer_format,
            )
            for idx, task in enumerate(tasks)
            for u_entry in eval_users
        ]
        for fut in as_completed(futures):
            rec = fut.result()
            by_user_records[str(rec["user"])].append(rec)

    metrics: dict[str, float] = {}
    user_strict_means: list[float] = []
    user_frac_means: list[float] = []
    user_raw_strict_means: list[float] = []
    user_raw_frac_means: list[float] = []
    user_fmt_means: list[float] = []
    user_rew_means: list[float] = []
    user_step_means: list[float] = []
    user_tok_means: list[float] = []

    for u_entry in eval_users:
        uname = u_entry.name
        recs = by_user_records[uname]
        n = max(1, len(recs))
        u_strict = sum(r["strict_pass"] for r in recs) / n
        u_frac = sum(r["pass_frac"] for r in recs) / n
        u_raw_strict = sum(r.get("raw_strict_pass", r["strict_pass"]) for r in recs) / n
        u_raw_frac = sum(r.get("raw_pass_frac", r["pass_frac"]) for r in recs) / n
        u_fmt = sum(1.0 if r.get("has_answer_format", True) else 0.0 for r in recs) / n
        u_rew = (
            sum(
                compute_colbench_reward(
                    r["pass_frac"],
                    r["strict_pass"] >= 0.5,
                    reward_mode=reward_mode,
                    require_answer_format=require_answer_format,
                    has_answer_format=bool(r.get("has_answer_format", True)),
                )
                for r in recs
            )
            / n
        )
        u_steps = sum(r["steps"] for r in recs) / n
        u_toks = sum(r["asst_tokens"] for r in recs) / n
        u_hit_max = sum(r["hit_max_steps"] for r in recs) / n

        metrics[f"eval/{uname}/strict_pass"] = u_strict
        metrics[f"eval/{uname}/pass_frac"] = u_frac
        metrics[f"eval/{uname}/raw_strict_pass"] = u_raw_strict
        metrics[f"eval/{uname}/raw_pass_frac"] = u_raw_frac
        metrics[f"eval/{uname}/format_valid"] = u_fmt
        metrics[f"eval/{uname}/reward_mean"] = u_rew
        metrics[f"eval/{uname}/num_turns"] = u_steps
        metrics[f"eval/{uname}/asst_tokens"] = u_toks
        metrics[f"eval/{uname}/hit_max_steps"] = u_hit_max

        user_strict_means.append(u_strict)
        user_frac_means.append(u_frac)
        user_raw_strict_means.append(u_raw_strict)
        user_raw_frac_means.append(u_raw_frac)
        user_fmt_means.append(u_fmt)
        user_rew_means.append(u_rew)
        user_step_means.append(u_steps)
        user_tok_means.append(u_toks)

    k_users = len(eval_users)
    metrics["eval/strict_pass"] = sum(user_strict_means) / k_users
    metrics["eval/pass_frac"] = sum(user_frac_means) / k_users
    metrics["eval/raw_strict_pass"] = sum(user_raw_strict_means) / k_users
    metrics["eval/raw_pass_frac"] = sum(user_raw_frac_means) / k_users
    metrics["eval/format_valid"] = sum(user_fmt_means) / k_users
    metrics["eval/reward_mean"] = sum(user_rew_means) / k_users
    metrics["eval/num_turns"] = sum(user_step_means) / k_users
    metrics["eval/asst_tokens"] = sum(user_tok_means) / k_users
    metrics["eval/episodes"] = float(len(tasks) * k_users)
    metrics["eval/wall_sec"] = round(time.time() - t0, 2)
    metrics["eval/reload_sec"] = round(reload_sec, 2)

    return {
        "metrics": metrics,
        "users": [u.name for u in eval_users],
        "tasks_per_user": len(tasks),
        "wall_sec": metrics["eval/wall_sec"],
    }
