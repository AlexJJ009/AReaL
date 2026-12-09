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
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.benchmark.eval import eval_unified_matrix as ev
from scripts.benchmark.eval import eval_unseen_crossfamily as uc

D = ev.D
DEFAULT_DATASET = D / "datasets/colbench/backend_tasks/test.jsonl"
DEFAULT_OUT_ROOT = D / "eval-runs/20261209-colbench-backend"
HUMAN_RESPONSE_CHAR_LIMIT = 400

HUMAN_SIMULATOR_PROMPT = """Your task is to simulate a human user that interacts with an LLM agent in a dialogue.
You would like the LLM agent to help you with the following problem:
{problem_description}

Your goal is to engage in the conversation with the LLM agent so that it can get to a personalized answer.
You should make use of the following hidden information to answer the LLM agent.
YOU SHOULD BEHAVE LIKE A HUMAN THAT NEEDS THE HELP FROM AN AGENT.
You SHOULD ONLY ANSWER QUESTIONS WITH INFORMATION PROVIDED IN THE HIDDEN INFORMATION, AND SAY YOU DON"T KNOW IF THE ANSWER CAN NOT BE FOUND IN THE HIDDEN INFORMATION.

{hidden_information}

Here is the dialogue so far:
{dialogue_history}


Now directly output your answer to the LLM agent IN TWO SENTENCES. DO NOT SAY ANYTHING ELSE."""

AGENT_PROMPT = """You are a helpful LLM agent.
Your task is to help a human user to resolve their problem, in particular python programming.
1) Note that the problem is highly personalized so you need to explicitly gather information
by asking questions to the human user about some hidden information and implicit constraints.
YOU SHOULD TRY TO ASK CLARIFICATION QUESTIONS.
2) Note that you should not ask human users complicated questions as they will only answer questions briefly in two sentences.
3) When you have gathered enough information to answer, say "I WANT TO ANSWER:" in the beginning of your response and provide your final answer.
4) Note that you can only interact with the human users WITHIN 10 back-and-forth rounds and you have to provide your final answer before the conversation ends.
5) You should be as concise as possible in your response to human.


"I WANT TO ANSWER:" should be included in your response to human if you think that you have gathered enough information for addressing this problem.
Directly output the raw python code after "I WANT TO ANSWER:".

Complete only the immediate agent response in this dialogue:
{dialogue_history}"""

_FORBIDDEN_CODE_PATTERNS = (
    "import os",
    "from os",
    "import sys",
    "from sys",
    "sudo",
    "transformers",
    "exit(",
    "quit(",
    "argparse",
)

_GRADE_HELPER = r"""
import json, sys, io, contextlib

payload = json.loads(sys.stdin.read())
gt_code = payload["ground_truth"]
cand_code = payload["candidate"]
test_cases = payload["test_cases"]

def run_code(defn, expr):
    ns = {}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(defn, ns)
            return True, eval(expr, ns)
    except Exception:
        return False, None

correct = 0
total = len(test_cases)
for expr in test_cases.values():
    ok_gt, gt_out = run_code(gt_code, expr)
    if not ok_gt or gt_out is None:
        continue
    ok_cand, cand_out = run_code(cand_code, expr)
    if not ok_cand:
        continue
    try:
        if gt_out == cand_out:
            correct += 1
    except Exception:
        pass
print(json.dumps({"correct": correct, "total": total}))
"""


def extract_python_code(answer: str) -> str:
    """Extract raw Python code from model answer (mirrors sweet_rl code_utils.py)."""
    code = answer
    if "```python" in code:
        code = code.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in code:
        code = code.split("```", 1)[1].split("```", 1)[0]
    return code.strip()


def grade_python_solution(
    ground_truth: str,
    candidate_answer: str,
    test_cases: dict[str, str],
    timeout_s: float = 5.0,
) -> tuple[float, bool]:
    """Grade candidate Python function against unit tests in an isolated subprocess.

    Returns ``(fraction_passed, all_passed)``.
    """
    if not test_cases or not candidate_answer or not candidate_answer.strip():
        return 0.0, False
    code = extract_python_code(candidate_answer)
    if not code or any(pat in code for pat in _FORBIDDEN_CODE_PATTERNS):
        return 0.0, False
    payload = json.dumps(
        {
            "ground_truth": ground_truth,
            "candidate": code,
            "test_cases": test_cases,
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _GRADE_HELPER],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return 0.0, False
    if proc.returncode != 0 or not proc.stdout.strip():
        return 0.0, False
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        total = int(res.get("total", 0))
        correct = int(res.get("correct", 0))
    except Exception:
        return 0.0, False
    if total <= 0:
        return 0.0, False
    frac = correct / total
    return frac, (correct == total)


def format_dialogue_history(history: list[dict[str, str]]) -> str:
    """Format multi-turn dialogue matching sweet_rl HumanInteractionEnv.str_dialogue_history."""
    parts = [f"{d['role']}:{d['content']}\n\n\n\n" for d in history]
    return "".join(parts) + "agent:"


def get_user_pool_specs(pool_name: str) -> tuple[tuple[str, ...], dict[str, dict]]:
    """Return ordered user names and SGLang 0.5.23 specs for `unseen`, `qwen`, or `all`."""
    if pool_name == "unseen":
        return uc.UNSEEN_USER_ORDER, uc.get_unseen_user_specs()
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
    "ministral-3-3b": (0.30, 64),
    "gemma-4-e4b": (0.40, 64),
    "glm-4.7-flash": (0.62, 48),
    "gemma-4-12b": (0.44, 64),
    "glm-4.6v-flash": (0.40, 64),
    "gpt-oss-20b": (0.40, 48),
    "qwen3-4b": (0.40, 64),
    "qwen35-4b": (0.40, 64),
    "qwen38-27b": (0.62, 48),
}


def plan_colbench_layout(
    pool_name: str,
    gpus: list[int],
    external_strong_url: str | None = None,
) -> dict:
    """Plan GPU layout: 1-GPU serial, 2-GPU (with external strong), or 3-GPU self-contained."""
    order, _ = get_user_pool_specs(pool_name)
    if len(gpus) == 1:
        if external_strong_url:
            raise ValueError(
                "1-GPU serial mode is self-contained; omit --external-strong-url"
            )
        g0 = gpus[0]
        return {
            "gpus": [g0],
            "serial_1gpu": True,
            "policy_gpu": g0,
            "policy_port": 22020,
            "policy_mem_fraction": 0.26,
            "policy_max_bs": 96,
            "user_slots": {},
            "serial_user_budgets": {
                u: _SERIAL_1GPU_USER_BUDGETS.get(u, (0.50, 48)) for u in order
            },
            "external_strong_user": None,
        }
    if pool_name == "all":
        raise ValueError("--user-pool all is supported in 1-GPU serial mode (--gpus 0)")
    weak_u, mid_u, strong_u = order
    if external_strong_url:
        if len(gpus) < 2:
            raise ValueError(f"External-strong mode needs >=2 GPUs, got {gpus}")
        g_small, g_pol = gpus[0], gpus[1]
        return {
            "gpus": gpus[:2],
            "serial_1gpu": False,
            "policy_gpu": g_pol,
            "policy_port": 22020,
            "policy_mem_fraction": 0.80,
            "policy_max_bs": 128,
            "user_slots": {
                g_small: [(weak_u, 0.32, 64), (mid_u, 0.45, 64)],
            },
            "serial_user_budgets": {},
            "external_strong_user": strong_u,
        }
    if len(gpus) < 3:
        raise ValueError(
            f"Self-contained multi-GPU mode needs 1 or >=3 GPUs, got {gpus}"
        )
    g_strong, g_small, g_pol = gpus[0], gpus[1], gpus[2]
    return {
        "gpus": gpus[:3],
        "serial_1gpu": False,
        "policy_gpu": g_pol,
        "policy_port": 22020,
        "policy_mem_fraction": 0.80,
        "policy_max_bs": 128,
        "user_slots": {
            g_strong: [(strong_u, 0.75, 48)],
            g_small: [(weak_u, 0.32, 64), (mid_u, 0.45, 64)],
        },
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
) -> dict:
    """Run one ColBench-Backend episode (up to max_steps turns) and grade unit tests."""
    problem_desc = str(task["problem_description"])
    hidden_info = str(task["ground_truth"])
    test_cases = task["test_cases"]

    history: list[dict[str, str]] = [{"role": "user", "content": problem_desc}]
    asst_tokens = 0
    user_tokens = 0
    asst_chars = 0
    user_chars = 0
    empty_asst = False
    answered_early = False
    answer_code = ""
    steps = 0

    for step_idx in range(1, max_steps + 1):
        steps = step_idx
        agent_msg = AGENT_PROMPT.format(
            dialogue_history=format_dialogue_history(history)
        )
        raw_reply, _, comp_t = _chat_complete(
            agent_url,
            agent_model,
            [{"role": "user", "content": agent_msg}],
            max_tokens=2048,
            temperature=temperature,
            disable_thinking=False,
        )
        asst_tokens += comp_t
        reply = raw_reply
        if "OUTPUT:" in reply:
            reply = reply.split("OUTPUT:", 1)[1]
        if not reply.strip():
            empty_asst = True
        asst_chars += len(reply)
        history.append({"role": "assistant", "content": reply})

        if "I WANT TO ANSWER:" in reply:
            answered_early = True
            answer_code = reply.split("I WANT TO ANSWER:", 1)[1]
            break
        if step_idx >= max_steps:
            answer_code = reply
            break

        user_prompt = HUMAN_SIMULATOR_PROMPT.format(
            problem_description=problem_desc,
            hidden_information=hidden_info,
            dialogue_history=format_dialogue_history(history),
        )
        u_reply, _, u_comp_t = _chat_complete(
            user_url,
            user_model,
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": user_prompt},
            ],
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

    pass_frac, strict_pass = grade_python_solution(hidden_info, answer_code, test_cases)
    return {
        "task_idx": task_idx,
        "pass_frac": pass_frac,
        "strict_pass": 1.0 if strict_pass else 0.0,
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
    """Compute heterogeneity & pass-rate metrics from completed ColBench records."""
    n = len(records)
    if n == 0:
        return {}
    wins = [r for r in records if r["strict_pass"] >= 0.5]
    losses = [r for r in records if r["strict_pass"] < 0.5]
    w_tok = sum(r["asst_tokens"] for r in wins) / len(wins) if wins else 0.0
    l_tok = sum(r["asst_tokens"] for r in losses) / len(losses) if losses else 0.0
    return {
        "n": float(n),
        "strict_pass": sum(r["strict_pass"] for r in records) / n,
        "pass_frac": sum(r["pass_frac"] for r in records) / n,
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
) -> Path:
    lines = [
        f"# ColBench-Backend Offline Evaluation Summary (n={num_tasks} tasks, T=0, max_steps=10)",
        "",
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
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument(
        "--ckpts",
        default="base-sft-step0",
        help="Comma-separated checkpoint names (default: pre-training base-sft-step0).",
    )
    ap.add_argument(
        "--user-pool",
        choices=("unseen", "qwen", "extra3", "all"),
        default="unseen",
        help="User simulator pool (`unseen`, `qwen`, `extra3`, or `all` in 1-GPU serial mode).",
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
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    user_order, user_specs = get_user_pool_specs(args.user_pool)
    layout = plan_colbench_layout(args.user_pool, gpus, args.external_strong_url)
    ckpt_names = [x.strip() for x in args.ckpts.split(",") if x.strip()]
    ckpts = uc.resolve_checkpoints(ckpt_names)

    ev.log(
        f"ColBench-Backend plan: pool={args.user_pool} num_tasks={args.num_tasks} "
        f"max_steps={args.max_steps} T={args.temperature} conc={args.concurrency} layout={layout}"
    )
    ev.log(f"  Dataset: {args.dataset} (exists={args.dataset.is_file()})")
    for c in ckpts:
        ev.log(f"  Ckpt: {c['name']} -> {c['sglang_model']}")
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

    try:
        if not layout["serial_1gpu"]:

            def _boot_gpu(g: int) -> None:
                for uname, frac, bs in layout["user_slots"].get(g, []):
                    _start_colbench_user(
                        uname,
                        user_specs[uname],
                        g,
                        frac,
                        bs,
                        logs_dir / f"user_{uname}_gpu{g}.log",
                    )

            with ThreadPoolExecutor(
                max_workers=max(len(layout["user_slots"]), 1)
            ) as ex:
                futs = [ex.submit(_boot_gpu, g) for g in sorted(layout["user_slots"])]
                for f in as_completed(futs):
                    f.result()

        pol_gpu = layout["policy_gpu"]
        pol_port = layout["policy_port"]
        agent_url = f"http://127.0.0.1:{pol_port}"

        for c in ckpts:
            # Check if any user still has pending tasks before booting policy
            pending_users: list[tuple[str, list[tuple[int, dict]], set[int], Path]] = []
            for u in user_order:
                out_jsonl = args.out_root / f"{c['name']}__{u}.jsonl"
                done_ids: set[int] = set()
                if out_jsonl.exists():
                    for ln in out_jsonl.read_text().splitlines():
                        if ln.strip():
                            done_ids.add(int(json.loads(ln)["task_idx"]))
                todo = [(idx, t) for idx, t in enumerate(tasks) if idx not in done_ids]
                if todo:
                    pending_users.append((u, todo, done_ids, out_jsonl))
                else:
                    ev.log(f"[ColBench] SKIP {c['name']} x {u} (all {len(tasks)} done)")
            if not pending_users:
                continue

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
            try:
                for u, todo, done_ids, out_jsonl in pending_users:
                    sp = user_specs[u]
                    u_proc: subprocess.Popen | None = None
                    if layout["serial_1gpu"]:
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
                        u_url = (
                            ext_strong_url
                            if u == layout["external_strong_user"]
                            else f"http://127.0.0.1:{sp['port']}"
                        )
                        u_key = (
                            ext_strong_key
                            if u == layout["external_strong_user"]
                            else "EMPTY"
                        )
                        ev.log(
                            f"[ColBench] START {c['name']} x {u}: {len(todo)}/{len(tasks)} pending"
                        )
                        t0 = time.time()
                        write_lock = threading.Lock()
                        completed = 0
                        with (
                            open(out_jsonl, "a", encoding="utf-8") as wf,
                            ThreadPoolExecutor(max_workers=args.concurrency) as ex,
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
                                    write_summary(
                                        args.out_root, ckpts, user_order, len(tasks)
                                    )
                        write_summary(args.out_root, ckpts, user_order, len(tasks))
                    finally:
                        if u_proc is not None:
                            ev.stop_process(u_proc)
                            time.sleep(3)
            finally:
                ev.stop_process(pol_proc)
                time.sleep(3)

        sp_path = write_summary(args.out_root, ckpts, user_order, len(tasks))
        ev.log(f"ALL DONE. Summary written to {sp_path}")
    finally:
        ev.stop_all_active_procs()


if __name__ == "__main__":
    main()
