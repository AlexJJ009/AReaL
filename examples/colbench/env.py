# SPDX-License-Identifier: Apache-2.0
"""Shared ColBench-Backend prompts, chat-template helpers, and unit-test grader.

Single source of truth shared between online RL rollouts
(``examples/colbench/workflow.py``) and offline checkpoint evaluation
(``scripts/benchmark/eval/eval_colbench_backend.py``).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from transformers import PreTrainedTokenizerFast

from areal.utils.hf_utils import apply_chat_template

HUMAN_RESPONSE_CHAR_LIMIT = 400
VALID_PROMPT_FORMATS = frozenset({"chat", "legacy"})
VALID_REWARD_MODES = frozenset({"pass_frac", "strict_pass"})
ANSWER_TAG_RE = re.compile(r"I\s+WANT\s+TO\s+ANSWER\s*:")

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

# Multi-turn chat system prompt aligned with SWEET-RL VLLMAgent: identical task
# rules and "I WANT TO ANSWER:" termination contract, without the single-turn
# text-completion `{dialogue_history}` footer so consecutive turns share a
# strict monotonic token prefix for GAE, user_seq, and SGLang L1 RadixCache.
AGENT_SYSTEM_PROMPT = """You are a helpful LLM agent.
Your task is to help a human user to resolve their problem, in particular python programming.
1) Note that the problem is highly personalized so you need to explicitly gather information
by asking questions to the human user about some hidden information and implicit constraints.
YOU SHOULD TRY TO ASK CLARIFICATION QUESTIONS.
2) Note that you should not ask human users complicated questions as they will only answer questions briefly in two sentences.
3) When you have gathered enough information to answer, say "I WANT TO ANSWER:" in the beginning of your response and provide your final answer.
4) Note that you can only interact with the human users WITHIN 10 back-and-forth rounds and you have to provide your final answer before the conversation ends.
5) You should be as concise as possible in your response to human.


"I WANT TO ANSWER:" should be included in your response to human if you think that you have gathered enough information for addressing this problem.
Directly output the raw python code after "I WANT TO ANSWER:"."""

AGENT_LEGACY_PROMPT = (
    AGENT_SYSTEM_PROMPT
    + """

Complete only the immediate agent response in this dialogue:
{dialogue_history}"""
)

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


def format_dialogue_history(history: Sequence[Mapping[str, str]]) -> str:
    """Format dialogue matching sweet_rl HumanInteractionEnv.str_dialogue_history."""
    parts = [f"{d['role']}:{d['content']}\n\n\n\n" for d in history]
    return "".join(parts) + "agent:"


def build_agent_messages(
    history: Sequence[Mapping[str, str]],
    *,
    prompt_format: str = "chat",
) -> list[dict[str, str]]:
    """Build OpenAI chat messages for the policy actor (`chat` or `legacy`)."""
    if prompt_format == "chat":
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT}
        ]
        for turn in history:
            msgs.append({"role": str(turn["role"]), "content": str(turn["content"])})
        return msgs
    if prompt_format == "legacy":
        rendered = AGENT_LEGACY_PROMPT.format(
            dialogue_history=format_dialogue_history(history)
        )
        return [{"role": "user", "content": rendered}]
    raise ValueError(
        f"Unsupported prompt_format={prompt_format!r}, expected one of "
        f"{sorted(VALID_PROMPT_FORMATS)}"
    )


def build_user_simulator_messages(
    *,
    problem_description: str,
    hidden_information: str,
    history: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Build the 2-message OpenAI payload for the ColBench human simulator."""
    user_prompt = HUMAN_SIMULATOR_PROMPT.format(
        problem_description=problem_description,
        hidden_information=hidden_information,
        dialogue_history=format_dialogue_history(history),
    )
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_prompt},
    ]


def parse_agent_reply(raw_reply: str) -> tuple[str, bool, str]:
    """Normalize one assistant turn and detect ``I WANT TO ANSWER:``.

    Returns ``(clean_reply, answered_early, answer_code)``.
    """
    reply = raw_reply
    if "OUTPUT:" in reply:
        reply = reply.split("OUTPUT:", 1)[1]
    if "I WANT TO ANSWER:" in reply:
        return reply, True, reply.split("I WANT TO ANSWER:", 1)[1]
    return reply, False, ""


def extract_explicit_answer_tag(raw_reply: str) -> tuple[bool, str]:
    """Match explicit uppercase ``I WANT TO ANSWER:`` header (aligned with ``parse_agent_reply``).

    Returns ``(has_answer_format, trailing_answer_text)`` for format-gated RL
    grading (ensuring Turn-10 unsubmitted drafts, lowercase mismatches, or prose
    questions without an explicit answer tag receive ``0.0`` reward when format
    gating is enabled).
    """
    reply = raw_reply
    if "OUTPUT:" in reply:
        reply = reply.split("OUTPUT:", 1)[1]
    m = ANSWER_TAG_RE.search(reply)
    if m is None:
        return False, ""
    return True, reply[m.end() :]


def _chat_template_kwargs(enable_thinking: bool) -> dict[str, Any]:
    if enable_thinking:
        return {}
    return {"enable_thinking": False}


def encode_initial_chat_prompt(
    tokenizer: PreTrainedTokenizerFast,
    problem_description: str,
    *,
    enable_thinking: bool = False,
) -> list[int]:
    """Tokenize Turn-1 `[system, user]` chat messages with generation prompt."""
    messages = build_agent_messages(
        [{"role": "user", "content": problem_description}],
        prompt_format="chat",
    )
    return list(
        apply_chat_template(
            tokenizer,
            messages,
            tokenize=True,
            add_generation_prompt=True,
            **_chat_template_kwargs(enable_thinking),
        )
    )


def encode_next_user_turn_ids(
    tokenizer: PreTrainedTokenizerFast,
    user_text: str,
    *,
    prev_ended_with_eos: bool,
    enable_thinking: bool = False,
) -> list[int]:
    """Encode the incremental suffix for a new user turn plus assistant prompt.

    Preserves prior assistant token IDs verbatim (strict prefix monotonicity)
    even when `user_text` contains special-token substrings or when the prior
    assistant turn hit `max_new_tokens` without emitting `eos_token_id`.
    """
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id for multi-turn chat RL")
    stub = [{"role": "assistant", "content": "X"}]
    kw = _chat_template_kwargs(enable_thinking)
    stub_ids = list(
        apply_chat_template(
            tokenizer,
            stub,
            tokenize=True,
            add_generation_prompt=False,
            **kw,
        )
    )
    try:
        eos_pos = stub_ids.index(eos_id)
    except ValueError as exc:
        raise RuntimeError(
            f"eos_token_id={eos_id} not found in rendered assistant stub {stub_ids}"
        ) from exc

    extended = [*stub, {"role": "user", "content": user_text}]
    ext_ids = list(
        apply_chat_template(
            tokenizer,
            extended,
            tokenize=True,
            add_generation_prompt=True,
            **kw,
        )
    )
    if ext_ids[: eos_pos + 1] != stub_ids[: eos_pos + 1]:
        raise RuntimeError(
            "Chat template modified prior assistant prefix when appending user turn"
        )
    slice_start = eos_pos + 1 if prev_ended_with_eos else eos_pos
    delta = ext_ids[slice_start:]
    if not delta:
        raise RuntimeError("Empty token delta for appended user turn")
    return delta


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
    test_cases: Mapping[str, str],
    timeout_s: float = 5.0,
) -> tuple[float, bool]:
    """Grade candidate Python function against unit tests in an isolated subprocess.

    Returns ``(pass_frac, strict_pass)``.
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
            "test_cases": dict(test_cases),
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _GRADE_HELPER],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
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


def check_scoring_protocol(
    record: Mapping[str, Any], required: bool, source: object
) -> None:
    """Never count untagged historical evidence as format-gated."""
    if record.get("require_answer_format", False) is not required:
        raise ValueError(
            f"{source}: cached scores incompatible with require_answer_format={required}. Use a separate output directory or the original scoring protocol."
        )


def apply_answer_format_gate(
    pass_frac: float,
    strict_pass: bool,
    *,
    require_answer_format: bool,
    has_answer_format: bool,
) -> tuple[float, bool]:
    """Apply the submission requirement to both unit-test metrics."""
    if require_answer_format and not has_answer_format:
        return 0.0, False
    return float(pass_frac), bool(strict_pass)


def compute_colbench_reward(
    pass_frac: float,
    strict_pass: bool,
    *,
    reward_mode: str = "pass_frac",
    require_answer_format: bool = False,
    has_answer_format: bool = True,
) -> float:
    """Map ``(pass_frac, strict_pass)`` to scalar RL reward with optional format gate.

    When ``require_answer_format=True`` (analogous to ``\\boxed{}`` format gating in
    math RLVR), episodes whose final turn lacks an explicit ``I WANT TO ANSWER:``
    tag receive ``0.0`` reward across the entire trajectory.
    """
    if reward_mode not in VALID_REWARD_MODES:
        raise ValueError(
            f"Unsupported reward_mode={reward_mode!r}, expected one of "
            f"{sorted(VALID_REWARD_MODES)}"
        )
    pass_frac, strict_pass = apply_answer_format_gate(
        pass_frac,
        strict_pass,
        require_answer_format=require_answer_format,
        has_answer_format=has_answer_format,
    )
    if reward_mode == "pass_frac":
        return float(pass_frac)
    return 1.0 if strict_pass else 0.0
