# SPDX-License-Identifier: Apache-2.0
"""Native async multi-turn ColBench-Backend RolloutWorkflow for PPO / UA-PPO.

Calls AReaL's ``InferenceEngine.agenerate`` directly with incremental ChatML
token prefixes (guaranteeing strict prefix monotonicity, exact behavior
``output_logprobs`` / ``output_versions``, and 100% SGLang L1 RadixCache reuse)
while querying local SGLang user simulators asynchronously over ``aiohttp`` and
grading final Python answers in an isolated CPU subprocess via ``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import aiofiles
import aiohttp
import torch
from transformers import PreTrainedTokenizerFast

from examples.colbench.env import (
    HUMAN_RESPONSE_CHAR_LIMIT,
    apply_answer_format_gate,
    build_user_simulator_messages,
    compute_colbench_reward,
    encode_initial_chat_prompt,
    encode_next_user_turn_ids,
    extract_explicit_answer_tag,
    grade_python_solution,
    parse_agent_reply,
)
from examples.colbench.gigpo import encode_observations
from examples.tau2.user_memory import UserPoolEntry, normalize_user_pool

from areal import workflow_context
from areal.api import InferenceEngine, ModelRequest, RolloutWorkflow
from areal.api.cli_args import GenerationHyperparameters
from areal.utils import logging, stats_tracker
from areal.utils.hf_utils import load_hf_tokenizer

logger = logging.getLogger("ColBenchWorkflow")


def strip_provider_prefix(model_name: str) -> str:
    """Strip optional LiteLLM ``openai/`` prefix for direct SGLang HTTP calls."""
    raw = str(model_name).strip()
    if raw.startswith("openai/"):
        return raw[len("openai/") :]
    return raw


def build_openai_chat_payload(
    *,
    user_llm: str,
    messages: list[dict[str, str]],
    user_llm_args: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a direct OpenAI-compatible ``/v1/chat/completions`` JSON body."""
    payload: dict[str, Any] = {
        "model": strip_provider_prefix(user_llm),
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 256,
    }
    if user_llm_args:
        for key, val in user_llm_args.items():
            if key == "extra_body":
                if isinstance(val, Mapping):
                    for ek, ev in val.items():
                        payload[str(ek)] = ev
            elif val is not None:
                payload[str(key)] = val
    return payload


CRITIC_REFERENCE_HEADER = (
    "Privileged context for value estimation. The Python code below is the hidden"
    " reference solution given to the simulated user of this conversation to answer"
    " the assistant's clarification questions. The assistant never sees this code."
    " Use it to estimate how likely the conversation is to end with a solution that"
    " passes all unit tests, and to tell whether later user answers and assistant"
    " drafts follow or deviate from this reference."
)


def render_critic_reference_prefix(ground_truth: str) -> str:
    """Format hidden ground-truth reference when ``critic_user_scenario=True``."""
    body = ground_truth.strip()
    if not body:
        return ""
    return (
        "<|im_start|>system\n<user_hidden_reference>\n"
        + CRITIC_REFERENCE_HEADER
        + "\n\n"
        + body
        + "\n</user_hidden_reference><|im_end|>\n"
    )


class ColBenchRolloutWorkflow(RolloutWorkflow):
    """Multi-turn ColBench-Backend interactive Python coding workflow."""

    def __init__(
        self,
        *,
        econfig: Mapping[str, Any],
        gconfig: GenerationHyperparameters | Mapping[str, Any],
        tokenizer_path: str | PreTrainedTokenizerFast,
        evaluation: bool = False,
        critic_user_scenario: bool = False,
        gigpo: bool = False,
        dump_dir: str | None = None,
    ) -> None:
        self.econfig = dict(econfig)
        self.evaluation = bool(evaluation)
        self.critic_user_scenario = bool(critic_user_scenario) and not self.evaluation
        self.gigpo = gigpo and not self.evaluation
        self.dump_dir = dump_dir

        if isinstance(tokenizer_path, str):
            self.tokenizer = load_hf_tokenizer(tokenizer_path)
        else:
            self.tokenizer = tokenizer_path

        if isinstance(gconfig, GenerationHyperparameters):
            base_gconfig = gconfig
        else:
            base_gconfig = GenerationHyperparameters(**dict(gconfig))
        self.gconfig = base_gconfig.new_with_stop_and_pad_token_ids(self.tokenizer)

        self.max_steps = int(self.econfig.get("max_steps", 10))
        self.max_completion_tokens = int(
            self.econfig.get("max_completion_tokens", self.gconfig.max_new_tokens)
        )
        self.context_window_tokens = int(
            self.econfig.get("context_window_tokens", 16384)
        )
        self.enable_thinking = bool(self.econfig.get("enable_thinking", False))
        self.reward_mode = str(self.econfig.get("reward_mode", "pass_frac"))
        self.require_answer_format = bool(
            self.econfig.get("require_answer_format", True)
        )
        self.prompt_format = str(self.econfig.get("prompt_format", "chat"))
        if self.prompt_format != "chat":
            raise ValueError(
                f"ColBenchRolloutWorkflow requires prompt_format='chat' for prefix-monotonic RL, got {self.prompt_format!r}"
            )
        self.human_char_limit = int(
            self.econfig.get("human_response_char_limit", HUMAN_RESPONSE_CHAR_LIMIT)
        )
        self.unit_test_timeout = float(self.econfig.get("unit_test_timeout", 5.0))
        self.user_num_retries = int(self.econfig.get("user_llm_num_retries", 4))
        self.user_request_timeout = float(
            self.econfig.get("user_llm_request_timeout", 120.0)
        )
        self.user_sampling = str(self.econfig.get("user_sampling", "stratified"))
        self.user_pool: list[UserPoolEntry] = (
            []
            if self.evaluation
            else normalize_user_pool(self.econfig.get("user_pool"))
        )

    def _resolve_episode_user(self, data: Mapping[str, Any]) -> tuple[int, str, dict]:
        """Select the user simulator route for this episode."""
        if self.user_pool:
            raw_uid = int(data.get("user_id", 0))
            if self.user_sampling == "group_mixed":
                sample_idx = int(getattr(workflow_context.get(), "sample_idx", 0) or 0)
                uid = (raw_uid + sample_idx) % len(self.user_pool)
            else:
                uid = raw_uid % len(self.user_pool)
            entry = self.user_pool[uid]
            return (
                uid,
                entry.name,
                {
                    "user_llm": entry.user_llm,
                    "base_url": entry.user_llm_base_url,
                    "api_key_env": entry.user_llm_api_key_env,
                    "llm_args": entry.user_llm_args,
                },
            )
        return (
            0,
            "default_user",
            {
                "user_llm": str(self.econfig["user_llm"]),
                "base_url": str(self.econfig["user_llm_base_url"]),
                "api_key_env": str(
                    self.econfig.get("user_llm_api_key_env", "TAU2_LOCAL_USER_API_KEY")
                ),
                "llm_args": dict(self.econfig.get("user_llm_args") or {}),
            },
        )

    async def _query_user_simulator(
        self,
        *,
        route: Mapping[str, Any],
        problem_description: str,
        hidden_information: str,
        history: list[dict[str, str]],
    ) -> tuple[str, int]:
        """Query the OpenAI-compatible user simulator asynchronously via aiohttp."""
        messages = build_user_simulator_messages(
            problem_description=problem_description,
            hidden_information=hidden_information,
            history=history,
        )
        payload = build_openai_chat_payload(
            user_llm=str(route["user_llm"]),
            messages=messages,
            user_llm_args=route.get("llm_args"),
        )
        api_key = os.environ.get(str(route["api_key_env"]), "").strip() or "EMPTY"
        url = f"{str(route['base_url']).rstrip('/')}/v1/chat/completions"
        if url.endswith("/v1/v1/chat/completions"):
            url = f"{str(route['base_url']).rstrip('/')}/chat/completions"

        session = await workflow_context.get_aiohttp_session()
        req_timeout = aiohttp.ClientTimeout(total=self.user_request_timeout)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        last_exc: Exception | None = None
        attempts = max(1, self.user_num_retries + 1)
        for attempt in range(attempts):
            try:
                async with session.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=req_timeout,
                ) as resp:
                    text_body = await resp.text()
                    if resp.status != 200:
                        raise RuntimeError(
                            f"HTTP {resp.status} from user simulator {url}: "
                            f"{text_body[:300]}"
                        )
                    body = json.loads(text_body)
                    choices = body.get("choices") or [{}]
                    msg = choices[0].get("message") or {}
                    content = str(msg.get("content") or "")
                    usage = body.get("usage") or {}
                    comp_toks = int(usage.get("completion_tokens") or 0)
                    return content, comp_toks
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(1.0 * (attempt + 1), 5.0))
        raise RuntimeError(
            f"User simulator request failed after {attempts} attempts on {url}: {last_exc}"
        ) from last_exc

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        problem_desc = str(data["problem_description"])
        hidden_info = str(data["ground_truth"])
        raw_tests = data["test_cases"]
        test_cases = (
            json.loads(raw_tests) if isinstance(raw_tests, str) else dict(raw_tests)
        )
        task_id = int(data.get("task_id", 0))

        user_id, user_name, user_route = self._resolve_episode_user(data)

        seq: list[int] = []
        logprobs: list[float] = []
        loss_mask: list[int] = []
        versions: list[int] = []
        turn_ids: list[int] = []

        history: list[dict[str, str]] = [{"role": "user", "content": problem_desc}]
        input_ids = encode_initial_chat_prompt(
            self.tokenizer,
            problem_desc,
            enable_thinking=self.enable_thinking,
        )

        eos_id = self.tokenizer.eos_token_id
        steps_taken = 0
        asst_tokens = 0
        user_tokens = 0
        user_chars = 0
        empty_asst = False
        answered_early = False
        has_answer_format = False
        context_limit_hit = False
        answer_code = ""

        for step_idx in range(1, self.max_steps + 1):
            remaining = self.context_window_tokens - len(input_ids)
            if remaining <= 16:
                context_limit_hit = True
                break
            turn_max_new = min(self.max_completion_tokens, remaining)
            req = ModelRequest(
                rid=uuid.uuid4().hex,
                input_ids=input_ids,
                gconfig=self.gconfig.new(n_samples=1, max_new_tokens=turn_max_new),
                tokenizer=self.tokenizer,
            )
            resp = await engine.agenerate(req)
            steps_taken = step_idx

            input_len = len(resp.input_tokens) - len(seq)
            if input_len < 0 or (len(seq) > 0 and resp.input_tokens[: len(seq)] != seq):
                raise RuntimeError(
                    f"Non-monotonic token prefix at turn {step_idx} "
                    f"(len(seq)={len(seq)}, len(input_tokens)={len(resp.input_tokens)})"
                )
            seq += resp.input_tokens[len(seq) :] + resp.output_tokens
            logprobs += [0.0] * input_len + list(resp.output_logprobs)
            loss_mask += [0] * input_len + [1] * resp.output_len
            versions += [-1] * input_len + list(resp.output_versions)
            turn_ids += [-1] * input_len + [step_idx - 1] * resp.output_len
            asst_tokens += int(resp.output_len)

            # Decode assistant turn without trailing EOS/pad special tokens.
            content_toks = list(resp.output_tokens)
            if content_toks and eos_id is not None and content_toks[-1] == eos_id:
                content_toks = content_toks[:-1]
                ended_with_eos = True
            else:
                ended_with_eos = False
            raw_reply = self.tokenizer.decode(content_toks, skip_special_tokens=False)
            reply, is_final, extracted_answer = parse_agent_reply(raw_reply)
            if not reply.strip():
                empty_asst = True
            history.append({"role": "assistant", "content": reply})

            if is_final:
                answered_early = True
                has_answer_format = True
                answer_code = extracted_answer
                break
            if step_idx >= self.max_steps:
                tag_ok, tag_code = extract_explicit_answer_tag(raw_reply)
                has_answer_format = tag_ok
                answer_code = tag_code if tag_ok else reply
                break

            u_reply, u_comp_t = await self._query_user_simulator(
                route=user_route,
                problem_description=problem_desc,
                hidden_information=hidden_info,
                history=history,
            )
            user_tokens += u_comp_t
            u_trunc = u_reply[: self.human_char_limit]
            user_chars += len(u_trunc)
            history.append({"role": "user", "content": u_trunc})

            delta_ids = encode_next_user_turn_ids(
                self.tokenizer,
                u_trunc,
                prev_ended_with_eos=ended_with_eos,
                enable_thinking=self.enable_thinking,
            )
            input_ids = seq + delta_ids

        if not seq:
            raise RuntimeError(
                f"Task {task_id} initial prompt ({len(input_ids)} tokens) exceeded "
                f"context_window_tokens={self.context_window_tokens}"
            )

        raw_pass_frac, raw_strict_pass = await asyncio.to_thread(
            grade_python_solution,
            hidden_info,
            answer_code,
            test_cases,
            self.unit_test_timeout,
        )
        pass_frac, strict_pass = apply_answer_format_gate(
            raw_pass_frac,
            raw_strict_pass,
            require_answer_format=self.require_answer_format,
            has_answer_format=has_answer_format,
        )
        reward = compute_colbench_reward(
            pass_frac, strict_pass, reward_mode=self.reward_mode
        )
        strict_val = 1.0 if strict_pass else 0.0
        format_valid_val = 1.0 if has_answer_format else 0.0
        format_zeroed_val = (
            1.0
            if (
                self.require_answer_format
                and not has_answer_format
                and raw_pass_frac > 0
            )
            else 0.0
        )
        hit_max_steps = 0.0 if answered_early else 1.0
        empty_val = 1.0 if empty_asst else 0.0

        scope = workflow_context.stat_scope()
        tracker = stats_tracker.get(scope)
        scalar_metrics: dict[str, float] = {
            "reward": float(reward),
            "pass_frac": float(pass_frac),
            "strict_pass": strict_val,
            "raw_pass_frac": float(raw_pass_frac),
            "raw_strict_pass": float(raw_strict_pass),
            "format_valid": format_valid_val,
            "format_zeroed": format_zeroed_val,
            "num_turns": float(steps_taken),
            "hit_max_steps": hit_max_steps,
            "empty_asst": empty_val,
            "context_limit_hit": 1.0 if context_limit_hit else 0.0,
            "asst_tokens": float(asst_tokens),
            "user_tokens": float(user_tokens),
            "user_chars": float(user_chars),
        }
        if self.user_pool:
            scalar_metrics[f"user_{user_name}/reward"] = float(reward)
            scalar_metrics[f"user_{user_name}/pass_frac"] = float(pass_frac)
            scalar_metrics[f"user_{user_name}/strict_pass"] = strict_val
            scalar_metrics[f"user_{user_name}/raw_pass_frac"] = float(raw_pass_frac)
            scalar_metrics[f"user_{user_name}/raw_strict_pass"] = float(raw_strict_pass)
            scalar_metrics[f"user_{user_name}/format_valid"] = format_valid_val
            scalar_metrics[f"user_{user_name}/num_turns"] = float(steps_taken)
            scalar_metrics[f"user_{user_name}/asst_tokens"] = float(asst_tokens)
        tracker.scalar(**scalar_metrics)

        if self.dump_dir:
            dump_root = Path(self.dump_dir)
            dump_root.mkdir(parents=True, exist_ok=True)
            rec_file = dump_root / f"task{task_id}_{uuid.uuid4().hex[:8]}.json"
            record = {
                "task_id": task_id,
                "user_id": user_id,
                "user_name": user_name,
                "reward": float(reward),
                "reward_mode": self.reward_mode,
                "require_answer_format": self.require_answer_format,
                "has_answer_format": has_answer_format,
                "pass_frac": float(pass_frac),
                "strict_pass": strict_val,
                "raw_pass_frac": float(raw_pass_frac),
                "raw_strict_pass": float(raw_strict_pass),
                "steps": steps_taken,
                "answered_early": answered_early,
                "empty_asst": empty_asst,
                "context_limit_hit": context_limit_hit,
                "asst_tokens": asst_tokens,
                "user_chars": user_chars,
                "dialogue_history": history,
            }
            async with aiofiles.open(rec_file, "w", encoding="utf-8") as fh:
                await fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        res: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(seq, dtype=torch.int32),
            "logprobs": torch.tensor(logprobs, dtype=torch.float32),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.int32),
            "versions": torch.tensor(versions, dtype=torch.int32),
            "turn_ids": torch.tensor(turn_ids, dtype=torch.int32),
            "rewards": torch.tensor(float(reward), dtype=torch.float32),
            "attention_mask": torch.ones(len(seq), dtype=torch.bool),
            "user_id": torch.tensor(user_id, dtype=torch.long),
            "ep_zero_write": torch.tensor(hit_max_steps, dtype=torch.float32),
            "ep_empty_msg": torch.tensor(empty_val, dtype=torch.float32),
            "ep_non_stop": torch.tensor(hit_max_steps, dtype=torch.float32),
        }
        if self.gigpo:
            # Context exhaustion can leave a final user message with no action.
            res["gigpo_observations"] = encode_observations(
                [
                    message["content"]
                    for message in history
                    if message["role"] == "user"
                ][:steps_taken]
            )
        if self.critic_user_scenario:
            ref_ids = self.tokenizer.encode(
                render_critic_reference_prefix(hidden_info),
                add_special_tokens=False,
            )
            if ref_ids:
                res["critic_prefix_input_ids"] = torch.tensor(ref_ids, dtype=torch.long)
                res["critic_prefix_lengths"] = torch.tensor(
                    len(ref_ids), dtype=torch.long
                )

        return {k: v.unsqueeze(0) for k, v in res.items()}
