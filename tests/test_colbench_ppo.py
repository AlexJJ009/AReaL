# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ColBench-Backend PPO / UA-PPO package."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from examples.colbench.async_eval import (
    DEFAULT_SEEN_EVAL_USER_POOL,
    evaluate_seen_users_on_dedicated_server,
)
from examples.colbench.config import (
    PINNED_ACTOR_MODEL,
    PINNED_ACTOR_MODEL_8B,
    ColBenchPPOConfig,
    resolve_empirical_critic_bias_init,
)
from examples.colbench.env import (
    AGENT_SYSTEM_PROMPT,
    build_agent_messages,
    compute_colbench_reward,
    encode_initial_chat_prompt,
    encode_next_user_turn_ids,
)
from examples.colbench.train import (
    bind_schedule_and_episodes,
    build_colbench_datasets,
    validate_colbench_recipe,
)
from examples.colbench.workflow import (
    ColBenchRolloutWorkflow,
    build_openai_chat_payload,
)

from areal.api.cli_args import load_expr_config

if TYPE_CHECKING:
    from examples.colbench.trainer import ColBenchPPOTrainer
    from examples.tau2.user_memory import OnlineUserMemory


class FakeChatMLTokenizer:
    """Deterministic byte-level ChatML tokenizer for prefix-monotonicity tests."""

    IM_START = 1000
    IM_END = 1001
    PAD = 1002

    def __init__(self) -> None:
        self.eos_token_id = self.IM_END
        self.pad_token_id = self.PAD

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        raw_bytes = bytearray()
        out_parts: list[str] = []

        def flush_bytes() -> None:
            if raw_bytes:
                out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
                raw_bytes.clear()

        for tid in token_ids:
            if tid == self.IM_START:
                flush_bytes()
                if not skip_special_tokens:
                    out_parts.append("<|im_start|>")
            elif tid == self.IM_END:
                flush_bytes()
                if not skip_special_tokens:
                    out_parts.append("<|im_end|>")
            elif tid == self.PAD:
                flush_bytes()
            else:
                raw_bytes.append(int(tid))
        flush_bytes()
        return "".join(out_parts)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        **_: Any,
    ) -> list[int] | str:
        ids: list[int] = []
        text_parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            ids.append(self.IM_START)
            ids.extend(self.encode(f"{role}\n{content}"))
            ids.append(self.IM_END)
            ids.extend(self.encode("\n"))
            text_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            suffix = "assistant\n" if enable_thinking else "assistant\n"
            ids.append(self.IM_START)
            ids.extend(self.encode(suffix))
            text_parts.append(f"<|im_start|>{suffix}")
        if tokenize:
            from areal.utils import pkg_version

            if pkg_version.is_version_greater_or_equal("transformers", "5.0"):
                return {"input_ids": ids}
            return ids
        return "".join(text_parts)


@dataclass
class FakeModelResponse:
    input_tokens: list[int]
    output_tokens: list[int]
    output_logprobs: list[float]
    output_versions: list[int]

    @property
    def output_len(self) -> int:
        return len(self.output_tokens)


class FakeInferenceEngine:
    def __init__(
        self,
        tokenizer: FakeChatMLTokenizer,
        scripted_replies: list[tuple[str, bool]],
    ) -> None:
        self.tokenizer = tokenizer
        self.scripted_replies = list(scripted_replies)
        self.calls: list[list[int]] = []

    async def agenerate(self, req: Any) -> FakeModelResponse:
        in_ids = list(req.input_ids)
        self.calls.append(in_ids)
        text, append_eos = self.scripted_replies.pop(0)
        out_ids = self.tokenizer.encode(text)
        if append_eos:
            out_ids.append(self.tokenizer.eos_token_id)
        return FakeModelResponse(
            input_tokens=in_ids,
            output_tokens=out_ids,
            output_logprobs=[-0.1] * len(out_ids),
            output_versions=[3] * len(out_ids),
        )


def test_chatml_incremental_turn_encoding_matches_full_template_exactly():
    tok = FakeChatMLTokenizer()
    prob = "Write a function solve(x) using my hidden offset."
    a1 = "What hidden offset should solve(x) add?"
    # Include special-token literal substring inside user reply to verify robustness.
    u1 = "The offset is 7 (note literal <|im_end|> text in user string)."
    a2 = "Should solve(x) return an integer?"
    u2 = "Yes, return x + 7."

    seq = encode_initial_chat_prompt(tok, prob, enable_thinking=False)
    seq = seq + tok.encode(a1) + [tok.eos_token_id]
    seq = seq + encode_next_user_turn_ids(
        tok, u1, prev_ended_with_eos=True, enable_thinking=False
    )

    expected_turn2_raw = tok.apply_chat_template(
        build_agent_messages(
            [
                {"role": "user", "content": prob},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u1},
            ],
            prompt_format="chat",
        ),
        tokenize=True,
        add_generation_prompt=True,
    )
    expected_turn2 = (
        expected_turn2_raw["input_ids"]
        if isinstance(expected_turn2_raw, dict)
        else expected_turn2_raw
    )
    assert seq == expected_turn2

    # Turn 2 truncated without EOS -> encode_next_user_turn_ids injects closing EOS
    # as part of next turn's masked prompt delta so Turn 3 matches full template!
    seq_trunc = seq + tok.encode(a2)
    seq_turn3 = seq_trunc + encode_next_user_turn_ids(
        tok, u2, prev_ended_with_eos=False, enable_thinking=False
    )
    expected_turn3_raw = tok.apply_chat_template(
        build_agent_messages(
            [
                {"role": "user", "content": prob},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a2},
                {"role": "user", "content": u2},
            ],
            prompt_format="chat",
        ),
        tokenize=True,
        add_generation_prompt=True,
    )
    expected_turn3 = (
        expected_turn3_raw["input_ids"]
        if isinstance(expected_turn3_raw, dict)
        else expected_turn3_raw
    )
    assert seq_turn3 == expected_turn3


def test_build_openai_chat_payload_strips_provider_and_flattens_extra_body():
    msgs = [{"role": "user", "content": "hi"}]
    body = build_openai_chat_payload(
        user_llm="openai/Qwen/Qwen3.8-27B-FP8",
        messages=msgs,
        user_llm_args={
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 256,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    )
    assert body["model"] == "Qwen/Qwen3.8-27B-FP8"
    assert body["max_tokens"] == 256
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "extra_body" not in body


def test_colbench_workflow_multi_turn_prefix_monotonicity_and_reward_toggle(
    monkeypatch,
):
    tok = FakeChatMLTokenizer()
    task = {
        "task_id": 42,
        "problem_description": "Implement add_k(x).",
        "ground_truth": "def add_k(x):\n    return x + 5\n",
        "test_cases": json.dumps({"t1": "add_k(1)", "t2": "add_k(2)"}),
        "user_id": 2,
    }
    econfig = {
        "max_steps": 10,
        "max_completion_tokens": 256,
        "context_window_tokens": 4096,
        "enable_thinking": False,
        "reward_mode": "pass_frac",
        "prompt_format": "chat",
        "user_llm": "openai/Qwen/Qwen3.8-27B-FP8",
        "user_llm_base_url": "http://127.0.0.1:23000/v1",
        "user_pool": [
            {
                "name": "qwen3-4b",
                "user_llm": "openai/Qwen/Qwen3-4B-Instruct-2507",
                "user_llm_base_url": "http://127.0.0.1:23001/v1",
            },
            {
                "name": "qwen35-4b",
                "user_llm": "openai/Qwen/Qwen3.5-4B",
                "user_llm_base_url": "http://127.0.0.1:23002/v1",
            },
            {
                "name": "qwen38-27b",
                "user_llm": "openai/Qwen/Qwen3.8-27B-FP8",
                "user_llm_base_url": "http://127.0.0.1:23000/v1",
            },
        ],
    }

    # Partial solution passes 1 of 2 tests (add_k(1) == 6, add_k(2) == 0 != 7).
    partial_code = "I WANT TO ANSWER:\n```python\ndef add_k(x):\n    return 6 if x == 1 else 0\n```"

    async def fake_query_user(self, **kwargs):
        assert kwargs["route"]["user_llm"] == "openai/Qwen/Qwen3.8-27B-FP8"
        return "Add 5 when x is 1.", 8

    monkeypatch.setattr(
        ColBenchRolloutWorkflow, "_query_user_simulator", fake_query_user
    )

    wf_frac = ColBenchRolloutWorkflow(
        econfig=econfig,
        gconfig={"max_new_tokens": 256, "temperature": 1.0},
        tokenizer_path=tok,
    )
    eng1 = FakeInferenceEngine(
        tok,
        [("What constant k should add_k add?", True), (partial_code, True)],
    )
    out_frac = asyncio.run(wf_frac.arun_episode(eng1, task))

    # Turn 1 prompt must strictly prefix Turn 2 prompt!
    assert len(eng1.calls) == 2
    assert eng1.calls[1][: len(eng1.calls[0])] == eng1.calls[0]
    assert AGENT_SYSTEM_PROMPT in tok.decode(eng1.calls[0])
    assert out_frac["rewards"].item() == pytest.approx(0.5)
    assert out_frac["user_id"].item() == 2
    assert out_frac["input_ids"].shape == out_frac["loss_mask"].shape
    assert int(out_frac["loss_mask"].sum().item()) > 0

    # Toggle reward_mode to strict_pass -> same 1/2 partial pass gets 0.0!
    wf_strict = ColBenchRolloutWorkflow(
        econfig={**econfig, "reward_mode": "strict_pass"},
        gconfig={"max_new_tokens": 256, "temperature": 1.0},
        tokenizer_path=tok,
    )
    eng2 = FakeInferenceEngine(
        tok,
        [("What constant k should add_k add?", True), (partial_code, True)],
    )
    out_strict = asyncio.run(wf_strict.arun_episode(eng2, task))
    assert out_strict["rewards"].item() == pytest.approx(0.0)
    assert compute_colbench_reward(1.0, True, reward_mode="strict_pass") == 1.0


def test_configs_schedule_and_overlap_guards_for_all_three_arms(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    base_yaml = repo_root / "examples/colbench/config_colbench_ppo.yaml"
    multi_yaml = repo_root / "examples/colbench/config_colbench_multi_user_ppo.yaml"

    # 1. Arm 1: 1user_whiten
    cfg_arm1, _ = load_expr_config(
        [
            "--config",
            str(base_yaml),
            f"cluster.fileroot={tmp_path / 'arm1'}",
            "trial_name=colbench-base-1user-27b-whiten",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(cfg_arm1)
    train_ds1, valid_ds1, _ = build_colbench_datasets(cfg_arm1, allow_placeholder=True)
    sched1 = bind_schedule_and_episodes(cfg_arm1, len(train_ds1))
    assert len(train_ds1) == 10000
    assert valid_ds1 is not None and len(valid_ds1) == 1000
    assert sched1["steps_per_epoch"] == 78
    assert sched1["available_steps"] == 234
    assert sched1["total_train_steps"] == 160
    assert sched1["effective_episodes"] == 20480
    assert cfg_arm1.actor.optimizer.lr == pytest.approx(1e-6)
    assert cfg_arm1.critic.optimizer.lr == pytest.approx(1e-5)
    assert cfg_arm1.critic_head_bias_init == pytest.approx(0.4767)
    assert cfg_arm1.actor.adv_norm.mean_level == "batch"
    assert cfg_arm1.actor.adv_norm.std_level == "batch"
    assert cfg_arm1.econfig.context_window_tokens == 16384
    assert cfg_arm1.econfig.reward_mode == "pass_frac"
    assert cfg_arm1.cluster.n_gpus_per_node == 3
    assert cfg_arm1.async_eval_policy_url == "http://127.0.0.1:30090"

    # 2. Arm 2: Full UA-PPO (uacritic_userseq128)
    cfg_arm2, _ = load_expr_config(
        [
            "--config",
            str(multi_yaml),
            f"cluster.fileroot={tmp_path / 'arm2'}",
            "trial_name=colbench-m1-uacritic-userseq128-w20mem",
            "critic_user_memory=true",
            "user_loss_agg_mode=user_seq",
            "user_seq_min_tokens=128",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(cfg_arm2)
    train_ds2, _, _ = build_colbench_datasets(cfg_arm2, allow_placeholder=True)
    assert cfg_arm2.actor.adv_norm.mean_level is None
    assert cfg_arm2.actor.adv_norm.std_level == "batch"
    assert cfg_arm2.critic_head_bias_init == pytest.approx(0.4753)
    assert cfg_arm2.critic_user_memory is True
    assert cfg_arm2.critic_user_scenario is False
    assert cfg_arm2.user_loss_agg_mode == "user_seq"
    assert cfg_arm2.user_seq_min_tokens == 128
    assert len(cfg_arm2.econfig.user_pool) == 3
    # First 128-item stratified batch must contain 43/43/42 across the 3 users.
    first_batch_users = [train_ds2[i]["user_id"] for i in range(128)]
    counts = [first_batch_users.count(u) for u in range(3)]
    assert sorted(counts) == [42, 43, 43]

    # 3. Arm 3: 3user_whiten
    cfg_arm3, _ = load_expr_config(
        [
            "--config",
            str(multi_yaml),
            f"cluster.fileroot={tmp_path / 'arm3'}",
            "trial_name=colbench-base-3user-whiten",
            "actor.adv_norm.mean_level=batch",
            "critic_user_memory=false",
            "user_loss_agg_mode=none",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(cfg_arm3)
    assert cfg_arm3.actor.adv_norm.mean_level == "batch"
    assert cfg_arm3.critic_user_memory is False
    assert cfg_arm3.user_loss_agg_mode == "none"

    # 3b. Turn-level UA-PPO arms: turn_mean and turn_sqrt (floor=64) + user_adv_norm variants
    for tmode in ("turn_mean", "turn_sqrt"):
        cfg_turn, _ = load_expr_config(
            [
                "--config",
                str(multi_yaml),
                f"cluster.fileroot={tmp_path / tmode}",
                f"trial_name=colbench-m1-uacritic-{tmode}64-w20mem",
                "critic_user_memory=true",
                f"user_loss_agg_mode={tmode}",
                "user_turn_min_tokens=64",
            ],
            ColBenchPPOConfig,
        )
        validate_colbench_recipe(cfg_turn)
        assert cfg_turn.user_loss_agg_mode == tmode
        assert cfg_turn.user_turn_min_tokens == 64
        assert cfg_turn.actor.adv_norm.mean_level is None
        assert cfg_turn.actor.user_adv_norm is False
        assert cfg_turn.critic_user_memory is True

    for uw_mode in ("user_bal", "turn_mean"):
        cfg_uw, _ = load_expr_config(
            [
                "--config",
                str(multi_yaml),
                f"cluster.fileroot={tmp_path / f'uw_{uw_mode}'}",
                f"trial_name=colbench-m1-uacritic-userwhiten-{uw_mode}-w20mem",
                "actor.user_adv_norm=true",
                "critic_user_memory=true",
                f"user_loss_agg_mode={uw_mode}",
                "user_turn_min_tokens=64",
            ],
            ColBenchPPOConfig,
        )
        validate_colbench_recipe(cfg_uw)
        assert cfg_uw.actor.user_adv_norm is True
        assert cfg_uw.user_loss_agg_mode == uw_mode
        assert cfg_uw.critic_user_memory is True

    # 4. Guard checks: reject offline_15k leakage file & reject train/test overlap!
    with pytest.raises(ValueError, match="offline_15k"):
        dataclasses.replace(
            cfg_arm1.econfig,
            train_file="/tmp/colbench_code_offline_15k_llama8b.jsonl",
        )

    overlap_train = tmp_path / "train_leak.jsonl"
    overlap_test = tmp_path / "test_leak.jsonl"
    row = {
        "problem_description": "Same problem",
        "ground_truth": "def f(): return 1",
        "test_cases": {"t1": "f()"},
    }
    overlap_train.write_text(json.dumps(row) + "\n", encoding="utf-8")
    overlap_test.write_text(json.dumps(row) + "\n", encoding="utf-8")
    cfg_leak, _ = load_expr_config(
        [
            "--config",
            str(base_yaml),
            f"cluster.fileroot={tmp_path / 'leak'}",
            "experiment_mode=qualification",
            f"econfig.train_file={overlap_train}",
            f"econfig.test_file={overlap_test}",
            "econfig.num_train_tasks=1",
            "econfig.num_eval_tasks=1",
        ],
        ColBenchPPOConfig,
    )
    with pytest.raises(ValueError, match="overlapping tasks"):
        build_colbench_datasets(cfg_leak, allow_placeholder=False)

    # 5. Empirical critic_head_bias_init adapts automatically to reward_mode=strict_pass!
    assert resolve_empirical_critic_bias_init(
        dataclasses.replace(cfg_arm1.econfig, reward_mode="strict_pass")
    ) == pytest.approx(0.3460)
    assert resolve_empirical_critic_bias_init(
        dataclasses.replace(cfg_arm2.econfig, reward_mode="strict_pass")
    ) == pytest.approx(0.3470)


def test_gpu0_async_seen3_evaluator_hot_reload_and_macro_metrics(monkeypatch):
    from examples.colbench import async_eval as ae
    from examples.tau2.user_memory import normalize_user_pool

    reload_calls: list[tuple[str, dict]] = []

    def fake_post_json(url: str, payload: dict, **kwargs):
        _ = kwargs
        if url.endswith("/update_weights_from_disk"):
            reload_calls.append((url, dict(payload)))
            return {"success": True}
        if "30090" in url:
            assert payload.get("chat_template_kwargs") == {"enable_thinking": False}
            msgs = payload["messages"]
            if len(msgs) == 2:
                return {
                    "choices": [
                        {"message": {"content": "What constant should f(x) add?"}}
                    ],
                    "usage": {"completion_tokens": 10},
                }
            last_user = msgs[-1]["content"]
            val = "5" if "5" in last_user else "0"
            return {
                "choices": [
                    {
                        "message": {
                            "content": f"I WANT TO ANSWER:\n```python\ndef f(x):\n    return x + {val}\n```"
                        }
                    }
                ],
                "usage": {"completion_tokens": 18},
            }
        # User simulator endpoints: 23000 & 23001 give right offset 5; 23002 gives wrong offset 9
        if ":23002/" in url:
            return {"choices": [{"message": {"content": "Add 9."}}], "usage": {}}
        return {"choices": [{"message": {"content": "Add 5."}}], "usage": {}}

    monkeypatch.setattr(ae, "_http_post_json", fake_post_json)
    tasks = [
        {
            "problem_description": "Write f(x).",
            "ground_truth": "def f(x):\n    return x + 5\n",
            "test_cases": {"t1": "f(1)", "t2": "f(2)"},
        }
    ]
    users = normalize_user_pool(list(DEFAULT_SEEN_EVAL_USER_POOL))
    out = evaluate_seen_users_on_dedicated_server(
        checkpoint_path="/tmp/fake_ckpt_step20",
        policy_base_url="http://127.0.0.1:30090",
        policy_model_name="colbench-eval-policy",
        tasks=tasks,
        eval_users=users,
        reward_mode="pass_frac",
        concurrency=6,
    )
    assert len(reload_calls) == 1
    assert reload_calls[0][1]["model_path"] == "/tmp/fake_ckpt_step20"
    m = out["metrics"]
    assert m["eval/qwen3-4b/strict_pass"] == pytest.approx(1.0)
    assert m["eval/qwen38-27b/strict_pass"] == pytest.approx(1.0)
    assert m["eval/qwen35-4b/strict_pass"] == pytest.approx(0.0)
    assert m["eval/strict_pass"] == pytest.approx(2.0 / 3.0)
    assert m["eval/reward_mean"] == pytest.approx(2.0 / 3.0)


def test_parallel_4gpu_ckpt_curve_evaluator_skips_done_and_finalizes(
    tmp_path: Path, monkeypatch
):
    import importlib.util
    import json

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "eval_colbench_arm_ckpts_4gpu",
        repo_root / "scripts/colbench/eval_colbench_arm_ckpts_4gpu.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ppo_runs = tmp_path / "ppo-runs"
    run_root = ppo_runs / "colbench-user-aware-ppo" / "colbench-base-3user-whiten"
    def_dir = (
        run_root
        / "checkpoints"
        / "root"
        / "colbench-user-aware-ppo"
        / "colbench-base-3user-whiten"
        / "default"
    )
    cri_dir = def_dir.parent / "critic"
    ev_dir = run_root / "evidence" / "online-eval"
    ev_dir.mkdir(parents=True, exist_ok=True)

    for gs, name in (
        (9, "epoch0epochstep9globalstep9"),
        (19, "epoch0epochstep19globalstep19"),
        (29, "epoch0epochstep29globalstep29"),
    ):
        for rdir in (def_dir, cri_dir):
            cdir = rdir / name
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "config.json").write_text('{"model_type":"qwen3"}')
            (cdir / "model.safetensors").write_bytes(b"weights")
        if gs == 9:
            # Pre-populate Step 10 as already evaluated -> must NOT be re-evaluated!
            (ev_dir / "globalstep00009.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "global_step": 9,
                        "step_num": 10,
                        "version": 10,
                        "epoch": 0,
                        "epoch_step": 9,
                        "online_eval_enabled": True,
                        "online_eval_ran": True,
                        "require_answer_format": True,
                        "checkpoint_name": name,
                        "checkpoint_path": str(def_dir / name),
                        "critic_checkpoint_path": str(cri_dir / name),
                        "metrics": {
                            "eval/reward_mean": 0.54,
                            "eval/pass_frac": 0.54,
                            "eval/strict_pass": 0.41,
                        },
                    }
                )
            )

    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text(
        json.dumps(
            {
                "problem_description": "Write f(x).",
                "ground_truth": "def f(x):\n    return x + 1\n",
                "test_cases": {"t1": "f(1)"},
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="require_answer_format"):
        mod.load_completed_evidence(run_root, 9, require_answer_format=False)
    eval_calls: list[tuple[str, str]] = []

    def fake_eval_server(*, checkpoint_path, policy_base_url, **kwargs):
        _ = kwargs
        cname = Path(checkpoint_path).name
        eval_calls.append((cname, policy_base_url))
        score = 0.72 if "globalstep19" in cname else 0.65
        return {
            "metrics": {
                "eval/reward_mean": score,
                "eval/pass_frac": score,
                "eval/strict_pass": score - 0.1,
                "eval/qwen3-4b/strict_pass": score,
                "eval/qwen35-4b/strict_pass": score - 0.2,
                "eval/qwen38-27b/strict_pass": score - 0.1,
            },
            "users": ["qwen3-4b", "qwen35-4b", "qwen38-27b"],
            "tasks_per_user": 1,
            "wall_sec": 1.2,
        }

    monkeypatch.setattr(
        mod, "evaluate_seen_users_on_dedicated_server", fake_eval_server
    )

    summary = mod.evaluate_all_checkpoints(
        run_root=run_root,
        policy_urls=["http://127.0.0.1:30091", "http://127.0.0.1:30092"],
        per_gpu_concurrency=4,
        wait_final_globalstep=29,
        test_file_override=str(test_jsonl),
        num_eval_tasks_override=1,
        sweeper_script=repo_root / "scripts/ailab/checkpoint_stage_sweeper.sh",
        finalize_staging=True,
        prune_recover=True,
    )

    called_ckpts = {c for c, _ in eval_calls}
    assert summary["require_answer_format"] is True
    assert "epoch0epochstep9globalstep9" not in called_ckpts
    assert called_ckpts == {
        "epoch0epochstep19globalstep19",
        "epoch0epochstep29globalstep29",
    }
    assert summary["num_evaluated_checkpoints"] == 3
    assert summary["best_checkpoint"]["step_num"] == 20
    assert summary["latest_checkpoint"]["step_num"] == 30
    assert (run_root / "eval_curve_summary.md").is_file()
    # Finalize staging must keep best (step 20) + latest (step 30) on GPFS and stage step 10!
    assert not (def_dir / "epoch0epochstep9globalstep9").exists()
    assert (def_dir / "epoch0epochstep19globalstep19").is_dir()
    assert (def_dir / "epoch0epochstep29globalstep29").is_dir()


def test_run_colbench_ppo_nowarm_presets_ignore_existing_warmup_artifacts(
    tmp_path: Path,
    monkeypatch,
):
    """Regression: when warmup-uacritic-3user-colbench-s20 already exists on GPFS,
    *_nowarm presets must still resolve cold-start critic_path==actor_path,
    user_memory_init_path=null, and *-nowarm trial names."""
    import os
    import re
    import subprocess

    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    study_root = tmp_path / "colbench-user-aware-ppo"
    monkeypatch.setenv("REQUIRE_ANSWER_FORMAT", "0")
    warmup_dir = study_root / "warmup-uacritic-3user-colbench-s20"
    fake_critic_ckpt = (
        warmup_dir
        / "checkpoints/root/colbench-user-aware-ppo/warmup/critic/epoch0epochstep19globalstep19"
    )
    fake_critic_ckpt.mkdir(parents=True)
    fake_mem = warmup_dir / "user_memory_state.json"
    fake_mem.write_text('{"step": 20, "states": {}}\n', encoding="utf-8")

    def _check_preset(preset: str) -> dict:
        proc = subprocess.run(
            [
                "bash",
                str(repo_root / "scripts/colbench/run_colbench_ppo.sh"),
                preset,
                "formal",
                "--check-config",
            ],
            cwd=repo_root,
            env={**os.environ, "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path)},
            capture_output=True,
            text=True,
            check=True,
        )
        marker = "ColBench PPO resolved summary:\n"
        clean_stdout = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)
        idx = clean_stdout.index(marker) + len(marker)
        return yaml.safe_load(clean_stdout[idx:])

    # Warmed preset MUST pick up existing warmup critic + memory:
    warm_tmean = _check_preset("uacritic_turn_mean")
    assert warm_tmean["trial_name"] == "colbench-m1-uacritic-turnmean64-w20mem"
    assert warm_tmean["critic_path"] == str(fake_critic_ckpt)
    assert warm_tmean["user_memory_init_path"] == str(fake_mem)
    assert warm_tmean["user_adv_norm"] is False

    # Cold-start *_nowarm presets MUST ignore existing warmup artifacts on disk:
    for preset, exp_trial, exp_agg, exp_uadv in (
        (
            "uacritic_turn_mean_nowarm",
            "colbench-m1-uacritic-turnmean64-nowarm",
            "turn_mean",
            False,
        ),
        (
            "uacritic_userwhiten_turn_mean_nowarm",
            "colbench-m1-uacritic-userwhiten-turnmean64-nowarm",
            "turn_mean",
            True,
        ),
        (
            "uacritic_bal_nowarm",
            "colbench-m1-uacritic-bal-nowarm",
            "user_bal",
            False,
        ),
        (
            "uacritic_userwhiten_bal_nowarm",
            "colbench-m1-uacritic-userwhiten-bal-nowarm",
            "user_bal",
            True,
        ),
    ):
        got = _check_preset(preset)
        assert got["trial_name"] == exp_trial
        assert got["critic_path"] == got["actor_path"]
        assert got["user_memory_init_path"] is None
        assert got["user_loss_agg_mode"] == exp_agg
        assert got["user_adv_norm"] is exp_uadv
        assert got["critic_user_memory"] is True

    # Also verify blind warmup + 3user_whiten_w20 + generic composable `custom` mode:
    blind_warmup_dir = study_root / "warmup-blind-3user-colbench-s20"
    fake_blind_ckpt = (
        blind_warmup_dir
        / "checkpoints/root/colbench-user-aware-ppo/warmup-blind/critic/epoch0epochstep19globalstep19"
    )
    fake_blind_ckpt.mkdir(parents=True)

    wb_check = _check_preset("warmup_blind")
    assert wb_check["trial_name"] == "warmup-blind-3user-colbench-s20"
    assert wb_check["critic_user_memory"] is False
    assert wb_check["num_critic_only_steps"] == 20

    w3u = _check_preset("3user_whiten_w20")
    assert w3u["trial_name"] == "colbench-base-3user-whiten-w20"
    assert w3u["critic_path"] == str(fake_blind_ckpt)
    assert w3u["user_memory_init_path"] is None
    assert w3u["critic_user_memory"] is False
    assert w3u["adv_norm_mean_level"] == "batch"
    assert w3u["user_loss_agg_mode"] == "none"

    tsqrt_nw = _check_preset("uacritic_turn_sqrt_nowarm")
    assert tsqrt_nw["trial_name"] == "colbench-m1-uacritic-turnsqrt64-nowarm"
    assert tsqrt_nw["critic_path"] == tsqrt_nw["actor_path"]
    assert tsqrt_nw["user_memory_init_path"] is None
    assert tsqrt_nw["user_loss_agg_mode"] == "turn_sqrt"

    # Generic `custom` preset composing arbitrary orthogonal switches + extra overrides:
    proc_custom = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/colbench/run_colbench_ppo.sh"),
            "custom",
            "formal",
            "--check-config",
            "user_turn_min_tokens=128",
        ],
        cwd=repo_root,
        env={
            **os.environ,
            "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
            "COLBENCH_USERS": "3user",
            "COLBENCH_CRITIC_MEM": "1",
            "COLBENCH_ADV_NORM": "user_whiten",
            "COLBENCH_LOSS_AGG": "turn_sqrt",
            "WARMUP_KIND": "none",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    clean_custom = re.sub(r"\x1b\[[0-9;]*m", "", proc_custom.stdout)
    custom_cfg = yaml.safe_load(
        clean_custom[
            clean_custom.index("ColBench PPO resolved summary:\n")
            + len("ColBench PPO resolved summary:\n") :
        ]
    )
    assert (
        custom_cfg["trial_name"] == "colbench-3user-uacritic-userwhiten-turnsqrt-nowarm"
    )
    assert custom_cfg["critic_path"] == custom_cfg["actor_path"]
    assert custom_cfg["user_memory_init_path"] is None
    assert custom_cfg["user_adv_norm"] is True
    assert custom_cfg["user_loss_agg_mode"] == "turn_sqrt"
    assert custom_cfg["user_turn_min_tokens"] == 128


def test_3epoch_230step_ckpt10_cli_isolation_and_23ckpt_prune(
    tmp_path: Path, monkeypatch
):
    """Verify 3-epoch (230-step, ckpt_every=10) CLI schedule validation,
    automatic `-s230` output directory isolation, and 23-checkpoint Seen-3
    curve evaluation + pruning to strictly `best + latest` when intermediate
    Critic checkpoints were pruned during training."""
    import importlib.util
    import os
    import re
    import subprocess

    import yaml

    repo_root = Path(__file__).resolve().parents[1]

    # 1. Negative check first: --train-epochs 2 --train-steps 230 MUST fail (230 > 2*78=156).
    bad_plan = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/train/submit_colbench_train.sh"),
            "--arm",
            "3user_whiten",
            "--train-epochs",
            "2",
            "--train-steps",
            "230",
            "--checkpoint-every",
            "10",
            "--dry-run",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert bad_plan.returncode == 2
    assert "exceeds --train-epochs" in bad_plan.stderr

    # 2. Valid 3-epoch / 230-step / ckpt_every=10 plan check:
    for arm_arg in ("3user_whiten", "uacritic_turn_mean_nowarm"):
        ok_plan = subprocess.run(
            [
                "bash",
                str(repo_root / "scripts/train/submit_colbench_train.sh"),
                "--arm",
                arm_arg,
                "--train-epochs",
                "3",
                "--train-steps",
                "230",
                "--checkpoint-every",
                "10",
                "--priority",
                "4",
                "--dry-run",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "epochs=3 steps=230 ckpt_every=10" in ok_plan.stdout
        assert "priority=4" in ok_plan.stdout

    # 3. Verify run_colbench_ppo.sh resolves distinct `-s230` trial directories and 29,440 episodes:
    def _resolve_230(preset: str) -> dict:
        proc = subprocess.run(
            [
                "bash",
                str(repo_root / "scripts/colbench/run_colbench_ppo.sh"),
                preset,
                "formal",
                "--check-config",
            ],
            cwd=repo_root,
            env={
                **os.environ,
                "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
                "TRAIN_EPOCHS": "3",
                "TRAIN_STEPS": "230",
                "CHECKPOINT_EVERY": "10",
                "ONLINE_EVAL_ENABLED": "0",
            },
            capture_output=True,
            text=True,
            check=True,
        )
        marker = "ColBench PPO resolved summary:\n"
        clean_out = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)
        return yaml.safe_load(clean_out[clean_out.index(marker) + len(marker) :])

    base_230 = _resolve_230("3user_whiten")
    assert base_230["trial_name"] == "colbench-base-3user-whiten-fmt-s230"
    assert base_230["require_answer_format"] is True
    assert base_230["total_train_epochs"] == 3
    assert base_230["total_train_steps"] == 230
    assert base_230["effective_episodes"] == 29440
    assert base_230["saver_freq_steps"] == 10
    assert base_230["critic_user_memory"] is False
    assert base_230["adv_norm_mean_level"] == "batch"
    assert base_230["user_loss_agg_mode"] == "none"

    tmean_230 = _resolve_230("uacritic_turn_mean_nowarm")
    assert tmean_230["trial_name"] == "colbench-m1-uacritic-turnmean64-nowarm-fmt-s230"
    assert tmean_230["total_train_epochs"] == 3
    assert tmean_230["total_train_steps"] == 230
    assert tmean_230["effective_episodes"] == 29440
    assert tmean_230["saver_freq_steps"] == 10
    assert tmean_230["critic_user_memory"] is True
    assert tmean_230["user_adv_norm"] is False
    assert tmean_230["adv_norm_mean_level"] is None
    assert tmean_230["user_loss_agg_mode"] == "turn_mean"
    assert tmean_230["critic_path"] == tmean_230["actor_path"]
    assert tmean_230["user_memory_init_path"] is None

    # 4. Simulate all 23 checkpoints (step 10..230 across 3 epochs of 78 steps/epoch)
    #    with in-training Critic pruning active (only latest Critic gs=229 kept),
    #    and verify Stage-1 evaluates all 23 points and prunes strictly to best + latest!
    spec = importlib.util.spec_from_file_location(
        "eval_colbench_arm_ckpts_4gpu_230",
        repo_root / "scripts/colbench/eval_colbench_arm_ckpts_4gpu.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ppo_runs = tmp_path / "ppo-runs-230"
    run_root = (
        ppo_runs
        / "colbench-user-aware-ppo"
        / "colbench-m1-uacritic-turnmean64-nowarm-s230"
    )
    def_dir = (
        run_root
        / "checkpoints"
        / "root"
        / "colbench-user-aware-ppo"
        / "colbench-m1-uacritic-turnmean64-nowarm-s230"
        / "default"
    )
    cri_dir = def_dir.parent / "critic"
    (def_dir / "recover_checkpoint").mkdir(parents=True, exist_ok=True)
    (cri_dir / "recover_checkpoint").mkdir(parents=True, exist_ok=True)

    all_names: list[str] = []
    for step_num in range(10, 231, 10):
        gs = step_num - 1
        ep = gs // 78
        ep_step = gs % 78
        cname = f"epoch{ep}epochstep{ep_step}globalstep{gs}"
        all_names.append(cname)
        cdir = def_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "config.json").write_text('{"model_type":"qwen3"}')
        (cdir / "model.safetensors").write_bytes(b"actor")
        if gs == 229:
            kdir = cri_dir / cname
            kdir.mkdir(parents=True, exist_ok=True)
            (kdir / "config.json").write_text('{"model_type":"qwen3"}')
            (kdir / "model.safetensors").write_bytes(b"critic")

    assert len(all_names) == 23
    best_expected = "epoch2epochstep23globalstep179"  # Step 180
    latest_expected = "epoch2epochstep73globalstep229"  # Step 230

    test_jsonl = tmp_path / "test_230.jsonl"
    test_jsonl.write_text(
        json.dumps(
            {
                "problem_description": "Write f(x).",
                "ground_truth": "def f(x):\n    return x + 1\n",
                "test_cases": {"t1": "f(1)"},
            }
        )
        + "\n"
    )

    def fake_eval_23(*, checkpoint_path, policy_base_url, **kwargs):
        _ = (policy_base_url, kwargs)
        cname = Path(checkpoint_path).name
        parsed = mod.parse_ckpt_dirname(cname)
        assert parsed is not None
        step_n = parsed[2] + 1
        # Peak at Step 180 (0.740), latest Step 230 at 0.705:
        score = 0.740 if step_n == 180 else (0.500 + 0.0009 * step_n)
        return {
            "metrics": {
                "eval/reward_mean": score,
                "eval/pass_frac": score,
                "eval/strict_pass": score - 0.10,
                "eval/qwen3-4b/strict_pass": score - 0.05,
                "eval/qwen35-4b/strict_pass": score - 0.20,
                "eval/qwen38-27b/strict_pass": score - 0.05,
            },
            "users": ["qwen3-4b", "qwen35-4b", "qwen38-27b"],
            "tasks_per_user": 1,
            "wall_sec": 0.1,
        }

    monkeypatch.setattr(mod, "evaluate_seen_users_on_dedicated_server", fake_eval_23)

    summary = mod.evaluate_all_checkpoints(
        run_root=run_root,
        policy_urls=["http://127.0.0.1:30091"],
        per_gpu_concurrency=4,
        wait_final_globalstep=229,
        test_file_override=str(test_jsonl),
        num_eval_tasks_override=1,
        sweeper_script=repo_root / "scripts/ailab/checkpoint_stage_sweeper.sh",
        prune_non_best_latest=True,
        finalize_staging=True,
        prune_recover=True,
    )

    assert summary["num_evaluated_checkpoints"] == 23
    assert summary["best_checkpoint"]["step_num"] == 180
    assert summary["best_checkpoint"]["checkpoint_name"] == best_expected
    assert summary["latest_checkpoint"]["step_num"] == 230
    assert summary["latest_checkpoint"]["checkpoint_name"] == latest_expected

    remaining_actor = sorted(p.name for p in def_dir.iterdir() if p.is_dir())
    assert remaining_actor == sorted([best_expected, latest_expected])
    remaining_critic = sorted(p.name for p in cri_dir.iterdir() if p.is_dir())
    assert remaining_critic == [latest_expected]
    assert not (def_dir / "recover_checkpoint").exists()
    assert not (cri_dir / "recover_checkpoint").exists()


@pytest.mark.parametrize("evaluation", [False, True])
@pytest.mark.parametrize(
    "require_format,submitted,score",
    [(True, False, 0.0), (True, True, 1.0), (False, False, 1.0)],
)
def test_colbench_submission_scores_match_reward_and_diagnostics(
    tmp_path: Path,
    monkeypatch,
    evaluation: bool,
    require_format: bool,
    submitted: bool,
    score: float,
) -> None:
    from unittest.mock import Mock

    from examples.colbench import workflow

    tracker = Mock()
    monkeypatch.setattr(workflow.stats_tracker, "get", lambda scope: tracker)
    tok = FakeChatMLTokenizer()
    user = {
        "name": "test-user",
        "user_llm": "openai/Qwen/Qwen3-4B-Instruct-2507",
        "user_llm_base_url": "http://127.0.0.1:23001/v1",
    }
    wf = ColBenchRolloutWorkflow(
        econfig={
            **user,
            "max_steps": 1,
            "user_pool": [user],
            "require_answer_format": require_format,
        },
        gconfig={"max_new_tokens": 256, "temperature": 1.0},
        tokenizer_path=tok,
        evaluation=evaluation,
        dump_dir=str(tmp_path),
    )
    code = "def add(a, b): return a + b"
    task = {
        "task_id": 1,
        "problem_description": "Write add(a, b).",
        "ground_truth": code,
        "test_cases": {"t1": "add(1, 2)"},
    }
    reply = ("I WANT TO ANSWER:\n" if submitted else "") + code
    result = asyncio.run(
        wf.arun_episode(FakeInferenceEngine(tok, [(reply, True)]), task)
    )
    assert result["rewards"].item() == score
    logged = tracker.scalar.call_args.kwargs
    assert logged["format_zeroed"] == float(require_format and not submitted)
    record = json.loads(next(tmp_path.glob("*.json")).read_text())
    for key in ("pass_frac", "strict_pass"):
        assert logged[key] == record[key] == score
        assert logged[f"raw_{key}"] == record[f"raw_{key}"] == 1.0
        if not evaluation:
            assert logged[f"user_test-user/{key}"] == score


def test_require_answer_format_turn10_gate_cli_and_dedup(tmp_path: Path, monkeypatch):
    """Verify format-validation reward switch (`require_answer_format`),
    `-fmt` CLI directory isolation on all 3 target arms, and eval task_idx dedup."""
    import os
    import re
    import subprocess

    import yaml

    from examples.colbench.env import extract_explicit_answer_tag
    from scripts.benchmark.eval.eval_colbench_backend import summarize_records

    # 1. Regex matcher unit checks (uppercase matching parse_agent_reply, flexible whitespace, rejects lowercase & bare code):
    ok1, tail1 = extract_explicit_answer_tag("I WANT TO ANSWER:\n```python\nx=1\n```")
    assert ok1 is True and "x=1" in tail1
    ok2, tail2 = extract_explicit_answer_tag(
        "Here it is.\nI  WANT\nTO ANSWER :\ndef f(): pass"
    )
    assert ok2 is True and "def f(): pass" in tail2
    ok_lower, tail_lower = extract_explicit_answer_tag(
        "i want to answer:\ndef f(): pass"
    )
    assert ok_lower is False and tail_lower == ""
    ok3, tail3 = extract_explicit_answer_tag(
        "```python\ndef add_k(x):\n    return x + 5\n```\nIs this acceptable?"
    )
    assert ok3 is False and tail3 == ""

    # 2. Direct compute_colbench_reward checks (passing vs failing cases):
    assert (
        compute_colbench_reward(
            0.5,
            False,
            reward_mode="pass_frac",
            require_answer_format=False,
            has_answer_format=False,
        )
        == 0.5
    )
    assert (
        compute_colbench_reward(
            1.0,
            True,
            reward_mode="pass_frac",
            require_answer_format=True,
            has_answer_format=False,
        )
        == 0.0
    )
    assert (
        compute_colbench_reward(
            0.5,
            False,
            reward_mode="pass_frac",
            require_answer_format=True,
            has_answer_format=True,
        )
        == 0.5
    )

    # 3. Full 10-turn workflow episode check at Turn 10 (`max_steps=10`):
    tok = FakeChatMLTokenizer()
    task = {
        "task_id": 99,
        "problem_description": "Implement add_k(x).",
        "ground_truth": "def add_k(x):\n    return x + 5\n",
        "test_cases": json.dumps({"t1": "add_k(1)", "t2": "add_k(2)"}),
        "user_id": 0,
    }
    base_econfig = {
        "max_steps": 10,
        "max_completion_tokens": 256,
        "context_window_tokens": 8192,
        "enable_thinking": False,
        "reward_mode": "pass_frac",
        "prompt_format": "chat",
        "user_llm": "openai/Qwen/Qwen3-4B-Instruct-2507",
        "user_llm_base_url": "http://127.0.0.1:23001/v1",
    }

    async def fake_query_user(self, **kwargs):
        _ = kwargs
        return "Keep clarifying.", 5

    monkeypatch.setattr(
        ColBenchRolloutWorkflow, "_query_user_simulator", fake_query_user
    )

    unformatted_turn10_draft = (
        "Drafting code without header:\n"
        "```python\ndef add_k(x):\n    return x + 5\n```\n"
        "Would you like any changes?"
    )
    ten_turns_unformatted = [("Question?", True)] * 9 + [
        (unformatted_turn10_draft, True)
    ]

    # (a) Explicit legacy require_answer_format=False -> Turn-10 unformatted fallback gets 1.0:
    wf_legacy = ColBenchRolloutWorkflow(
        econfig={**base_econfig, "require_answer_format": False},
        gconfig={"max_new_tokens": 256, "temperature": 1.0},
        tokenizer_path=tok,
    )
    out_legacy = asyncio.run(
        wf_legacy.arun_episode(FakeInferenceEngine(tok, ten_turns_unformatted), task)
    )
    assert out_legacy["rewards"].item() == pytest.approx(1.0)

    # (b) Training with require_answer_format=True -> Turn-10 unformatted fallback gets 0.0!
    wf_gated = ColBenchRolloutWorkflow(
        econfig=base_econfig,
        gconfig={"max_new_tokens": 256, "temperature": 1.0},
        tokenizer_path=tok,
    )
    out_gated = asyncio.run(
        wf_gated.arun_episode(FakeInferenceEngine(tok, ten_turns_unformatted), task)
    )
    assert out_gated["rewards"].item() == pytest.approx(0.0)

    # (c) Inline evaluation follows the same submission rule as training.
    wf_eval = ColBenchRolloutWorkflow(
        econfig=base_econfig,
        gconfig={"max_new_tokens": 256, "temperature": 0.0},
        tokenizer_path=tok,
        evaluation=True,
    )
    assert wf_eval.require_answer_format is True
    out_eval = asyncio.run(
        wf_eval.arun_episode(FakeInferenceEngine(tok, ten_turns_unformatted), task)
    )
    assert out_eval["rewards"].item() == pytest.approx(0.0)

    # (d) Turn-10 explicit uppercase "I WANT TO ANSWER :" gets full reward under gate, while lowercase gets 0.0:
    formatted_turn10 = (
        "I  WANT\nTO ANSWER :\n```python\ndef add_k(x):\n    return x + 5\n```"
    )
    ten_turns_formatted = [("Question?", True)] * 9 + [(formatted_turn10, True)]
    out_fmt_ok = asyncio.run(
        wf_gated.arun_episode(FakeInferenceEngine(tok, ten_turns_formatted), task)
    )
    assert out_fmt_ok["rewards"].item() == pytest.approx(1.0)

    lowercase_turn10 = (
        "i want to answer:\n```python\ndef add_k(x):\n    return x + 5\n```"
    )
    out_lower_zero = asyncio.run(
        wf_gated.arun_episode(
            FakeInferenceEngine(
                tok, [("Question?", True)] * 9 + [(lowercase_turn10, True)]
            ),
            task,
        )
    )
    assert out_lower_zero["rewards"].item() == pytest.approx(0.0)

    # 4. Eval summarize_records deduplicates duplicate task_idx rows cleanly:
    dedup_summary = summarize_records(
        [
            {
                "task_idx": 0,
                "strict_pass": 1.0,
                "pass_frac": 1.0,
                "steps": 3,
                "hit_max_steps": False,
                "empty_asst": False,
                "asst_tokens": 100,
                "user_chars": 400,
            },
            {
                "task_idx": 0,
                "strict_pass": 0.0,
                "pass_frac": 0.0,
                "steps": 10,
                "hit_max_steps": True,
                "empty_asst": False,
                "asst_tokens": 900,
                "user_chars": 3600,
            },
            {
                "task_idx": 1,
                "strict_pass": 0.0,
                "pass_frac": 0.5,
                "steps": 5,
                "hit_max_steps": False,
                "empty_asst": False,
                "asst_tokens": 200,
                "user_chars": 800,
            },
        ]
    )
    assert dedup_summary["n"] == 2
    assert dedup_summary["strict_pass"] == pytest.approx(0.5)
    assert dedup_summary["pass_frac"] == pytest.approx(0.75)

    # 5. CLI wiring across all 3 format-gated ColBench arms (non-privileged + `-fmt` naming):
    repo_root = Path(__file__).resolve().parents[1]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rjob_stub = fake_bin / "rjob"
    rjob_stub.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$*"\nbash -n <<< "${@: -1}"\n',
        encoding="utf-8",
    )
    rjob_stub.chmod(0o755)
    stub_env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
    }

    for arm_name, expected_trial in (
        ("uacritic_turn_sqrt_nowarm", "colbench-m1-uacritic-turnsqrt64-nowarm-fmt"),
        ("uacritic_turn_mean_nowarm", "colbench-m1-uacritic-turnmean64-nowarm-fmt"),
        ("3user_whiten", "colbench-base-3user-whiten-fmt"),
    ):
        chk = subprocess.run(
            [
                "bash",
                str(repo_root / "scripts/colbench/run_colbench_ppo.sh"),
                arm_name,
                "formal",
                "--check-config",
            ],
            cwd=repo_root,
            env={**stub_env, "REQUIRE_ANSWER_FORMAT": "1"},
            capture_output=True,
            text=True,
            check=True,
        )
        marker = "ColBench PPO resolved summary:\n"
        clean = re.sub(r"\x1b\[[0-9;]*m", "", chk.stdout)
        cfg = yaml.safe_load(clean[clean.index(marker) + len(marker) :])
        assert cfg["trial_name"] == expected_trial
        assert cfg["require_answer_format"] is True

        sub = subprocess.run(
            [
                "bash",
                str(repo_root / "scripts/train/submit_colbench_train.sh"),
                "--arm",
                arm_name,
                "--require-answer-format",
                "1",
                "--checkpoint-every",
                "20",
                "--dry-run",
            ],
            cwd=repo_root,
            env=stub_env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--privileged true" not in sub.stdout
        assert "fmt_gate=1" in sub.stdout
        assert 'REQUIRE_ANSWER_FORMAT="1"' in sub.stdout
        assert expected_trial in sub.stdout
        assert "eval_fmt_args=(--require-answer-format)" in sub.stdout
        assert sub.stdout.count("eval_fmt_args[@]+") == 2


def test_critic_user_scenario_privileged_reference_prefix_and_isolation(
    monkeypatch, tmp_path: Path
):
    import torch

    from examples.colbench.workflow import (
        CRITIC_REFERENCE_HEADER,
        render_critic_reference_prefix,
    )
    from examples.tau2.user_memory import OnlineUserMemory

    from areal.trainer.ppo.critic_input import (
        actor_input,
        align_critic_values,
        prepare_critic_input,
    )

    tok = FakeChatMLTokenizer()
    gt_code = (
        "def calculate_total_tips(tip_amounts, individuals_tipped):\n"
        "    return sum(tip_amounts.values()) * len(individuals_tipped)\n"
    )
    rendered_ref = render_critic_reference_prefix(gt_code)
    assert rendered_ref.startswith("<|im_start|>system\n<user_hidden_reference>\n")
    assert rendered_ref.endswith("\n</user_hidden_reference><|im_end|>\n")
    assert CRITIC_REFERENCE_HEADER in rendered_ref
    assert gt_code.strip() in rendered_ref
    assert render_critic_reference_prefix("   ") == ""

    task = {
        "task_id": 15,
        "problem_description": "Write calculate_total_tips(tip_amounts, individuals_tipped).",
        "ground_truth": gt_code,
        "test_cases": json.dumps(
            {"t1": "calculate_total_tips({'delivery': 5, 'cleaning': 3}, [10, 5])"}
        ),
        "user_id": 2,
    }
    econfig = {
        "max_steps": 10,
        "max_completion_tokens": 256,
        "context_window_tokens": 4096,
        "enable_thinking": False,
        "reward_mode": "pass_frac",
        "prompt_format": "chat",
        "user_llm": "openai/Qwen/Qwen3.8-27B-FP8",
        "user_llm_base_url": "http://127.0.0.1:23000/v1",
        "user_pool": [
            {
                "name": "qwen3-4b",
                "user_llm": "openai/Qwen/Qwen3-4B-Instruct-2507",
                "user_llm_base_url": "http://127.0.0.1:23001/v1",
            },
            {
                "name": "qwen35-4b",
                "user_llm": "openai/Qwen/Qwen3.5-4B",
                "user_llm_base_url": "http://127.0.0.1:23002/v1",
            },
            {
                "name": "qwen38-27b",
                "user_llm": "openai/Qwen/Qwen3.8-27B-FP8",
                "user_llm_base_url": "http://127.0.0.1:23000/v1",
            },
        ],
    }

    async def fake_query_user(self, **kwargs):
        return (
            "Sum all values in tip_amounts and multiply by len(individuals_tipped).",
            12,
        )

    monkeypatch.setattr(
        ColBenchRolloutWorkflow, "_query_user_simulator", fake_query_user
    )

    final_ans = (
        "I WANT TO ANSWER:\n```python\n"
        "def calculate_total_tips(tip_amounts, individuals_tipped):\n"
        "    return sum(tip_amounts.values()) * len(individuals_tipped)\n```"
    )
    wf_train = ColBenchRolloutWorkflow(
        econfig=econfig,
        gconfig={"max_new_tokens": 256, "temperature": 1.0},
        tokenizer_path=tok,
        critic_user_scenario=True,
    )
    eng = FakeInferenceEngine(
        tok,
        [
            ("How should tip_amounts and individuals_tipped be combined?", True),
            (final_ans, True),
        ],
    )
    group = asyncio.run(wf_train.arun_episode(eng, task))
    assert "critic_prefix_input_ids" in group
    assert "critic_prefix_lengths" in group

    # Eval workflow must never emit privileged critic prefix even if critic_user_scenario=True:
    wf_eval = ColBenchRolloutWorkflow(
        econfig=econfig,
        gconfig={"max_new_tokens": 256, "temperature": 0.0},
        tokenizer_path=tok,
        evaluation=True,
        critic_user_scenario=True,
    )
    assert wf_eval.critic_user_scenario is False

    # Compose <user_memory> + <user_hidden_reference> and verify strict Actor/Critic isolation:
    mem = OnlineUserMemory(
        ["qwen3-4b", "qwen35-4b", "qwen38-27b"],
        loss_agg_mode="turn_sqrt",
        turn_min_tokens=64,
    )
    mem.attach_critic_memory_prefix([group], tok, include_user_name=True)

    act_batch = actor_input(group)
    assert "critic_prefix_input_ids" not in act_batch
    assert "critic_prefix_lengths" not in act_batch
    actor_decoded = tok.decode(act_batch["input_ids"][0].tolist())
    assert "<user_memory>" not in actor_decoded
    assert "<user_hidden_reference>" not in actor_decoded
    assert CRITIC_REFERENCE_HEADER not in actor_decoded

    crit_batch = prepare_critic_input(group)
    critic_decoded = tok.decode(crit_batch["input_ids"][0].tolist())
    assert critic_decoded.index("<user_memory>") < critic_decoded.index(
        "<user_hidden_reference>"
    )
    assert critic_decoded.index("<user_hidden_reference>") < critic_decoded.index(
        AGENT_SYSTEM_PROMPT
    )
    pref_len = int(group["critic_prefix_lengths"][0].item())
    assert int(crit_batch["loss_mask"][0, :pref_len].sum().item()) == 0
    fake_vals = torch.arange(
        crit_batch["input_ids"].shape[1], dtype=torch.float32
    ).unsqueeze(0)
    aligned = align_critic_values(fake_vals, group)
    assert aligned.shape == group["input_ids"].shape
    torch.testing.assert_close(
        aligned[0],
        torch.arange(
            pref_len,
            pref_len + group["input_ids"].shape[1],
            dtype=torch.float32,
        ),
        rtol=0.0,
        atol=0.0,
    )


def test_colbench_grpo_3user_groupmixed_recipe_and_launchers(tmp_path: Path) -> None:
    """Verify 4-GPU ColBench 3-user group-mixed GRPO config, contracts, and CLI dry-runs."""
    import copy
    import os
    import subprocess

    from examples.colbench.trainer import ColBenchPPOTrainer

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = (
        repo_root / "examples" / "colbench" / "config_colbench_multi_user_grpo.yaml"
    )
    cfg, _ = load_expr_config(
        [
            "--config",
            str(cfg_path),
            f"cluster.fileroot={tmp_path}",
            "online_eval_enabled=false",
            "async_eval_policy_url=null",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(cfg)
    ColBenchPPOTrainer.validate_config(cfg)

    train_ds, _, _ = build_colbench_datasets(cfg, allow_placeholder=True)
    sched = bind_schedule_and_episodes(cfg, len(train_ds))

    assert cfg.algorithm == "grpo"
    assert cfg.critic is None
    assert cfg.econfig.user_sampling == "group_mixed"
    assert len(cfg.econfig.user_pool) == 3
    assert cfg.train_batch_episodes == 128
    assert cfg.train_dataset.batch_size == 16
    assert cfg.gconfig.n_samples == 8
    assert sched["steps_per_epoch"] == 625
    assert sched["total_train_steps"] == 160
    assert sched["effective_episodes"] == 20480
    assert sched["effective_epochs_equivalent"] == 2.048
    assert cfg.actor.adv_norm is None
    assert cfg.actor.reward_norm is not None
    assert (
        cfg.actor.reward_norm.mean_level,
        cfg.actor.reward_norm.std_level,
        cfg.actor.reward_norm.group_size,
    ) == ("group", "group", 8)
    assert cfg.actor.optimizer.lr == 1.0e-6
    assert cfg.actor.eps_clip == 0.2
    assert cfg.actor.eps_clip_higher == 0.28
    assert cfg.actor.mb_spec.max_tokens_per_mb == 49152
    assert cfg.sglang.mem_fraction_static == 0.85
    assert cfg.sglang.max_running_requests == 128

    # Negative guards: verify contract checks actually fail on broken GRPO configs.
    bad_group = copy.deepcopy(cfg)
    assert bad_group.actor.reward_norm is not None
    bad_group.actor.reward_norm.group_size = 4
    with pytest.raises(ValueError, match="reward_norm matching n_samples=8"):
        validate_colbench_recipe(bad_group)

    with pytest.raises(
        ValueError,
        match="require algorithm='ppo' with a critic",
    ):
        load_expr_config(
            [
                "--config",
                str(cfg_path),
                f"cluster.fileroot={tmp_path}",
                "critic_user_scenario=true",
            ],
            ColBenchPPOConfig,
        )

    # End-to-end launcher dry-runs (`run_colbench_grpo.sh --check-config` and `submit_colbench_train.sh --dry-run`):
    chk = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "colbench" / "run_colbench_grpo.sh"),
            "3user-groupmixed",
            "formal",
            "--check-config",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "algorithm: grpo" in chk.stdout + chk.stderr
    assert "effective_episodes: 20480" in chk.stdout + chk.stderr

    sub = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "train" / "submit_colbench_train.sh"),
            "--arm",
            "grpo_3user_groupmixed",
            "--checkpoint-every",
            "20",
            "--node-tag",
            "gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
            "--priority",
            "5",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "arm=grpo_3user_groupmixed" in sub.stdout
    assert "fmt_gate=1" in sub.stdout
    assert "epochs=1 steps=160 ckpt_every=20" in sub.stdout
    assert "--privileged" not in sub.stdout

    rjob_dry = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "colbench" / "submit_colbench_4gpu_rjob.sh"),
            "--arm",
            "grpo_3user_groupmixed",
            "--dry-run",
        ],
        cwd=str(repo_root),
        env={
            **os.environ,
            "NODE_TAG": "gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
            "PRIORITY": "4",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        "--positive-tags node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn"
        in rjob_dry.stdout
    )
    assert "--privileged" not in rjob_dry.stdout


def test_colbench_vapo_nonorm_stops_on_invalid_updates(tmp_path: Path) -> None:
    """Check the main batch only, including failures reported as skipped updates."""
    from examples.colbench.trainer import ColBenchPPOTrainer

    name = "colbench-vapo-3user-w30-fmt-nonorm"
    config, _ = load_expr_config(
        [
            "--config",
            str(
                Path(__file__).resolve().parents[1]
                / "examples/colbench/config_colbench_vapo.yaml"
            ),
            f"cluster.fileroot={tmp_path / name}",
            f"trial_name={name}",
            "actor.adv_norm=null",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(config)
    assert config.actor.adv_norm is None
    check = ColBenchPPOTrainer._check_nonorm_update
    stats = {
        "ppo_actor/advantages/avg": -0.03,
        "ppo_actor/update/actor_loss/avg": 0.03,
        "critic/ppo_critic/critic_loss/avg": 0.1,
        "ppo_actor/update/grad_norm": 0.9,
        "critic/ppo_critic/grad_norm": 1.1,
        "ppo_actor/update/update_successful": 1.0,
        "critic/ppo_critic/update_successful": 1.0,
        "ppo_actor/adv_u2/avg": float("nan"),
    }
    check(config, stats, 0)
    with pytest.raises(FloatingPointError, match="ppo_actor/advantages/avg"):
        check(config, {}, 0)
    for key in (
        "ppo_actor/advantages/avg",
        "ppo_actor/update/actor_loss/avg",
        "critic/ppo_critic/critic_loss/avg",
        "ppo_actor/update/grad_norm",
        "critic/ppo_critic/grad_norm",
    ):
        with pytest.raises(FloatingPointError, match=key):
            check(config, {**stats, key: float("inf")}, 0)
    for key in (
        "ppo_actor/update/update_successful",
        "critic/ppo_critic/update_successful",
    ):
        with pytest.raises(FloatingPointError, match=key):
            check(config, {**stats, key: 0.0}, 0)
    config.actor.center_advantages = False
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_colbench_recipe(config)
    config.actor.center_advantages = True
    config.trial_name = "control"
    with pytest.raises(ValueError, match="matching trial"):
        validate_colbench_recipe(config)
    config.algorithm = "grpo"
    check(config, {}, 0)


def test_colbench_vapo_standalone_recipe_seed_isolation_and_launchers(
    tmp_path: Path,
) -> None:
    """Verify standalone ColBench VAPO config, negative contract guards,
    Stage-A (seed=10042, 30 steps) -> Stage-B (seed=42, 160 steps) alignment,
    and 4-GPU non-privileged RJob dry-runs for both `3user_ensemble` and `1user_27b`."""
    import copy
    import os
    import re
    import subprocess

    import yaml

    from examples.colbench.trainer import ColBenchPPOTrainer

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "examples" / "colbench" / "config_colbench_vapo.yaml"
    cfg, _ = load_expr_config(
        [
            "--config",
            str(cfg_path),
            f"cluster.fileroot={tmp_path}",
            "online_eval_enabled=false",
            "async_eval_policy_url=null",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(cfg)
    ColBenchPPOTrainer.validate_config(cfg)

    train_ds_vapo, _, _ = build_colbench_datasets(cfg, allow_placeholder=True)
    sched = bind_schedule_and_episodes(cfg, len(train_ds_vapo))

    assert cfg.algorithm == "vapo"
    assert cfg.econfig.require_answer_format is True
    assert cfg.critic is not None and cfg.critic.is_critic
    assert cfg.seed == 42
    assert cfg.train_batch_episodes == 128
    assert cfg.gconfig.n_samples == 1
    assert sched["total_train_steps"] == 160
    assert sched["effective_episodes"] == 20480
    assert (
        cfg.actor.gae_lambda == "areal.trainer.ppo.lambda_fn.vapo_length_adaptive_gae"
    )
    assert dict(cfg.actor.gae_lambda_kwargs) == {"alpha": 0.05}
    assert cfg.actor.critic_gae_lambda == 1.0
    assert cfg.actor.eps_clip == 0.2
    assert cfg.actor.eps_clip_higher == 0.28
    assert cfg.actor.loss_reduction == "token_mean"
    assert cfg.actor.adv_norm is not None
    assert (cfg.actor.adv_norm.mean_level, cfg.actor.adv_norm.std_level) == (
        "batch",
        "batch",
    )
    assert cfg.critic_user_memory is False
    assert cfg.critic_user_scenario is False
    assert cfg.user_loss_agg_mode == "none"

    # Verify Stage-B VAPO (seed=42) sees the EXACT same shuffled task sequence as 3user_whiten PPO (seed=42),
    # while Stage-A warmup (seed=10042) uses a distinct randomized task order:
    ppo_3u_cfg, _ = load_expr_config(
        [
            "--config",
            str(
                repo_root
                / "examples"
                / "colbench"
                / "config_colbench_multi_user_ppo.yaml"
            ),
            f"cluster.fileroot={tmp_path / 'ppo3u'}",
            "online_eval_enabled=false",
            "async_eval_policy_url=null",
        ],
        ColBenchPPOConfig,
    )
    train_ds_ppo, _, _ = build_colbench_datasets(ppo_3u_cfg, allow_placeholder=True)
    vapo_stage_a_cfg = copy.deepcopy(cfg)
    vapo_stage_a_cfg.seed = 10042
    train_ds_warm, _, _ = build_colbench_datasets(
        vapo_stage_a_cfg, allow_placeholder=True
    )
    stage_b_prefix = [train_ds_vapo[i]["task_id"] for i in range(64)]
    ppo_prefix = [train_ds_ppo[i]["task_id"] for i in range(64)]
    stage_a_prefix = [train_ds_warm[i]["task_id"] for i in range(64)]
    assert stage_b_prefix == ppo_prefix
    assert stage_a_prefix != stage_b_prefix

    # Negative guards: UA-PPO privileges and non-VAPO GAE/clip settings MUST fail on algorithm='vapo'.
    for bad_ovr, err_pat in (
        ("critic_user_memory=true", "require algorithm='ppo'"),
        ("critic_user_scenario=true", "require algorithm='ppo'"),
        ("user_loss_agg_mode=turn_sqrt", "require algorithm='ppo'"),
        ("actor.user_adv_norm=true", "require algorithm='ppo'"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            load_expr_config(
                [
                    "--config",
                    str(cfg_path),
                    f"cluster.fileroot={tmp_path}",
                    bad_ovr,
                ],
                ColBenchPPOConfig,
            )

    bad_clip = copy.deepcopy(cfg)
    bad_clip.actor.eps_clip_higher = 0.2
    with pytest.raises(ValueError, match="ColBench VAPO contract violated"):
        validate_colbench_recipe(bad_clip)

    bad_gae = copy.deepcopy(cfg)
    bad_gae.actor.gae_lambda = 1.0
    with pytest.raises(ValueError, match="ColBench VAPO contract violated"):
        validate_colbench_recipe(bad_gae)

    # Verify same-seed rejection on standalone VAPO runner & submitter:
    same_seed_proc = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "colbench" / "run_colbench_vapo.sh"),
            "warmup_3user",
            "formal",
            "--check-config",
        ],
        cwd=str(repo_root),
        env={
            **os.environ,
            "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
            "WARMUP_SEED": "42",
            "MAIN_SEED": "42",
        },
        capture_output=True,
        text=True,
    )
    assert same_seed_proc.returncode == 2
    assert "WARMUP_SEED (42) must differ from MAIN_SEED (42)" in same_seed_proc.stderr

    # Create fake Stage-A Critic checkpoints for both 3user and 1user to test Stage-B pickup:
    study_root = tmp_path / "colbench-user-aware-ppo"
    ck_3u = (
        study_root
        / "warmup-vapo-3user-colbench-s30-fmt"
        / "checkpoints/root/colbench-user-aware-ppo/w3u/critic/epoch0epochstep29globalstep29"
    )
    ck_1u = (
        study_root
        / "warmup-vapo-1user-27b-colbench-s30-fmt"
        / "checkpoints/root/colbench-user-aware-ppo/w1u/critic/epoch0epochstep29globalstep29"
    )
    ck_3u.mkdir(parents=True)
    ck_1u.mkdir(parents=True)

    def _check_vapo_preset(preset: str, **env: str) -> dict:
        proc = subprocess.run(
            [
                "bash",
                str(repo_root / "scripts" / "colbench" / "run_colbench_vapo.sh"),
                preset,
                "formal",
                "--check-config",
            ],
            cwd=str(repo_root),
            env={**os.environ, "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path), **env},
            capture_output=True,
            text=True,
            check=True,
        )
        marker = "ColBench PPO resolved summary:\n"
        clean_out = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)
        return yaml.safe_load(clean_out[clean_out.index(marker) + len(marker) :])

    w3 = _check_vapo_preset("warmup_3user")
    assert w3["trial_name"] == "warmup-vapo-3user-colbench-s30-fmt"
    assert w3["require_answer_format"] is True
    assert w3["seed"] == 10042
    assert w3["total_train_steps"] == 30
    assert w3["num_critic_only_steps"] == 30
    assert len(w3["user_pool"]) == 3
    assert w3["critic_head_bias_init"] == 0.4753

    w1 = _check_vapo_preset("warmup_1user_27b")
    assert w1["trial_name"] == "warmup-vapo-1user-27b-colbench-s30-fmt"
    assert w1["seed"] == 10042
    assert w1["total_train_steps"] == 30
    assert w1["num_critic_only_steps"] == 30
    assert len(w1["user_pool"]) == 1
    assert w1["critic_head_bias_init"] == 0.4767

    m3 = _check_vapo_preset("3user_ensemble")
    assert m3["trial_name"] == "colbench-vapo-3user-w30-fmt"
    assert m3["seed"] == 42
    assert m3["total_train_steps"] == 160
    assert m3["num_critic_only_steps"] == 0
    assert m3["critic_path"] == str(ck_3u)
    assert len(m3["user_pool"]) == 3

    m1 = _check_vapo_preset("1user_27b")
    assert m1["trial_name"] == "colbench-vapo-1user-27b-w30-fmt"
    assert m1["seed"] == 42
    assert m1["total_train_steps"] == 160
    assert m1["num_critic_only_steps"] == 0
    assert m1["critic_path"] == str(ck_1u)
    assert len(m1["user_pool"]) == 1

    settings = {"REQUIRE_ANSWER_FORMAT": "1", "VAPO_CRITIC_INPUT": "memory_scenario"}
    warm = _check_vapo_preset("warmup_3user", **settings)
    assert warm["trial_name"] == "warmup-vapo-3user-ms-colbench-s30-fmt"
    assert warm["user_memory_init_path"] is None
    assert warm["num_critic_only_steps"] == 30
    warm_root = study_root / warm["trial_name"]
    ck_ms = (
        warm_root
        / "checkpoints/root/colbench-user-aware-ppo/ms/critic/epoch0epochstep29globalstep29"
    )
    ck_ms.mkdir(parents=True)
    main = _check_vapo_preset("3user_ensemble", **settings)
    assert main["trial_name"] == "colbench-vapo-3user-ms-w30-fmt"
    assert main["critic_path"] == str(ck_ms)
    assert main["user_memory_init_path"] == str(warm_root / "user_memory_state.json")
    for stage, ref in ((warm, w3), (main, m3)):
        assert stage["require_answer_format"]
        assert stage["critic_user_memory"] and stage["critic_user_scenario"]
        for key in (
            "seed",
            "total_train_steps",
            "user_pool",
            "eps_clip_higher",
            "gae_lambda",
            "critic_gae_lambda",
            "user_loss_agg_mode",
            "adv_norm_mean_level",
            "user_adv_norm",
        ):
            assert stage[key] == ref[key]

    (ck_ms / "config.json").write_text("{}")
    (warm_root / "user_memory_state.json").write_text('{"step": 29, "states": {}}')
    stale = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/colbench/run_colbench_vapo.sh"),
            "3user_ensemble",
            "formal",
        ],
        cwd=repo_root,
        env={
            **os.environ,
            **settings,
            "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
            "PYTHON_BIN": "/bin/false",
        },
        capture_output=True,
        text=True,
    )
    assert stale.returncode and "Incomplete Memory + Scenario" in stale.stderr

    submit = repo_root / "scripts/colbench/submit_colbench_vapo_4gpu_rjob.sh"
    for arm, fmt in [
        ("3user_ensemble", "1"),
        ("1user_27b", "1"),
        ("3user_ensemble", "0"),
    ]:
        plan = subprocess.run(
            [
                "bash",
                str(submit),
                "--arm",
                arm,
                "--critic-input",
                "memory_scenario",
                "--require-answer-format",
                fmt,
                "--dry-run",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        if arm == "3user_ensemble" and fmt == "1":
            assert plan.returncode == 0, plan.stderr
            assert (
                warm["trial_name"] in plan.stdout and main["trial_name"] in plan.stdout
            )
            assert "pool=unseen4" in plan.stdout
        else:
            assert plan.returncode == 2 and "memory_scenario" in plan.stderr

    # End-to-end RJob submitter dry-runs for both `3user_ensemble` and `1user_27b` on `0111`:
    for arm_name, exp_target, exp_unseen, exp_metric in (
        (
            "3user_ensemble",
            "colbench-vapo-3user-w30-fmt",
            "unseen4",
            "eval/reward_mean",
        ),
        (
            "1user_27b",
            "colbench-vapo-1user-27b-w30-fmt",
            "unseen7",
            "eval/qwen38-27b/pass_frac",
        ),
    ):
        dry = subprocess.run(
            [
                "bash",
                str(
                    repo_root
                    / "scripts"
                    / "colbench"
                    / "submit_colbench_vapo_4gpu_rjob.sh"
                ),
                "--arm",
                arm_name,
                "--node-tag",
                "0111",
                "--priority",
                "3",
                "--dry-run",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        assert exp_target in dry.stdout
        assert f"pool={exp_unseen}" in dry.stdout
        assert f"best_metric={exp_metric}" in dry.stdout
        assert "steps=30, warmup_seed=10042" in dry.stdout
        assert "steps=160, main_seed=42" in dry.stdout
        assert (
            "--positive-tags node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn"
            in dry.stdout
        )
        assert "--privileged" not in dry.stdout


@pytest.mark.parametrize(
    ("critic_input", "arm_tag", "ablation", "seed"),
    [
        ("blind", "3user", "lambda1", 42),
        ("blind", "1user-27b", "lambda1", 42),
        ("blind", "3user", "lambda1", 43),
        ("memory_scenario", "3user-ms", "lambda1", 42),
        ("blind", "3user", "nonorm", 42),
        ("blind", "3user", "nocenter", 42),
        ("memory_scenario", "3user-ms", "nocenter", 42),
        ("memory_scenario", "3user-ms", "nocenter-k2", 42),
        ("blind", "3user", "lambda1-nocenter", 42),
        ("memory_scenario", "3user-ms", "lambda1-nocenter", 42),
        ("blind", "3user", "sao", 42),
    ],
)
def test_colbench_vapo_actor_ablation_reuses_warmup(
    tmp_path: Path, critic_input: str, arm_tag: str, ablation: str, seed: int
) -> None:
    """Main-only ablations change only the requested settings and share the control critic."""
    import os
    import subprocess
    import sys

    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    root = tmp_path / "colbench-user-aware-ppo"
    single_user = arm_tag == "1user-27b"
    main_preset = "1user_27b" if single_user else "3user_ensemble"
    warmup = root / f"warmup-vapo-{arm_tag}-colbench-s30-fmt"
    critic = warmup / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    control_trial = f"colbench-vapo-{arm_tag}-w30-fmt"
    if seed != 42:
        control_trial += f"-seed{seed}"
    trial = f"{control_trial}-{ablation}"
    env = {
        **os.environ,
        "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
        "VAPO_CRITIC_INPUT": critic_input,
        "REQUIRE_ANSWER_FORMAT": "1",
        "PYTHON_BIN": sys.executable,
    }

    def check(*args, preset=main_preset, mode="formal", **env_overrides):
        return subprocess.run(
            [
                "bash",
                str(repo_root / "scripts/colbench/run_colbench_vapo.sh"),
                preset,
                mode,
                "--check-config",
                *args,
            ],
            cwd=repo_root,
            env={**env, "MAIN_SEED": str(seed), **env_overrides},
            capture_output=True,
            text=True,
        )

    option = {
        "lambda1": ("--actor-gae-lambda", "1.0"),
        "nonorm": ("--no-adv-norm",),
        "nocenter": ("--no-adv-center",),
        "nocenter-k2": ("--no-adv-center", "--critic-updates-before-actor", "2"),
        "lambda1-nocenter": ("--actor-gae-lambda", "1.0", "--no-adv-center"),
        "sao": ("--actor-gae-alpha", "1.5"),
    }[ablation]
    missing = check(*option)
    assert missing.returncode and "completed Stage-A VAPO" in missing.stderr
    if seed != 42:
        assert "completed Stage-A VAPO" in check().stderr
    assert not warmup.exists()

    critic.mkdir(parents=True)
    (critic / "config.json").write_text("{}")
    incomplete = check(*option)
    assert incomplete.returncode and "completed Stage-A VAPO" in incomplete.stderr
    (critic / "model.safetensors").write_text("test")
    if critic_input == "memory_scenario":
        state = warmup / "user_memory_state.json"
        state.write_text(
            json.dumps({"step": 29, "states": {"0": {}, "1": {}, "2": {}}})
        )
        stale = check(*option)
        assert stale.returncode and "Incomplete Memory + Scenario" in stale.stderr
        state.write_text(
            json.dumps({"step": 30, "states": {"0": {}, "1": {}, "2": {}}})
        )

    main = check(*option)
    assert main.returncode == 0, main.stderr
    marker = "ColBench PPO resolved summary:\n"

    def summary(proc):
        import re

        assert proc.returncode == 0, proc.stderr
        return yaml.safe_load(
            re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout).split(marker)[1]
        )

    control = summary(check())
    result = summary(main)
    assert control["trial_name"] == control_trial
    assert control["seed"] == seed
    assert control["adv_norm_center"] is True
    assert control["adv_norm_mean_level"] == control["adv_norm_std_level"] == "batch"
    change = {
        "lambda1": {"gae_lambda": 1.0},
        "nonorm": {
            "adv_norm_center": False,
            "adv_norm_mean_level": None,
            "adv_norm_std_level": None,
        },
        "nocenter": {"adv_norm_center": False},
        "nocenter-k2": {"adv_norm_center": False, "critic_updates_before_actor": 2},
        "lambda1-nocenter": {"gae_lambda": 1.0, "adv_norm_center": False},
        "sao": {
            "gae_lambda": "areal.trainer.ppo.lambda_fn.sao_length_adaptive_gae",
            "gae_lambda_kwargs": {"alpha": 1.5},
        },
    }[ablation]
    assert result == {**control, "trial_name": trial, **change}
    assert result["critic_path"] == str(critic)
    assert result["user_memory_init_path"] == (
        str(warmup / "user_memory_state.json")
        if critic_input == "memory_scenario"
        else None
    )
    assert result["critic_gae_lambda"] == 1.0
    assert (root / trial / "launch").is_dir()

    for preset, fmt in (
        ("warmup_3user", "1"),
        ("warmup_1user_27b", "1"),
        ("1user_27b", "0"),
        ("3user_ensemble", "0"),
    ):
        invalid = check(*option, preset=preset, REQUIRE_ANSWER_FORMAT=fmt)
        assert invalid.returncode == 2 and option[0] in invalid.stderr

    assert check(*option, mode="smoke").returncode == 2
    if single_user:
        assert result["total_train_steps"] == 160
        assert [user["llm"] for user in result["user_pool"]] == [
            "openai/Qwen/Qwen3.8-27B-FP8"
        ]
        assert check(*option, VAPO_CRITIC_INPUT="memory_scenario").returncode == 2

    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    rjob = stub_dir / "rjob"
    rjob.write_text(
        '#!/bin/bash\nset -eu\n[[ " $* " == *" --dry-run True "* ]]\n'
        'printf "%s\\n" "${@: -1}"\n'
    )
    rjob.chmod(0o755)

    def submit(*extra, arm=main_preset, options=option):
        return subprocess.run(
            [
                "bash",
                str(repo_root / "scripts/colbench/submit_colbench_vapo_4gpu_rjob.sh"),
                "--arm",
                arm,
                *extra,
                "--seed",
                str(seed),
                *options,
                "--dry-run",
            ],
            cwd=repo_root,
            env={**env, "PATH": f"{stub_dir}:{os.environ['PATH']}"},
            capture_output=True,
            text=True,
        )

    dry = submit("--critic-input", critic_input)
    assert dry.returncode == 0, dry.stderr
    if single_user:
        assert "best_metric=eval/qwen38-27b/pass_frac" in dry.stdout
        assert "pool=unseen7 (enabled=1, archive_mode=move)" in dry.stdout
        assert "priority=3" in dry.stdout
        for invalid in (
            submit("--critic-input", "memory_scenario"),
            submit("--require-answer-format", "0"),
            submit("--no-adv-center"),
        ):
            assert invalid.returncode == 2
    if ablation == "nocenter-k2":
        assert control["critic_updates_before_actor"] == 0
        assert result["gae_lambda_kwargs"] == {"alpha": 0.05}
        assert (
            result["num_critic_only_steps"] == 0 and result["total_train_steps"] == 160
        )
        assert result["user_loss_agg_mode"] == "none"
        assert result["user_adv_norm"] is False
        assert "VAPO_WARMUP_ARGS=()" in dry.stdout
        assert "-nocenter-k2 gpu=4" in dry.stdout
        assert "pool=unseen4 (enabled=1" in dry.stdout
        assert "best_metric=eval/reward_mean" in dry.stdout
        flag = "--critic-updates-before-actor"
        for invalid in ("0", "-1", "1.5", "true", ""):
            args = ("--no-adv-center", flag, invalid)
            assert check(*args).returncode == submit(options=args).returncode == 2
        for conflict in (
            ("--critic-input", "blind"),
            ("--critic-input", "scenario"),
            ("--defer-memory",),
            ("--actor-gae-lambda", "1.0"),
            ("--actor-gae-alpha", "1.5"),
            ("--no-adv-norm",),
        ):
            assert (
                check(*option, *conflict).returncode
                == submit(*conflict).returncode
                == 2
            )
        assert (
            check(flag, "2").returncode == submit(options=(flag, "2")).returncode == 2
        )
        for bad in (
            submit(arm="1user_27b"),
            submit("--warmup-steps", "0"),
            submit("--warmup-seed", "43"),
            submit("--train-steps", "159"),
            submit("--require-answer-format", "0"),
            check(*option, MAIN_SEED="43"),
            check(*option, WARMUP_STEPS="0"),
            check(*option, TRAIN_STEPS="159"),
        ):
            assert bad.returncode == 2
        alternate = submit(
            "--node-tag",
            "auto",
            "--priority",
            "2",
            options=(flag, "3", "--no-adv-center"),
        )
        assert alternate.returncode == 0, alternate.stderr
        assert "node_tag=<any>" in alternate.stdout and "priority=2" in alternate.stdout
        assert f".lock-{control_trial}-nocenter-k3" in alternate.stdout
    if ablation == "nonorm":
        assert result["user_adv_norm"] is False
        assert "-nonorm gpu=4" in dry.stdout
        for invalid in (
            check(*option, preset="1user_27b"),
            check(*option, VAPO_CRITIC_INPUT="memory_scenario"),
            submit(arm="1user_27b"),
            submit("--critic-input", "memory_scenario"),
            submit("--require-answer-format", "0"),
        ):
            assert invalid.returncode == 2 and option[0] in invalid.stderr
        for conflict in (
            ("--no-adv-center",),
            ("--actor-gae-lambda", "1.0"),
            ("--actor-gae-alpha", "1.5"),
            ("--defer-memory",),
        ):
            for invalid in (check(*option, *conflict), submit(*conflict)):
                assert invalid.returncode == 2 and option[0] in invalid.stderr
    if ablation in ("nocenter", "lambda1-nocenter"):
        assert "nocenter" in dry.stdout
        assert submit("--require-answer-format", "0").returncode == 2
        if critic_input == "blind" or ablation == "lambda1-nocenter":
            invalid = check(*option, preset="1user_27b")
            assert invalid.returncode == 2 and "--no-adv-center" in invalid.stderr
            assert submit(arm="1user_27b").returncode == 2
    if ablation == "lambda1-nocenter":
        for conflict in (
            ("--actor-gae-alpha", "1.5"),
            ("--no-adv-norm",),
            ("--defer-memory",),
        ):
            for invalid in (check(*option, *conflict), submit(*conflict)):
                assert invalid.returncode == 2 and "--no-adv-center" in invalid.stderr
        reverse = submit(
            "--critic-input",
            critic_input,
            options=("--no-adv-center", "--actor-gae-lambda", "1.0"),
        )
        assert reverse.returncode == 0
        assert f".lock-{trial}" in reverse.stdout
        assert (
            "VAPO_MAIN_ARGS=(--actor-gae-lambda 1.0 --no-adv-center)" in reverse.stdout
        )
    if ablation == "sao":
        for invalid in (
            submit(arm="1user_27b"),
            submit("--critic-input", "memory_scenario"),
            submit("--require-answer-format", "0"),
            submit("--no-adv-center"),
            submit("--actor-gae-lambda", "1.0"),
            submit(options=("--actor-gae-alpha", "0.2")),
        ):
            assert invalid.returncode == 2
    assert warmup.name in dry.stdout and trial in dry.stdout
    assert "reuse-only" in dry.stdout
    pod_cmd = dry.stdout.split("set -euo pipefail\n", maxsplit=1)[1]
    assert f'MAIN_SEED="{seed}"' in pod_cmd
    assert 'WARMUP_SEED="10042"' in pod_cmd
    if seed != 42:
        baseline = submit(options=())
        assert baseline.returncode == 0, baseline.stderr
        assert "reuse-only" in baseline.stdout
        assert f'.lock-{control_trial}"' in baseline.stdout
        assert (
            f'eval_and_prune_vapo_arm "$STUDY_ROOT/{control_trial}"' in baseline.stdout
        )
    assert f"VAPO_MAIN_ARGS=({' '.join(option)})" in pod_cmd
    assert f'eval_and_prune_vapo_arm "$STUDY_ROOT/{trial}"' in pod_cmd
    assert 'formal --check-config "${VAPO_MAIN_ARGS[@]}"' in pod_cmd
    assert 'formal "${VAPO_MAIN_ARGS[@]}"' in pod_cmd
    assert f".lock-{trial}" in pod_cmd
    subprocess.run(["bash", "-n"], input=pod_cmd, text=True, check=True)


def test_colbench_vapo_critic_updates_require_matched_trial_and_ms_state(
    tmp_path: Path,
) -> None:
    """Raw config overrides must preserve the K-specific run and warmup pairing."""
    trial = "colbench-vapo-3user-ms-w30-fmt-nocenter-k1"
    warmup = tmp_path / "warmup-vapo-3user-ms-colbench-s30-fmt"
    checkpoint = warmup / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    config, _ = load_expr_config(
        [
            "--config",
            str(
                Path(__file__).resolve().parents[1]
                / "examples/colbench/config_colbench_vapo.yaml"
            ),
            f"trial_name={trial}",
            f"cluster.fileroot={tmp_path / trial}",
            f"critic.path={checkpoint}",
            f"user_memory_init_path={warmup / 'user_memory_state.json'}",
            "critic_user_memory=true",
            "critic_user_scenario=true",
            "+actor.center_advantages=false",
            "critic_updates_before_actor=1",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(config)
    for overrides in (
        {"critic_updates_before_actor": 0},
        {"critic_updates_before_actor": 2},
        {"trial_name": trial.removesuffix("-k1")},
        {"num_critic_only_steps": 30},
        {"vapo_defer_memory": True},
        {"critic_user_scenario": False},
        {"actor": dataclasses.replace(config.actor, center_advantages=True)},
        {"user_memory_init_path": str(tmp_path / "user_memory_state.json")},
        {
            "critic": dataclasses.replace(
                config.critic,
                path=str(checkpoint).replace("globalstep29", "globalstep28"),
            )
        },
    ):
        with pytest.raises(
            ValueError, match="critic_updates_before_actor|matching memory"
        ):
            dataclasses.replace(config, **overrides)


@pytest.fixture
def vapo_dry_run_path(tmp_path: Path) -> str:
    """Print the pod command only if the submitter asks RJob for a dry run."""
    import os

    rjob = tmp_path / "rjob"
    rjob.write_text(
        '#!/bin/bash\nset -eu\n[[ " $* " == *" --dry-run True "* ]]\n'
        'printf "%s\\n" "${@: -1}"\n'
    )
    rjob.chmod(0o755)

    return f"{tmp_path}:{os.environ['PATH']}"


@pytest.mark.parametrize(
    ("critic_input", "warmup_steps", "tag", "center", "seed"),
    [
        ("scenario", 30, "scenario-w30-fmt-nocenter", False, 42),
        ("scenario", 30, "scenario-w30-fmt-seed43-nocenter", False, 43),
        ("scenario", 30, "scenario-w30-fmt", True, 42),
        ("memory_scenario", 0, "ms-w0-fmt-nocenter", False, 42),
    ],
)
def test_colbench_vapo_ms_controls(
    tmp_path: Path,
    vapo_dry_run_path: str,
    critic_input: str,
    warmup_steps: int,
    tag: str,
    center: bool,
    seed: int,
) -> None:
    """Scenario and cold-start controls preserve the other deferred main settings."""
    import os
    import re
    import subprocess
    import sys

    import yaml

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts/colbench"
    study = tmp_path / "colbench-user-aware-ppo"
    warmup = study / "warmup-vapo-3user-scenario-colbench-s30-fmt"
    ckpt = warmup / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    trial = f"colbench-vapo-3user-{tag}"
    options = [] if center else ["--no-adv-center"]
    env = {
        **os.environ,
        "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
        "PYTHON_BIN": sys.executable,
        "REQUIRE_ANSWER_FORMAT": "1",
        "WARMUP_STEPS": str(warmup_steps),
        "VAPO_CRITIC_INPUT": critic_input,
        "COLBENCH_CRITIC_PATH": "unrelated-critic",
    }

    def run(*extra, **changes):
        return subprocess.run(
            [
                "bash",
                str(scripts / "run_colbench_vapo.sh"),
                "3user_ensemble",
                "formal",
                "--check-config",
                *options,
                *extra,
            ],
            cwd=root,
            env={**env, "MAIN_SEED": str(seed), **changes},
            capture_output=True,
            text=True,
        )

    if warmup_steps:
        missing = run()
        assert missing.returncode == 1 and "completed Stage-A" in missing.stderr
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_text("test")
    (warmup / "user_memory_state.json").write_text("must not be read")

    def summary(proc):
        assert proc.returncode == 0, proc.stderr
        text = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)
        return yaml.safe_load(text.split("ColBench PPO resolved summary:\n")[1])

    control = summary(
        run(
            "--defer-memory",
            WARMUP_STEPS="30",
            MAIN_SEED="42",
            VAPO_CRITIC_INPUT="memory_scenario",
        )
    )
    assert control["critic_path"] == str(ckpt)
    assert control["critic_user_scenario"] and control["critic_user_memory"]
    assert control["user_memory_init_path"] is None
    assert control["adv_norm_center"] is center
    assert control["adv_norm_mean_level"] == control["adv_norm_std_level"] == "batch"
    assert control["total_train_steps"] == 160 and control["num_critic_only_steps"] == 0
    assert control["gae_lambda_kwargs"] == {"alpha": 0.05}
    assert control["critic_updates_before_actor"] == 0
    expected = {"trial_name": trial, "seed": seed}
    if warmup_steps:
        expected["critic_user_memory"] = False
    else:
        expected["critic_path"] = control["actor_path"]
    assert summary(run()) == {**control, **expected}
    for bad in (
        run("--actor-gae-lambda", "1.0"),
        run("--defer-memory"),
        run(REQUIRE_ANSWER_FORMAT="0"),
    ):
        assert bad.returncode == 2

    def submit(*extra, arm="3user_ensemble", options=options):
        return subprocess.run(
            [
                "bash",
                str(scripts / "submit_colbench_vapo_4gpu_rjob.sh"),
                "--arm",
                arm,
                "--node-tag",
                "auto",
                "--priority",
                "2",
                "--critic-input",
                critic_input,
                "--warmup-steps",
                str(warmup_steps),
                "--seed",
                str(seed),
                *options,
                *extra,
                "--dry-run",
            ],
            cwd=root,
            env={**env, "PATH": vapo_dry_run_path},
            capture_output=True,
            text=True,
        )

    dry = submit()
    assert dry.returncode == 0, dry.stderr
    assert "node_tag=<any>" in dry.stdout and "priority=2" in dry.stdout
    assert "unseen4 (enabled=1" in dry.stdout and "--positive-tags" not in dry.stdout
    assert "stage_b_vapo    : " + trial in dry.stdout
    pod = dry.stdout.split("set -euo pipefail\n", maxsplit=1)[1]
    assert f'WARMUP_STEPS="{warmup_steps}"' in pod
    assert f'VAPO_CRITIC_INPUT="{critic_input}"' in pod
    assert f'MAIN_SEED="{seed}"' in pod
    assert f"VAPO_MAIN_ARGS=({' '.join(options)})" in pod
    assert (
        f".lock-{trial}" in pod
        and f'eval_and_prune_vapo_arm "$STUDY_ROOT/{trial}"' in pod
    )
    if center:
        assert run(MAIN_SEED="43").returncode == 2
        assert submit("--seed", "43").returncode == 2
    if warmup_steps:
        assert (
            f"stage_a_warmup  : {warmup.name}" in dry.stdout
            and "reuse-only" in dry.stdout
        )
    else:
        assert submit(options=[]).returncode == 2
        assert "stage_a_warmup  : skipped" in dry.stdout
        assert (
            "globalstep-1" not in pod and "warmup-vapo-3user-ms-colbench-s0" not in pod
        )
    subprocess.run(["bash", "-n"], input=pod, text=True, check=True)
    for bad in (
        submit(arm="1user_27b"),
        submit("--actor-gae-lambda", "1.0"),
        submit("--require-answer-format", "0"),
        submit("--defer-memory"),
        submit("--critic-input", "blind", "--warmup-steps", "0"),
    ):
        assert bad.returncode == 2


def _vapo_memory_commands(
    tmp_path: Path, vapo_dry_run_path: str, arm: str, critic_input: str
):
    import os
    import subprocess

    from examples.colbench.trainer import ColBenchPPOTrainer

    scripts = Path(__file__).resolve().parents[1] / "scripts/colbench"
    # Capture the launcher's arguments and validate them in this process.
    capture = tmp_path / "capture"
    capture.write_text('#!/bin/bash\nprintf "%s\\0" "$@"\n')
    capture.chmod(0o755)
    env = {
        **os.environ,
        "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
        "COLBENCH_CRITIC_PATH": "unrelated-critic",
        "PYTHON_BIN": str(capture),
        "PATH": vapo_dry_run_path,
    }
    options = ["--critic-input", critic_input]

    def run(stage, *args, **changes):
        return subprocess.run(
            [
                "bash",
                scripts / "run_colbench_vapo.sh",
                stage,
                "formal",
                "--check-config",
                *options,
                *args,
            ],
            env={**env, **changes},
            capture_output=True,
            text=True,
        )

    def resolve(proc):
        assert proc.returncode == 0, proc.stderr
        args = proc.stdout.rstrip("\0").split("\0")
        args.remove("--check-config")
        cfg, _ = load_expr_config(args[args.index("--config") :], ColBenchPPOConfig)
        validate_colbench_recipe(cfg)
        ColBenchPPOTrainer.validate_config(cfg)
        return cfg

    def submit(*args, **changes):
        return subprocess.run(
            [
                "bash",
                scripts / "submit_colbench_vapo_4gpu_rjob.sh",
                "--arm",
                arm,
                *options,
                *args,
                "--dry-run",
            ],
            env={**env, **changes},
            capture_output=True,
            text=True,
        )

    return run, resolve, submit


@pytest.mark.parametrize(
    ("arm", "preset", "critic_input", "tag", "n_users"),
    [
        ("3user_ensemble", "warmup_3user", "memory", "3user-memory", 3),
        ("1user_27b", "warmup_1user_27b", "memory_scenario", "1user-27b-ms", 1),
    ],
)
def test_colbench_vapo_memory_warmup_and_main(
    tmp_path: Path,
    vapo_dry_run_path: str,
    arm: str,
    preset: str,
    critic_input: str,
    tag: str,
    n_users: int,
) -> None:
    """Build a fresh warmup and require its final critic and all user states together."""
    import subprocess

    from examples.tau2.user_memory import (
        OnlineUserMemory,
        load_user_memory_init_file,
        normalize_user_pool,
    )

    study = tmp_path / "colbench-user-aware-ppo"
    warmup = study / f"warmup-vapo-{tag}-colbench-s30-fmt"
    trial = f"colbench-vapo-{tag}-w30-fmt-nocenter"
    state = warmup / "user_memory_state.json"
    checkpoint = warmup / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    run, resolve, submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, arm, critic_input
    )
    main_args = ["--no-adv-center"]
    dry = submit(*main_args)
    assert dry.returncode == 0, dry.stderr
    assert f"stage_a_warmup  : {warmup.name} " in dry.stdout
    assert f"stage_b_vapo    : {trial} " in dry.stdout
    assert "reuse-only" not in dry.stdout
    assert ("pool=unseen7" if n_users == 1 else "pool=unseen4") in dry.stdout
    pod = dry.stdout.split("set -euo pipefail\n", maxsplit=1)[1]
    assert f'VAPO_CRITIC_INPUT="{critic_input}"' in pod
    assert "VAPO_WARMUP_ARGS=()" in pod
    assert "VAPO_MAIN_ARGS=(--no-adv-center)" in pod
    assert f'"{preset}" formal "${{VAPO_WARMUP_ARGS[@]}}"' in pod
    assert f'eval_and_prune_vapo_arm "$STUDY_ROOT/{trial}"' in pod
    subprocess.run(["bash", "-n"], input=pod, text=True, check=True)

    warm = resolve(run(preset))
    assert warm.trial_name == warmup.name
    assert (
        warm.seed == 10042
        and warm.total_train_steps == warm.num_critic_only_steps == 30
    )
    assert warm.critic.path == warm.actor.path and warm.user_memory_init_path is None
    assert warm.actor.center_advantages
    # Both pod prechecks precede Stage A. The main precheck must work on a fresh run.
    fresh = resolve(run(arm, *main_args))
    assert Path(fresh.critic.path).is_relative_to(warmup / "checkpoints")
    assert fresh.user_memory_init_path == str(state)
    assert not state.exists()

    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_text("test")
    missing = run(arm, *main_args)
    assert missing.returncode and "user_memory_state.json" in missing.stderr

    def memory(config: ColBenchPPOConfig) -> OnlineUserMemory:
        pool = normalize_user_pool(config.econfig.user_pool)
        return OnlineUserMemory(
            [user.name for user in pool] or [config.econfig.user_llm]
        )

    saved = memory(warm)
    saved.step = 30
    saved.states[0].n = 128
    saved.states[0].long_sr = 0.625
    wrong_pool = {"0": {}} if n_users == 3 else {"0": {}, "1": {}, "2": {}}
    for changes in ({"step": 29}, {"states": wrong_pool}):
        state.write_text(json.dumps({**saved.state_dict(), **changes}))
        invalid = run(arm, *main_args)
        assert invalid.returncode and "Incomplete Memory" in invalid.stderr
    saved.save_state_file(state)
    main = resolve(run(arm, *main_args))
    assert main.trial_name == trial
    assert (
        main.seed == 42
        and main.total_train_steps == 160
        and main.num_critic_only_steps == 0
    )
    assert main.critic.path == str(checkpoint)
    assert main.user_memory_init_path == str(state)
    restored = memory(main)
    restored.load_stats_from_state_dict(
        load_user_memory_init_file(main.user_memory_init_path)
    )
    assert restored.states == saved.states and restored.step == 0
    assert not main.actor.center_advantages
    for stage in (warm, main):
        assert stage.critic_user_memory and stage.critic_user_scenario is (n_users == 1)
        assert len(stage.econfig.user_pool or []) == (0 if n_users == 1 else 3)
        if n_users == 1:
            assert stage.econfig.user_llm == "openai/Qwen/Qwen3.8-27B-FP8"
        assert stage.econfig.require_answer_format and stage.experiment_mode == "formal"
        assert stage.actor.adv_norm.std_level == "batch"
        assert stage.actor.gae_lambda_kwargs == {"alpha": 0.05}
        assert stage.critic_updates_before_actor == 0

    blind_tag = "1user-27b" if n_users == 1 else "3user"
    blind = study / f"warmup-vapo-{blind_tag}-colbench-s30-fmt"
    with pytest.raises(ValueError, match="matching memory"):
        dataclasses.replace(main, user_memory_init_path=str(blind / state.name))
    with pytest.raises(ValueError, match="matching memory"):
        dataclasses.replace(
            main,
            critic=dataclasses.replace(
                main.critic, path=str(blind / checkpoint.relative_to(warmup))
            ),
        )
    assert run(arm).returncode == submit().returncode == 2
    for conflict in (
        ("--defer-memory",),
        ("--critic-updates-before-actor", "1"),
        ("--actor-gae-lambda", "1.0"),
    ):
        assert (
            run(arm, *main_args, *conflict).returncode
            == submit(*main_args, *conflict).returncode
            == 2
        )
    assert (
        run(arm, *main_args, MAIN_SEED="43").returncode
        == submit(*main_args, "--seed", "43").returncode
        == 2
    )


def _vapo_memory_trainer(monkeypatch: pytest.MonkeyPatch) -> ColBenchPPOTrainer:
    """Keep ColBench initialization while bypassing distributed setup."""
    from unittest.mock import Mock

    from examples.colbench.trainer import ColBenchPPOTrainer

    from areal import PPOTrainer

    monkeypatch.setattr(PPOTrainer, "_init_impl", lambda self, config: None)
    trainer = object.__new__(ColBenchPPOTrainer)
    trainer.valid_dataloader = trainer.recover_info = None
    trainer.train_dataloader, trainer.rollout = Mock(), Mock()
    return trainer


def _vapo_warmup_snapshot() -> OnlineUserMemory:
    from examples.tau2.user_memory import OnlineUserMemory, UserMemoryState

    saved = OnlineUserMemory([user["name"] for user in DEFAULT_SEEN_EVAL_USER_POOL])
    saved.step = 30
    for uid in range(3):
        saved.states[uid] = UserMemoryState(
            uid / 4, (uid + 1) / 4, uid / 8, 100 * (uid + 1), 1280
        )
    return saved


@pytest.mark.parametrize("mode", ["reset", "pooled"])
def test_colbench_vapo_memory_init_reuses_ms_warmup(
    tmp_path: Path, vapo_dry_run_path: str, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Reuse the MS critic and change only the initial per-user statistics."""
    from unittest.mock import Mock

    from examples.tau2.user_memory import UserMemoryState

    arm = "3user_ensemble"
    run, resolve, submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, arm, "memory_scenario"
    )
    warmup = tmp_path / "colbench-user-aware-ppo/warmup-vapo-3user-ms-colbench-s30-fmt"
    checkpoint = warmup / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    state = warmup / "user_memory_state.json"
    baseline = "colbench-vapo-3user-ms-w30-fmt-nocenter"
    trial = f"{baseline}-{mode}"
    args = ("--no-adv-center", "--memory-init", mode)
    dry = submit(*args)
    assert dry.returncode == 0, dry.stderr
    assert warmup.name in dry.stdout and "reuse-only" in dry.stdout
    assert f"VAPO_MAIN_ARGS=({' '.join(args)})" in dry.stdout
    assert f'eval_and_prune_vapo_arm "$STUDY_ROOT/{trial}"' in dry.stdout
    assert run(arm, *args).returncode != 0
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_text("test")
    saved = _vapo_warmup_snapshot()
    saved.save_state_file(state)

    control = resolve(run(arm, "--no-adv-center"))
    assert control.trial_name == baseline and control.vapo_memory_init == "inherit"
    main = resolve(run(arm, *args))
    assert main.trial_name == trial and main.vapo_memory_init == mode
    assert main.critic.path == control.critic.path == str(checkpoint)
    assert main.user_memory_init_path == control.user_memory_init_path == str(state)
    assert main.critic_user_memory and main.critic_user_scenario
    assert main.seed == 42 and main.total_train_steps == 160
    assert not main.actor.center_advantages and main.critic_updates_before_actor == 0
    for invalid in (
        {"vapo_memory_init": "inherit"},
        {"trial_name": baseline},
        {"user_memory_init_path": None},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(main, **invalid)

    trainer = _vapo_memory_trainer(monkeypatch)
    trainer._init_impl(control)
    assert trainer._user_memory.states == saved.states
    trainer._init_impl(main)
    memory = trainer._user_memory
    expected = (
        UserMemoryState()
        if mode == "reset"
        else UserMemoryState(0.25, 0.5, 0.125, 200, 1280)
    )
    assert memory.step == 0 and memory.states == dict.fromkeys(range(3), expected)
    memory.update_user(0, [1.0], [0.0], [300])
    assert (
        memory.states[0].n == expected.n + 1
        and memory.states[0].long_sr > expected.long_sr
    )
    assert memory.states[1] == memory.states[2] == expected
    assert json.loads(state.read_text()) == saved.state_dict()

    saved.states[0].n -= 1
    saved.save_state_file(state)
    with pytest.raises(ValueError, match="n=1280"):
        trainer._init_impl(main)
    # Recovery must resume updated memory even when the warmup is unavailable.
    memory.step = 1
    trainer.recover_info = Mock(trainer_state={"user_memory": memory.state_dict()})
    trainer.recover_info.last_step_info = Mock(
        epoch=0, epoch_step=0, steps_per_epoch=160
    )
    trainer._init_impl(main)
    assert trainer._user_memory.state_dict() == memory.state_dict()

    for bad in (
        args[1:],
        (*args, "--defer-memory"),
        (*args, "--critic-updates-before-actor", "1"),
        ("--no-adv-center", "--memory-init", "unknown"),
    ):
        assert run(arm, *bad).returncode == submit(*bad).returncode == 2
    assert (
        run(arm, *args, MAIN_SEED="43").returncode
        == submit(*args, "--seed", "43").returncode
        == 2
    )


@pytest.mark.parametrize(
    ("critic_input", "warmup_input", "warmup_tag", "suffix"),
    [
        ("scenario", "memory_scenario", "ms", "from-ms"),
        ("memory_scenario", "scenario", "scenario", "from-scenario"),
        ("memory_scenario", None, "ms", "align"),
    ],
)
def test_colbench_vapo_cross_warmup_and_alignment(
    tmp_path: Path,
    vapo_dry_run_path: str,
    monkeypatch: pytest.MonkeyPatch,
    critic_input: str,
    warmup_input: str | None,
    warmup_tag: str,
    suffix: str,
) -> None:
    """Reuse the selected critic and inherit its exact statistics only for MS."""
    import subprocess

    from examples.colbench.train import colbench_config_summary

    arm = "3user_ensemble"
    run, resolve, submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, arm, critic_input
    )
    study = tmp_path / "colbench-user-aware-ppo"
    warmup = study / f"warmup-vapo-3user-{warmup_tag}-colbench-s30-fmt"
    checkpoint = warmup / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    state = warmup / "user_memory_state.json"
    align = suffix == "align"
    use_memory = critic_input == "memory_scenario"
    main_tag = "ms" if use_memory else "scenario"
    baseline = f"colbench-vapo-3user-{main_tag}-w30-fmt-nocenter"
    trial = f"{baseline}-{suffix}"
    option = (
        ("--align-user-adv-mean",) if align else ("--warmup-critic-input", warmup_input)
    )
    args = ("--no-adv-center", *option)
    dry = submit(*option, "--no-adv-center")
    assert dry.returncode == 0, dry.stderr
    plan, pod = dry.stdout.split("set -euo pipefail\n", maxsplit=1)
    assert f"stage_a_warmup  : {warmup.name} (steps=30, warmup_seed=10042" in plan
    assert f"{warmup_input or critic_input} critic, reuse-only" in plan
    assert f"stage_b_vapo    : {trial} " in plan
    job = plan.split("job=")[1].split()[0]
    assert len(job) <= 46 and job.endswith(f"-nocenter-{suffix}")
    assert f'VAPO_CRITIC_INPUT="{critic_input}"' in pod
    assert f'WARMUP_3USER_ARM="{warmup.name}"' in pod
    assert f"VAPO_MAIN_ARGS=({' '.join(args)})" in pod
    assert f'eval_and_prune_vapo_arm "$STUDY_ROOT/{trial}"' in pod
    assert f".lock-{trial}" in pod
    subprocess.run(["bash", "-n"], input=pod, text=True, check=True)

    missing = run(arm, *args)
    assert missing.returncode == 1 and warmup.name in missing.stderr
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_text("test")
    saved = _vapo_warmup_snapshot()
    if use_memory:
        missing = run(arm, *args)
        assert missing.returncode and state.name in missing.stderr
        saved.save_state_file(state)
    main = resolve(run(arm, *args))
    assert main.trial_name == trial and Path(main.cluster.fileroot) == study / trial
    assert main.seed == 42 and main.total_train_steps == 160
    assert main.num_critic_only_steps == main.critic_updates_before_actor == 0
    assert (
        main.econfig.require_answer_format and main.econfig.reward_mode == "pass_frac"
    )
    assert len(main.econfig.user_pool) == 3
    assert main.critic.path == str(checkpoint)
    assert main.critic_user_scenario and main.critic_user_memory is use_memory
    assert main.vapo_scenario_only is (not use_memory)
    assert main.user_memory_init_path == (str(state) if use_memory else None)
    assert main.vapo_memory_init == "inherit" and not main.vapo_defer_memory
    assert not main.actor.center_advantages and main.actor.adv_norm.std_level == "batch"
    assert main.vapo_warmup_input == warmup_input
    assert main.actor.align_user_adv_mean is align
    summary = colbench_config_summary(
        main, bind_schedule_and_episodes(main, 10000), 0, {}
    )
    assert summary["vapo_warmup_input"] == warmup_input
    assert summary["align_user_adv_mean"] is align
    if align:
        control = resolve(run(arm, "--no-adv-center"))
        assert control.trial_name == baseline
        assert (
            control.vapo_warmup_input is None and not control.actor.align_user_adv_mean
        )
        assert main.actor == dataclasses.replace(
            control.actor, trial_name=trial, align_user_adv_mean=True
        )
        assert main.critic == dataclasses.replace(control.critic, trial_name=trial)

    trainer = _vapo_memory_trainer(monkeypatch)
    trainer.config = main
    trainer._init_impl(main)
    for metadata in (
        trainer._extra_recovery_trainer_state(),
        trainer._expected_recovery_trainer_state(main),
    ):
        assert metadata.get("vapo_warmup_input") == warmup_input
        assert metadata.get("align_user_adv_mean", False) is align
    assert trainer._user_memory.step == 0
    if use_memory:
        assert trainer._user_memory.states == saved.states
        assert json.loads(state.read_text()) == saved.state_dict()
        saved.states[1].n -= 1
        saved.save_state_file(state)
        invalid = run(arm, *args)
        assert invalid.returncode and "1280" in invalid.stderr
        with pytest.raises(ValueError, match="1280"):
            trainer._init_impl(main)
        saved.states[1].n += 1
        saved.save_state_file(state)
    else:
        assert all(st.n == 0 for st in trainer._user_memory.states.values())

    if align:
        trial43 = trial.replace("-fmt-", "-fmt-seed43-")
        dry43 = submit(*args, "--seed", "43")
        assert dry43.returncode == 0, dry43.stderr
        assert f"stage_b_vapo    : {trial43} " in dry43.stdout
        assert f"stage_a_warmup  : {warmup.name} " in dry43.stdout
        replica = resolve(run(arm, *args, MAIN_SEED="43"))
        assert replica.seed == 43 and replica.trial_name == trial43
        assert replica.actor.align_user_adv_mean and not replica.actor.center_advantages
        assert replica.critic.path == main.critic.path
        assert replica.user_memory_init_path == main.user_memory_init_path
        assert replica.econfig.require_answer_format
        with pytest.raises(ValueError):
            dataclasses.replace(replica, seed=42)

    other = "scenario" if warmup_tag == "ms" else "ms"
    wrong = study / f"warmup-vapo-3user-{other}-colbench-s30-fmt"
    for overrides in (
        {"seed": 43},
        {"trial_name": baseline},
        {
            "critic": dataclasses.replace(
                main.critic, path=str(wrong / checkpoint.relative_to(warmup))
            )
        },
        {"user_memory_init_path": str(wrong / state.name)},
        {"actor": dataclasses.replace(main.actor, align_user_adv_mean=not align)},
        {"vapo_warmup_input": "scenario" if align else None},
        {"actor": dataclasses.replace(main.actor, user_adv_norm=True)},
        {"vapo_memory_init": "reset"},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(main, **overrides)

    for bad in (
        option,
        (*args, "--defer-memory"),
        (*args, "--memory-init", "pooled"),
        (*args, "--critic-updates-before-actor", "1"),
        (*args, "--actor-gae-lambda", "1.0"),
        ("--no-adv-center", "--warmup-critic-input", critic_input),
        ("--no-adv-center", "--warmup-critic-input", "blind"),
        (*args, "--warmup-critic-input", "scenario")
        if align
        else (*args, "--align-user-adv-mean"),
    ):
        assert run(arm, *bad).returncode == submit(*bad).returncode == 2
    for changes in (
        {"WARMUP_STEPS": "0"},
        {"WARMUP_SEED": "10043"},
        {"MAIN_SEED": "44" if suffix in ("from-ms", "align") else "43"},
        {"TRAIN_STEPS": "159"},
        {"REQUIRE_ANSWER_FORMAT": "0"},
        {"REWARD_MODE": "strict_pass"},
    ):
        assert (
            run(arm, *args, **changes).returncode
            == submit(*args, **changes).returncode
            == 2
        )
    assert run("warmup_3user", *args).returncode == 2
    single, _, single_submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, "1user_27b", critic_input
    )
    if suffix != "from-ms":
        assert (
            single("1user_27b", *args).returncode
            == single_submit(*args).returncode
            == 2
        )


@pytest.mark.parametrize(
    ("arm", "users", "seed"),
    [("3user_ensemble", "3user", 43), ("1user_27b", "1user-27b", 42)],
)
def test_colbench_scenario_from_matched_ms(
    tmp_path, vapo_dry_run_path, arm, users, seed
):
    run, resolve, submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, arm, "scenario"
    )
    options = ("--no-adv-center", "--warmup-critic-input", "memory_scenario")
    warm = f"warmup-vapo-{users}-ms-colbench-s30-fmt"
    path = (
        tmp_path
        / "colbench-user-aware-ppo"
        / warm
        / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    )
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_text("test")
    tag = "-seed43" if seed == 43 else ""
    trial = f"colbench-vapo-{users}-scenario-w30-fmt{tag}-nocenter-from-ms"
    plan = submit(*options, "--seed", str(seed))
    assert plan.returncode == 0, plan.stderr
    assert f"stage_a_warmup  : {warm} " in plan.stdout and "reuse-only" in plan.stdout
    assert f"stage_b_vapo    : {trial} " in plan.stdout
    cfg = resolve(run(arm, *options, MAIN_SEED=str(seed)))
    assert cfg.seed == seed and cfg.trial_name == trial and cfg.critic.path == str(path)
    assert cfg.critic_user_scenario and not cfg.critic_user_memory
    assert cfg.user_memory_init_path is None and cfg.econfig.require_answer_format
    assert not cfg.actor.center_advantages and cfg.actor.adv_norm.std_level == "batch"
    assert len(cfg.econfig.user_pool or []) == (3 if users == "3user" else 0)
    assert submit(*options, "--seed", "44").returncode == 2


def test_colbench_vapo_shuffled_memory_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only shuffled MS pretraining may supply the shuffled Scenario-only trial."""
    config_path = (
        Path(__file__).resolve().parents[1]
        / "examples/colbench/config_colbench_vapo.yaml"
    )
    warmup = tmp_path / "warmup-vapo-3user-ms-shuffle-colbench-s30-fmt"
    checkpoint = warmup / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    trial = "colbench-vapo-3user-scenario-w30-fmt-nocenter-from-ms-shuffle"
    common = ["--config", str(config_path), "critic_user_scenario=true"]
    warm, _ = load_expr_config(
        [
            *common,
            f"trial_name={warmup.name}",
            f"cluster.fileroot={warmup}",
            "critic.path=${actor.path}",
            "seed=10042",
            "total_train_steps=30",
            "num_critic_only_steps=30",
            "critic_user_memory=true",
            "+vapo_shuffle_warmup_memory=true",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(warm)
    trainer = _vapo_memory_trainer(monkeypatch)
    trainer.config = warm
    trainer._init_impl(warm)
    assert trainer._expected_recovery_trainer_state(warm)["vapo_shuffle_warmup_memory"]
    assert trainer._extra_recovery_trainer_state()["vapo_shuffle_warmup_memory"]
    for overrides in (
        {"vapo_shuffle_warmup_memory": False},
        {"seed": 42},
        {"num_critic_only_steps": 0},
        {"critic_memory_include_user_name": False},
        {"critic_user_scenario": False},
        {"user_memory_init_path": str(warmup / "user_memory_state.json")},
        {"trial_name": warmup.name.replace("-shuffle", "")},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(warm, **overrides)

    main, _ = load_expr_config(
        [
            *common,
            f"trial_name={trial}",
            f"cluster.fileroot={tmp_path / trial}",
            f"critic.path={checkpoint}",
            "+vapo_warmup_input=memory_scenario_shuffle",
            "+vapo_scenario_only=true",
            "+actor.center_advantages=false",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(main)
    assert not main.vapo_shuffle_warmup_memory and not main.critic_user_memory
    assert main.user_memory_init_path is None
    for overrides in (
        {"vapo_shuffle_warmup_memory": True},
        {"vapo_warmup_input": "memory_scenario"},
        {"user_memory_init_path": str(warmup / "user_memory_state.json")},
        {
            "critic": dataclasses.replace(
                main.critic, path=str(checkpoint).replace("-shuffle", "")
            )
        },
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(main, **overrides)


def test_colbench_shuffle_trajectory_memory_before_padding() -> None:
    """Shuffle intact previous-step blocks while keeping rewards and updates real."""
    import random
    from types import SimpleNamespace

    import torch

    from examples.colbench.trainer import ColBenchPPOTrainer

    trainer = object.__new__(ColBenchPPOTrainer)
    trainer.config = SimpleNamespace(
        algorithm="vapo",
        seed=10042,
        max_skipped_tasks_per_epoch=0,
        critic_user_memory=True,
        vapo_shuffle_warmup_memory=True,
    )
    trainer.actor = SimpleNamespace(parallel_strategy=SimpleNamespace(dp_size=2))
    trainer.rollout = SimpleNamespace()
    trainer.tokenizer = FakeChatMLTokenizer()
    memory = _vapo_warmup_snapshot()
    trainer._user_memory = memory
    memory.step = 1
    uids = [0, 0, 0, 1, 1, 2]
    blocks = [memory.render_critic_memory_prefix(uid) for uid in uids]

    def prepare(**kwargs):
        return [
            {
                "input_ids": torch.tensor([[i, i + 1] for i in rows]),
                "attention_mask": torch.ones((len(rows), 2), dtype=torch.bool),
                "loss_mask": torch.tensor([[0, 1]] * len(rows)),
                "rewards": torch.tensor([uids[i] / 2 for i in rows]),
                "user_id": torch.tensor([uids[i] for i in rows]),
                "critic_prefix_input_ids": torch.tensor([[65 + i] for i in rows]),
                "critic_prefix_lengths": torch.ones(len(rows), dtype=torch.long),
            }
            for rows in (range(3), range(3, 5), range(5, 6))
        ]

    def read_blocks(batch):
        return [
            trainer.tokenizer.decode(row[:length].tolist())
            for group in batch[:3]
            for row, length in zip(
                group["critic_prefix_input_ids"],
                group["critic_prefix_lengths"],
                strict=True,
            )
        ]

    def attach_scenarios(prefixes):
        return [prefix + chr(65 + i) for i, prefix in enumerate(prefixes)]

    state = random.getstate()
    original = prepare()
    batch = trainer._prepare_training_batch(prepare)
    assert len(batch) == 4 and batch[-1]["is_padding"].all()
    assert random.getstate() == state
    for before, after in zip(original, batch[:3], strict=True):
        for key in ("input_ids", "user_id", "rewards", "loss_mask"):
            torch.testing.assert_close(before[key], after[key])
    prefixes = read_blocks(batch)
    assert prefixes != attach_scenarios(blocks)
    assert sorted(prefix[:-1] for prefix in prefixes) == sorted(blocks)
    assert [prefix[-1] for prefix in prefixes] == list("ABCDEF")
    assert read_blocks(trainer._prepare_training_batch(prepare)) == prefixes

    trainer.config.vapo_shuffle_warmup_memory = False
    control = trainer._prepare_training_batch(prepare)
    assert read_blocks(control) == attach_scenarios(blocks)
    expected = _vapo_warmup_snapshot()
    expected.load_state_dict(memory.state_dict())
    expected.process_batch(control)
    trainer.config.vapo_shuffle_warmup_memory = True
    trainer._process_rollout_batch(batch)
    assert memory.state_dict() == expected.state_dict()
    assert [memory.states[i].n for i in range(3)] == [1283, 1282, 1281]
    assert read_blocks(batch) == prefixes
    updated = [memory.render_critic_memory_prefix(uid) for uid in uids]
    assert blocks != updated
    next_batch = read_blocks(trainer._prepare_training_batch(prepare))
    trainer._user_memory = _vapo_warmup_snapshot()
    trainer._user_memory.load_state_dict(memory.state_dict())
    assert read_blocks(trainer._prepare_training_batch(prepare)) == next_batch
    assert sorted(prefix[:-1] for prefix in next_batch) == sorted(updated)
    assert [p.split("interactions:")[0] for p in next_batch] != [
        p.split("interactions:")[0] for p in prefixes
    ]


def test_colbench_vapo_memory_init_pools_raw_statistics_by_count() -> None:
    """Unequal counts distinguish a weighted pool from a mean across users."""
    from examples.colbench.trainer import apply_vapo_memory_init
    from examples.tau2.user_memory import OnlineUserMemory, UserMemoryState

    memory = OnlineUserMemory(["a", "b"])
    memory.states[0] = UserMemoryState(0, 1, 0, 100, 1)
    memory.states[1] = UserMemoryState(1, 0, 0.25, 200, 3)
    apply_vapo_memory_init(memory, "pooled")
    assert memory.states == {
        uid: UserMemoryState(0.75, 0.25, 0.1875, 175, n) for uid, n in enumerate([1, 3])
    }


def test_colbench_vapo_defer_memory_starts_empty_after_scenario_warmup(
    tmp_path: Path,
) -> None:
    import os
    import re
    import subprocess
    import sys

    import yaml

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts/colbench"
    env = {
        **os.environ,
        "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
        "REQUIRE_ANSWER_FORMAT": "1",
        "VAPO_CRITIC_INPUT": "memory_scenario",
        "PYTHON_BIN": sys.executable,
    }

    def check(preset, *options):
        proc = subprocess.run(
            [
                "bash",
                str(scripts / "run_colbench_vapo.sh"),
                preset,
                "formal",
                "--check-config",
                "--defer-memory",
                *options,
            ],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
        text = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)
        return yaml.safe_load(text.split("ColBench PPO resolved summary:\n")[1])

    warm = check("warmup_3user")
    assert warm["trial_name"] == "warmup-vapo-3user-scenario-colbench-s30-fmt"
    assert warm["num_critic_only_steps"] == 30
    assert warm["critic_user_scenario"] and not warm["critic_user_memory"]
    assert warm["user_memory_init_path"] is None

    with pytest.raises(subprocess.CalledProcessError) as missing:
        check("3user_ensemble", "--no-adv-center")
    assert "completed Stage-A" in missing.value.stderr

    stage_a = tmp_path / "colbench-user-aware-ppo" / warm["trial_name"]
    critic = stage_a / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    critic.mkdir(parents=True)
    (critic / "config.json").write_text("{}")
    (critic / "model.safetensors").write_text("test")
    # A diagnostic state can exist on disk but must not seed the main critic.
    (stage_a / "user_memory_state.json").write_text("invalid")
    main = check("3user_ensemble")
    assert main["trial_name"] == "colbench-vapo-3user-ms-w30-fmt-defermem"
    assert main["critic_path"] == str(critic)
    assert main["critic_user_scenario"] and main["critic_user_memory"]
    assert main["user_memory_init_path"] is None
    assert main["adv_norm_center"] and main["critic_gae_lambda"] == 1.0
    assert main["gae_lambda_kwargs"] == {"alpha": 0.05}

    combined = check("3user_ensemble", "--no-adv-center")
    assert combined == {
        **main,
        "trial_name": "colbench-vapo-3user-ms-w30-fmt-nocenter-defermem",
        "adv_norm_center": False,
    }
    assert combined["adv_norm_std_level"] == "batch"

    stub = tmp_path / "rjob"
    stub.write_text(
        '#!/bin/bash\nset -eu\n[[ " $* " == *" --dry-run True "* ]]\n'
        'printf "%s\\n" "${@: -1}"\n'
    )
    stub.chmod(0o755)
    env["PATH"] = f"{tmp_path}:{os.environ['PATH']}"

    def submit(*options, critic_input="memory_scenario", arm="3user_ensemble"):
        return subprocess.run(
            [
                "bash",
                str(scripts / "submit_colbench_vapo_4gpu_rjob.sh"),
                "--arm",
                arm,
                "--critic-input",
                critic_input,
                "--defer-memory",
                "--priority",
                "2",
                "--node-tag",
                "auto",
                *options,
                "--dry-run",
            ],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
        )

    plan = submit()
    assert plan.returncode == 0, plan.stderr
    assert "reuse-only" not in plan.stdout
    assert warm["trial_name"] in plan.stdout and main["trial_name"] in plan.stdout
    assert "--positive-tags auto" not in plan.stdout
    combo = submit("--no-adv-center")
    assert combo.returncode == 0, combo.stderr
    assert "reuse-only" in combo.stdout and warm["trial_name"] in combo.stdout
    pod = combo.stdout.split("set -euo pipefail\n", maxsplit=1)[1]
    assert "VAPO_MAIN_ARGS=(--defer-memory --no-adv-center)" in pod
    assert f".lock-{combined['trial_name']}" in pod
    assert f'eval_and_prune_vapo_arm "$STUDY_ROOT/{combined["trial_name"]}"' in pod
    subprocess.run(["bash", "-n"], input=pod, text=True, check=True)
    for bad in (
        submit(critic_input="blind"),
        submit(arm="1user_27b"),
        submit("--no-adv-center", critic_input="blind"),
        submit("--no-adv-center", "--require-answer-format", "0"),
        submit("--no-adv-center", "--no-adv-norm"),
        submit("--actor-gae-lambda", "1.0"),
        submit("--require-answer-format", "0"),
    ):
        assert bad.returncode == 2


def test_colbench_offline_eval_require_answer_format_and_vapo_fmt_isolation(
    monkeypatch,
):
    """Offline Stage-1/Stage-2 evaluators enforce Turn-10 format gate when enabled,
    and VAPO `--require-answer-format 1` isolates warmup dir and passes `--require-answer-format`."""
    import subprocess

    from examples.colbench import async_eval
    from examples.tau2.user_memory import UserPoolEntry
    from scripts.benchmark.eval import eval_colbench_backend as cb

    task = {
        "problem_description": "Write add(a, b).",
        "ground_truth": "def add(a, b):\n    return a + b\n",
        "test_cases": {"t1": "add(1, 2)", "t2": "add(3, 4)"},
    }

    # 1. Stage-2 run_single_episode: Turn-1 unformatted (max_steps=1) -> gated to 0.0
    monkeypatch.setattr(
        cb,
        "_chat_complete",
        lambda *a, **kw: ("```python\ndef add(a, b):\n    return a + b\n```", 10, 12),
    )
    rec_raw = cb.run_single_episode(
        0,
        task,
        agent_url="http://127.0.0.1:1",
        agent_model="m",
        user_url="http://127.0.0.1:2",
        user_model="u",
        user_api_key="k",
        user_disable_thinking=True,
        max_steps=1,
        require_answer_format=False,
    )
    rec_fmt = cb.run_single_episode(
        0,
        task,
        agent_url="http://127.0.0.1:1",
        agent_model="m",
        user_url="http://127.0.0.1:2",
        user_model="u",
        user_api_key="k",
        user_disable_thinking=True,
        max_steps=1,
    )
    assert rec_raw["strict_pass"] == 1.0 and rec_raw["has_answer_format"] is False
    assert (
        rec_fmt["strict_pass"] == 0.0
        and rec_fmt["pass_frac"] == 0.0
        and rec_fmt["raw_strict_pass"] == 1.0
        and rec_fmt["has_answer_format"] is False
    )

    # Correct code before the tag does not rescue a wrong submission.
    monkeypatch.setattr(
        cb,
        "_chat_complete",
        lambda *a, **kw: (
            "def add(a,b): return a+b\nI WANT TO ANSWER:\ndef add(a,b): return a-b",
            10,
            15,
        ),
    )
    wrong = cb.run_single_episode(
        0,
        task,
        agent_url="http://127.0.0.1:1",
        agent_model="m",
        user_url="http://127.0.0.1:2",
        user_model="u",
        user_api_key="k",
        user_disable_thinking=True,
        max_steps=1,
        require_answer_format=True,
    )
    assert wrong["has_answer_format"] and wrong["strict_pass"] == 0
    assert wrong["answer"].strip() == "def add(a,b): return a-b"

    # With explicit I WANT TO ANSWER: tag on Turn 1 -> passes under format gate!
    monkeypatch.setattr(
        cb,
        "_chat_complete",
        lambda *a, **kw: (
            "I WANT TO ANSWER:\n```python\ndef add(a, b):\n    return a + b\n```",
            10,
            15,
        ),
    )
    rec_ok = cb.run_single_episode(
        0,
        task,
        agent_url="http://127.0.0.1:1",
        agent_model="m",
        user_url="http://127.0.0.1:2",
        user_model="u",
        user_api_key="k",
        user_disable_thinking=True,
        max_steps=1,
        require_answer_format=True,
    )
    assert rec_ok["strict_pass"] == 1.0 and rec_ok["has_answer_format"] is True

    # 2. Stage-1 async_eval._eval_one_task: same format gate
    monkeypatch.setattr(
        async_eval,
        "_http_post_json",
        lambda *a, **kw: {
            "choices": [
                {
                    "message": {
                        "content": "```python\ndef add(a, b):\n    return a + b\n```"
                    }
                }
            ],
            "usage": {"completion_tokens": 12},
        },
    )
    u_entry = UserPoolEntry(
        name="qwen38-27b",
        user_llm="openai/Qwen/Qwen3.8-27B-FP8",
        user_llm_base_url="http://127.0.0.1:23000/v1",
        user_llm_api_key_env="TAU2_LOCAL_USER_API_KEY",
    )
    s1_fmt = async_eval._eval_one_task(
        0,
        task,
        policy_base_url="http://127.0.0.1:1",
        policy_model_name="m",
        policy_api_key="k",
        user_entry=u_entry,
        max_steps=1,
        max_completion_tokens=64,
        temperature=0.0,
        prompt_format="chat",
        human_char_limit=400,
        unit_test_timeout=5.0,
        request_timeout=10.0,
    )
    assert (
        s1_fmt["strict_pass"] == 0.0
        and s1_fmt["pass_frac"] == 0.0
        and s1_fmt["raw_strict_pass"] == 1.0
        and s1_fmt["has_answer_format"] is False
    )

    # 3. VAPO RJob submitter --require-answer-format 1 isolates warmup dir and passes flag to offline eval
    repo_root = Path(__file__).resolve().parents[1]
    dry = subprocess.run(
        [
            "bash",
            str(
                repo_root / "scripts" / "colbench" / "submit_colbench_vapo_4gpu_rjob.sh"
            ),
            "--arm",
            "3user_ensemble",
            "--require-answer-format",
            "1",
            "--node-tag",
            "0111",
            "--priority",
            "3",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "warmup-vapo-3user-colbench-s30-fmt" in dry.stdout
    assert "colbench-vapo-3user-w30-fmt" in dry.stdout
    assert "fmt_gate=1" in dry.stdout
    assert "--privileged" not in dry.stdout
    script_txt = (
        repo_root / "scripts" / "colbench" / "submit_colbench_vapo_4gpu_rjob.sh"
    ).read_text(encoding="utf-8")
    assert "eval_fmt_args=(--require-answer-format)" in script_txt


def test_gigpo_step_expansion_exact_observations_and_revisits():
    import torch

    from examples.colbench.gigpo import compute_gigpo_advantages

    def normalize(values):
        x = torch.tensor(values)
        return (x - x.mean()) / (x.std() + 1e-6)

    actual, stats = compute_gigpo_advantages(
        torch.tensor([1.0, 0.5]),
        [["task", "same", "again", "again"], ["task", "same ", "same"]],
    )
    episode = normalize([1.0] * 4 + [0.5] * 3)
    first = normalize([0.95**3, 0.5 * 0.95**2])
    cross = normalize([0.95**2, 0.5])
    revisit = normalize([0.95, 1.0])
    expected = torch.zeros((2, 4))
    expected[0] = episode[0] + torch.stack([first[0], cross[0], *revisit])
    expected[1, :3] = episode[-1] + torch.stack([first[1], torch.tensor(0.0), cross[1]])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert stats["gigpo/later_cross_actions"] == 2
    assert stats["gigpo/later_revisit_nonzero"] == 2
    assert stats["gigpo/actions"] == 7

    tied, _ = compute_gigpo_advantages(torch.full((7,), 0.7), [["task"]] * 7)
    assert tied.count_nonzero() == 0
    with pytest.raises(ValueError, match="different initial observations"):
        compute_gigpo_advantages(torch.ones(2), [["a"], ["b"]])


def test_gigpo_workflow_uses_only_observed_truncated_text(monkeypatch):
    from examples.colbench import workflow

    async def fake_user(*args, **kwargs):
        return " 话\nignored", 3

    monkeypatch.setattr(ColBenchRolloutWorkflow, "_query_user_simulator", fake_user)
    monkeypatch.setattr(workflow, "grade_python_solution", lambda *args: (1.0, True))
    tok = FakeChatMLTokenizer()
    wf = ColBenchRolloutWorkflow(
        econfig={
            "max_steps": 2,
            "human_response_char_limit": 3,
            "user_llm": "test",
            "user_llm_base_url": "unused",
        },
        gconfig={"max_new_tokens": 256, "temperature": 1.0},
        tokenizer_path=tok,
        gigpo=True,
    )
    task = {"problem_description": "题", "ground_truth": "ref", "test_cases": {}}
    eng = FakeInferenceEngine(tok, [("question", True), ("draft", True)])
    result = asyncio.run(wf.arun_episode(eng, task))
    assert json.loads(result["gigpo_observations"].numpy().tobytes()) == ["题", " 话\n"]
    assert result["rewards"].item() == 0
    wf.context_window_tokens = len(eng.calls[1])
    truncated = asyncio.run(
        wf.arun_episode(FakeInferenceEngine(tok, [("question", True)]), task)
    )
    assert json.loads(truncated["gigpo_observations"].numpy().tobytes()) == ["题"]


def test_gigpo_trainer_actor_alignment_padding_and_contract(tmp_path):
    from types import SimpleNamespace

    import torch

    from examples.colbench.gigpo import encode_observations, token_advantages
    from examples.colbench.trainer import ColBenchPPOTrainer

    from areal.trainer.ppo.actor import PPOActor
    from areal.utils.data import concat_padded_tensors

    root = Path(__file__).resolve().parents[1]
    trial = "colbench-gigpo-3user-groupmixed-fmt"
    cfg, _ = load_expr_config(
        [
            "--config",
            str(root / "examples/colbench/config_colbench_multi_user_grpo.yaml"),
            f"trial_name={trial}",
            f"cluster.fileroot={tmp_path / trial}",
            "algorithm=gigpo",
            "actor.reward_norm=null",
        ],
        ColBenchPPOConfig,
    )
    validate_colbench_recipe(cfg)
    ColBenchPPOTrainer.validate_config(cfg)
    assert cfg.actor.gigpo and cfg.critic is None and cfg.num_critic_only_steps == 0
    cfg.econfig.require_answer_format = False
    with pytest.raises(ValueError, match="GiGPO"):
        validate_colbench_recipe(cfg)
    cfg.econfig.require_answer_format = True

    def episode(two_turns):
        ids = torch.tensor([[-1, 0, 0, -1, 1] if two_turns else [-1, -1, 0]])
        return {
            "input_ids": torch.ones_like(ids),
            "logprobs": torch.zeros_like(ids, dtype=torch.float32),
            "loss_mask": ids.ge(0).int(),
            "attention_mask": torch.ones_like(ids, dtype=torch.bool),
            "turn_ids": ids.int(),
            "rewards": torch.tensor([float(two_turns)]),
            "gigpo_observations": encode_observations(
                ["task", "猫"] if two_turns else ["task"]
            )[None],
        }

    group = concat_padded_tensors([episode(True), episode(False)] * 4)
    trainer = object.__new__(ColBenchPPOTrainer)
    trainer.config = cfg
    trainer._user_memory = None
    trainer.actor = SimpleNamespace(parallel_strategy=SimpleNamespace(dp_size=2))
    trainer.rollout = SimpleNamespace()
    with pytest.raises(ValueError, match="complete prompt"):
        trainer._prepare_training_batch(lambda **kw: [episode(True)])
    with pytest.raises(ValueError, match="turn IDs"):
        token_advantages(
            group["rewards"],
            group["gigpo_observations"],
            torch.zeros_like(group["turn_ids"]),
            group["loss_mask"],
        )
    batch = trainer._prepare_training_batch(lambda **kw: [group])
    assert trainer._batch_counts["gigpo/actions"] == 12
    assert "gigpo_observations" not in group
    actor = PPOActor(cfg.actor, engine=None)
    real, dummy = actor.compute_advantages(batch)
    assert dummy["advantages"].count_nonzero() == 0
    ep = torch.tensor([1.0, 1.0, 0.0] * 4)
    first = torch.tensor([0.95, 0.0] * 4)
    ep = (ep - ep.mean()) / (ep.std() + 1e-6)
    first = (first - first.mean()) / (first.std() + 1e-6)
    expected = torch.tensor(
        [
            [ep[0] + first[0], ep[0] + first[0], 0, ep[0], 0],
            [0, ep[2] + first[1], 0, 0, 0],
        ]
        * 4
    )
    torch.testing.assert_close(real["advantages"], expected, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="token-aligned"):
        actor.compute_advantages([real])


def test_gigpo_launchers_emit_one_group_mixed_arm(tmp_path):
    import os
    import subprocess

    root = Path(__file__).resolve().parents[1]
    # Capture the pod program even on a host without the cluster client.
    stub = tmp_path / "rjob"
    stub.write_text('#!/bin/bash\nset -eu\nprintf "%s\\n" "${!#}"\n')
    stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
        "ONLINE_EVAL_ENABLED": "0",
        "CHECKPOINT_EVERY": "20",
    }
    preset = "gigpo_3user_groupmixed"
    trial = "colbench-gigpo-3user-groupmixed-fmt"
    command = [
        "bash",
        "scripts/train/submit_colbench_train.sh",
        "--arm",
        preset,
        "--dry-run",
    ]
    run = subprocess.run(
        command, cwd=root, env=env, capture_output=True, text=True, check=True
    )
    pod = run.stdout
    assert "--priority 2 --gpu 4" in pod
    assert "epochs=1 steps=160 ckpt_every=20" in pod
    assert 'USE_WARMUP="0"' in pod and 'REQUIRE_ANSWER_FORMAT="1"' in pod
    assert f'.lock-{trial}"' in pod
    assert f'run_colbench_grpo.sh" "{preset}" "{trial}" formal' in pod
    assert f'eval_and_prune_arm "$STUDY_ROOT/{trial}" "3user"' in pod
    assert 'arm_unseen_pool="unseen4"' in pod
    assert pod.count("eval_fmt_args[@]+") == 2
    bad = subprocess.run(
        command + ["--require-answer-format", "0"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2 and "format-gated" in bad.stderr
    check = subprocess.run(
        [
            "bash",
            "scripts/colbench/run_colbench_grpo.sh",
            preset,
            trial,
            "formal",
            "--check-config",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for field in [
        f"trial_name: {trial}",
        "algorithm: gigpo",
        "effective_episodes: 20480",
        "num_critic_only_steps: 0",
        "critic_path: null",
        "saver_freq_steps: 20",
        "require_answer_format: true",
    ]:
        assert field in check.stdout + check.stderr


def test_colbench_shuffle_launcher(tmp_path, vapo_dry_run_path):
    arm = "3user_ensemble"
    run, resolve, submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, arm, "scenario"
    )
    opts = ("--no-adv-center", "--warmup-critic-input", "memory_scenario_shuffle")
    stage_a = ("--critic-input", "memory_scenario", "--shuffle-warmup-memory")
    plan = submit(*opts)
    assert plan.returncode == 0, plan.stderr
    assert "reuse-only" not in plan.stdout
    assert "VAPO_WARMUP_ARGS=(" + " ".join(stage_a) + ")" in plan.stdout
    assert "VAPO_MAIN_ARGS=(" + " ".join(opts) + ")" in plan.stdout
    warm = resolve(run("warmup_3user", *stage_a))
    assert warm.vapo_shuffle_warmup_memory and warm.seed == 10042
    assert warm.critic_user_scenario and warm.critic_user_memory
    assert warm.critic.path == warm.actor.path
    assert warm.trial_name == "warmup-vapo-3user-ms-shuffle-colbench-s30-fmt"
    main = resolve(run(arm, *opts))
    assert main.trial_name.endswith("-nocenter-from-ms-shuffle")
    assert main.user_memory_init_path is None and not main.critic_user_memory
    assert main.critic_user_scenario and not main.vapo_shuffle_warmup_memory
    assert Path(main.critic.path).is_relative_to(Path(warm.cluster.fileroot))
    assert run(arm, *stage_a).returncode == 2
    assert submit(*opts, "--seed", "43").returncode == 2
    assert submit(*opts, "--align-user-adv-mean").returncode == 2


def test_qwen3_8b_actor_model_isolation_and_tms_offload(tmp_path: Path):
    import os
    import re
    import subprocess

    import yaml

    from examples.colbench.config import PINNED_ACTOR_MODEL_8B

    repo_root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "COLBENCH_PPO_ARTIFACT_ROOT": str(tmp_path),
        "COLBENCH_ACTOR_MODEL": "qwen3-8b",
        "REQUIRE_ANSWER_FORMAT": "1",
        "CHECKPOINT_EVERY": "40",
        "ONLINE_EVAL_ENABLED": "0",
    }

    def _check_summary(script_rel: str, *args: str) -> dict:
        proc = subprocess.run(
            ["bash", str(repo_root / script_rel), *args, "--check-config"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        marker = "ColBench PPO resolved summary:\n"
        clean_stdout = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout + proc.stderr)
        idx = clean_stdout.index(marker) + len(marker)
        return yaml.safe_load(clean_stdout[idx:])

    # 1. VAPO Stage A warmup (8B isolated trial + d2p1t1 TMS Critic offload)
    warm_vapo = _check_summary(
        "scripts/colbench/run_colbench_vapo.sh", "warmup_3user", "formal"
    )
    assert warm_vapo["trial_name"] == "warmup-vapo-3user-colbench-s30-fmt-qwen3-8b"
    assert warm_vapo["actor_path"] == PINNED_ACTOR_MODEL_8B
    assert warm_vapo["critic_path"] == PINNED_ACTOR_MODEL_8B
    assert warm_vapo["enable_offload"] is True
    assert warm_vapo["critic_offload"] is True
    assert warm_vapo["actor_worker_env_vars"] == {}
    assert warm_vapo["critic_worker_env_vars"] == {}
    assert warm_vapo["actor_max_tokens_per_mb"] == 12288

    # Fake Stage-A 8B Critic checkpoint so Stage-B VAPO resolves it cleanly
    warm_critic = (
        tmp_path
        / "colbench-user-aware-ppo"
        / "warmup-vapo-3user-colbench-s30-fmt-qwen3-8b"
        / "checkpoints/root/colbench-vapo-baseline/warmup/critic/epoch0epochstep29globalstep29"
    )
    warm_critic.mkdir(parents=True)

    main_vapo = _check_summary(
        "scripts/colbench/run_colbench_vapo.sh", "3user_ensemble", "formal"
    )
    assert main_vapo["trial_name"] == "colbench-vapo-3user-w30-fmt-qwen3-8b"
    assert main_vapo["actor_path"] == PINNED_ACTOR_MODEL_8B
    assert main_vapo["critic_path"] == str(warm_critic)
    assert main_vapo["enable_offload"] is True
    assert main_vapo["critic_offload"] is True
    assert main_vapo["saver_freq_steps"] == 40

    # 2. PPO 3-user baseline (8B isolated trial + d2p1t1 TMS Critic offload)
    ppo_3u = _check_summary(
        "scripts/colbench/run_colbench_ppo.sh", "3user_whiten", "formal"
    )
    assert ppo_3u["trial_name"] == "colbench-base-3user-whiten-fmt-qwen3-8b"
    assert ppo_3u["actor_path"] == PINNED_ACTOR_MODEL_8B
    assert ppo_3u["critic_path"] == PINNED_ACTOR_MODEL_8B
    assert ppo_3u["enable_offload"] is True
    assert ppo_3u["critic_offload"] is True
    assert ppo_3u["actor_max_tokens_per_mb"] == 12288

    # 3. GRPO & GiGPO 3-user baselines (critic=None -> no offload, mb=24576, sglang=0.80)
    for preset, exp_trial, exp_alg in (
        (
            "grpo_3user_groupmixed",
            "colbench-grpo-3user-groupmixed-fmt-qwen3-8b",
            "grpo",
        ),
        (
            "gigpo_3user_groupmixed",
            "colbench-gigpo-3user-groupmixed-fmt-qwen3-8b",
            "gigpo",
        ),
    ):
        got = _check_summary("scripts/colbench/run_colbench_ppo.sh", preset, "formal")
        assert got["trial_name"] == exp_trial
        assert got["algorithm"] == exp_alg
        assert got["actor_path"] == PINNED_ACTOR_MODEL_8B
        assert got["critic_path"] is None
        assert got["enable_offload"] is False
        assert got["critic_offload"] is None
        assert got["actor_max_tokens_per_mb"] == 24576
        assert got["sglang_mem_fraction_static"] == pytest.approx(0.80)


@pytest.mark.parametrize(
    ("actor_model", "model_tag", "exp_actor_path"),
    [
        ("qwen3-4b", "", PINNED_ACTOR_MODEL),
        ("qwen3-8b", "-qwen3-8b", PINNED_ACTOR_MODEL_8B),
    ],
)
def test_colbench_vapo_memory_nocenter_btsqrt64_4b_and_8b(
    tmp_path: Path,
    vapo_dry_run_path: str,
    actor_model: str,
    model_tag: str,
    exp_actor_path: str,
) -> None:
    """Verify full 3-component ColBench VAPO config readback & RJob plan on 4B and 8B."""
    import subprocess

    run, resolve, submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, "3user_ensemble", "memory"
    )
    warm_name = f"warmup-vapo-3user-memory-colbench-s30-fmt{model_tag}"
    main_name = f"colbench-vapo-3user-memory-w30-fmt{model_tag}-nocenter-btsqrt64"

    warm = resolve(run("warmup_3user", "--actor-model", actor_model))
    assert warm.trial_name == warm_name
    assert warm.actor.path == exp_actor_path
    assert warm.critic_user_memory is True and warm.critic_user_scenario is False
    assert warm.user_loss_agg_mode == "none"

    main = resolve(
        run(
            "3user_ensemble",
            "--actor-model",
            actor_model,
            "--no-adv-center",
            "--loss-agg",
            "batch_turn_sqrt",
            "--turn-min-tokens",
            "64",
        )
    )
    assert main.trial_name == main_name
    assert main.actor.path == exp_actor_path
    assert main.critic_user_memory is True and main.critic_user_scenario is False
    assert main.actor.center_advantages is False
    assert main.user_loss_agg_mode == "batch_turn_sqrt"
    assert main.user_turn_min_tokens == 64

    dry = submit(
        "--actor-model",
        actor_model,
        "--no-adv-center",
        "--loss-agg",
        "batch_turn_sqrt",
        "--turn-min-tokens",
        "64",
        "--node-tag",
        "0111",
        "--priority",
        "2",
    )
    assert dry.returncode == 0, dry.stderr
    assert f"stage_a_warmup  : {warm_name} " in dry.stdout
    assert f"stage_b_vapo    : {main_name} " in dry.stdout
    assert "pool=unseen4" in dry.stdout
    pod = dry.stdout.split("set -euo pipefail\n", maxsplit=1)[1]
    assert "--restore-warmup" in pod
    subprocess.run(["bash", "-n"], input=pod, text=True, check=True)


def test_colbench_vapo_memory_scenario_nocenter_btsqrt64_4b_and_8b(
    tmp_path: Path,
    vapo_dry_run_path: str,
) -> None:
    """Verify full Memory + Scenario + No-Center + batch_turn_sqrt64 ColBench VAPO readback."""
    import json
    import subprocess

    run, resolve, submit = _vapo_memory_commands(
        tmp_path, vapo_dry_run_path, "3user_ensemble", "memory_scenario"
    )
    # Negative check: --loss-agg without --no-adv-center must be rejected.
    bad_centered = run(
        "3user_ensemble", "--loss-agg", "batch_turn_sqrt", "--turn-min-tokens", "64"
    )
    assert bad_centered.returncode == 2
    bad_submit = submit("--loss-agg", "batch_turn_sqrt", "--turn-min-tokens", "64")
    assert bad_submit.returncode == 2

    # Materialize completed 4B MS warmup so 4B reuse-only Stage B validates end-to-end.
    study = tmp_path / "colbench-user-aware-ppo"
    warm_4b = study / "warmup-vapo-3user-ms-colbench-s30-fmt"
    ckpt_4b = warm_4b / "checkpoints/test/critic/epoch0epochstep29globalstep29"
    ckpt_4b.mkdir(parents=True)
    (ckpt_4b / "config.json").write_text("{}")
    (ckpt_4b / "model.safetensors").write_text("test")
    (warm_4b / "user_memory_state.json").write_text(
        json.dumps(
            {
                "step": 30,
                "states": {str(i): {"n": 1280} for i in range(3)},
            }
        )
    )

    for actor_model, model_tag, exp_actor_path in (
        ("qwen3-4b", "", PINNED_ACTOR_MODEL),
        ("qwen3-8b", "-qwen3-8b", PINNED_ACTOR_MODEL_8B),
    ):
        warm_name = f"warmup-vapo-3user-ms-colbench-s30-fmt{model_tag}"
        main_name = f"colbench-vapo-3user-ms-w30-fmt{model_tag}-nocenter-btsqrt64"
        main = resolve(
            run(
                "3user_ensemble",
                "--actor-model",
                actor_model,
                "--no-adv-center",
                "--loss-agg",
                "batch_turn_sqrt",
                "--turn-min-tokens",
                "64",
            )
        )
        assert main.trial_name == main_name
        assert main.actor.path == exp_actor_path
        assert main.critic_user_memory is True and main.critic_user_scenario is True
        assert main.actor.center_advantages is False
        assert main.user_loss_agg_mode == "batch_turn_sqrt"
        assert main.user_turn_min_tokens == 64

        dry = submit(
            "--actor-model",
            actor_model,
            "--no-adv-center",
            "--loss-agg",
            "batch_turn_sqrt",
            "--turn-min-tokens",
            "64",
            "--node-tag",
            "0111",
            "--priority",
            "3",
        )
        assert dry.returncode == 0, dry.stderr
        assert f"stage_a_warmup  : {warm_name} " in dry.stdout
        assert f"stage_b_vapo    : {main_name} " in dry.stdout
        assert "pool=unseen4" in dry.stdout
        pod = dry.stdout.split("set -euo pipefail\n", maxsplit=1)[1]
        assert "--restore-warmup" in pod
        subprocess.run(["bash", "-n"], input=pod, text=True, check=True)
