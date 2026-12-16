# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the frozen ColBench critic diagnostic."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForTokenClassification

from examples.colbench.workflow import render_critic_reference_prefix
from examples.tau2.user_memory import OnlineUserMemory
from scripts.colbench import replay_memory as replay
from scripts.colbench.replay_critic import SEEN_USERS, reconstruct_trajectory
from tests.test_colbench_replay_critic import ChatTokenizer


def memory_state():
    memory = OnlineUserMemory(SEEN_USERS)
    for uid in range(3):
        memory.update_user(uid, [uid / 2] * (uid + 1), [0.1] * (uid + 1))
    memory.step = 160
    return memory


def test_memory_swap_rotates_all_fields_except_name_in_stats_control():
    memory = memory_state()
    for uid, user in enumerate(SEEN_USERS):
        variants = replay.memory_variants(memory, uid)
        assert variants[0] == memory.render_critic_memory_prefix(uid)
        for offset in (1, 2):
            donor = (uid + offset) % 3
            assert variants[offset] == memory.render_critic_memory_prefix(donor)
            assert variants[offset + 2] == variants[offset].replace(
                SEEN_USERS[donor], user
            )


def test_batch_scores_match_individual_next_token_predictions():
    """Check unequal prefix lengths against truncated single-example Qwen3 forwards."""
    model = Qwen3ForTokenClassification(
        Qwen3Config(
            vocab_size=258,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            num_labels=1,
        )
    ).eval()
    trajectory = replay.ReconstructedTrajectory(
        input_ids=[1, 2, 3, 4, 5, 6, 7],
        action_positions=[1, 2, 5],
        turn_ids=[0, 0, 1],
        boundaries=[(3, 5)],
        turns_without_assumed_eos=[],
        turns_clipped=[],
    )
    prefixes = [[8], [9, 10, 11]]
    scores = replay.score_variants(model, torch.device("cpu"), trajectory, prefixes)
    with torch.no_grad():
        for i, prefix in enumerate(prefixes):
            for j, pos in enumerate(trajectory.action_positions):
                expected = model(
                    input_ids=torch.tensor([prefix + trajectory.input_ids[: pos + 1]])
                ).logits[0, -1, 0]
                torch.testing.assert_close(scores[i, j], expected, rtol=1e-5, atol=1e-6)


def test_raw_gae_retains_terminal_reward_and_compresses_observations():
    # L=4, alpha=0.5 gives lambda=0.5. Deltas = [0.25, 0.25, -0.25, 0.5].
    values = torch.tensor([[0.25, 0.5, 0.75, 0.5]])
    torch.testing.assert_close(
        replay.raw_gae(values, 1.0, 0.5),
        torch.tensor([[0.375, 0.25, 0.0, 0.5]]),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        replay.raw_gae(values, 1.0, 0.05),
        torch.tensor([[0.25, 0.25, -0.25, 0.5]]),
        rtol=0,
        atol=0,
    )


def test_pooled_swaps_preserve_opposite_deltas_before_squaring():
    v = torch.tensor([[0.5], [0.0], [1.0], [0.5], [0.5]])
    comparison = replay.compare(v, v - 0.5, torch.tensor([1.0]))
    assert comparison["full"]["value"]["mean_delta"] == 0
    assert comparison["full"]["value"]["mean_abs_delta"] == 0.5
    assert comparison["full"]["value"]["relative_rms_delta"] == 1
    assert comparison["full"]["gae"]["relative_rms_delta"] is None
    assert comparison["full"]["delta_mse"] == 0.25
    assert comparison["matched"]["bias"] == -0.5
    assert comparison["stats"]["delta_mse"] == 0


def test_replay_writes_only_matched_numeric_scores(tmp_path, monkeypatch):
    """Exercise the CLI with a tiny three-user archive, including one-turn cases."""
    run = tmp_path / "arm"
    logs = run / "logs/root/colbench-user-aware-ppo/arm"
    rollout = logs / "colbench-trajectories/rollout"
    rollout.mkdir(parents=True)
    output = tmp_path / "result"
    model_path = tmp_path / "critic"
    tokenizer = ChatTokenizer()
    memory = memory_state()
    (run / "user_memory_state.json").write_text(json.dumps(memory.state_dict()))
    task = {
        "task_id": 71,
        "problem_description": "private problem",
        "ground_truth": "secret reference",
        "test_cases": {},
    }
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(json.dumps(task) + "\n")
    config = {
        "algorithm": "vapo",
        "total_train_steps": 160,
        "critic_user_memory": True,
        "critic_user_scenario": True,
        "critic_memory_include_user_name": True,
        "actor": {
            "discount": 1,
            "gae_timestep_unit": "token",
            "gae_lambda": "areal.trainer.ppo.lambda_fn.vapo_length_adaptive_gae",
            "gae_lambda_kwargs": {"alpha": 0.05},
            "critic_gae_lambda": 1,
            "reward_norm": None,
            "reward_bias": 0,
            "reward_scaling": 1,
            "reward_clip": 20,
            "overlong_reward_penalty": False,
            "mask_no_eos_with_zero": False,
            "kl_ctl": 0,
        },
        "econfig": {
            "user_pool": [{"name": u} for u in SEEN_USERS],
            "train_file": str(train_file),
            "num_train_tasks": 1,
            "prompt_format": "chat",
            "context_window_tokens": 16384,
            "max_completion_tokens": 1024,
            "require_answer_format": True,
            "reward_mode": "pass_frac",
            "enable_thinking": False,
        },
    }
    (logs / "config.yaml").write_text(yaml.safe_dump(config))
    history = [
        {"role": "user", "content": "private problem"},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "private reply"},
        {"role": "assistant", "content": "B"},
    ]
    records = {}
    for uid, user in enumerate(SEEN_USERS):
        steps = 1 if uid == 0 else 2
        record = {
            "task_id": 71,
            "user_name": user,
            "user_id": uid,
            "reward_mode": "pass_frac",
            "reward": uid / 2,
            "steps": steps,
            "require_answer_format": True,
            "context_limit_hit": False,
            "asst_tokens": 2 * steps,
            "dialogue_history": history[: 2 * steps],
        }
        records[user] = record
        (rollout / f"task71_{uid}.json").write_text(json.dumps(record))

    class RecordingCritic(torch.nn.Module):
        config = SimpleNamespace(max_position_embeddings=8192)

        def forward(self, input_ids, use_cache):
            self.batches.append(input_ids)
            return SimpleNamespace(logits=input_ids.float().unsqueeze(-1))

    model = RecordingCritic()
    model.batches = []
    monkeypatch.setattr(replay, "load_critic", lambda *args: model)
    monkeypatch.setattr(
        replay.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--run-dir",
            str(run),
            "--critic",
            str(model_path),
            "--output-dir",
            str(output),
            "--per-user",
            "1",
            "--device",
            "cpu",
        ],
    )
    replay.main()
    scores = (output / "scores.jsonl").read_text()
    summary = (output / "summary.json").read_text()
    assert "private" not in scores + summary and "secret" not in scores + summary
    rows = [json.loads(line) for line in scores.splitlines()]
    assert len(rows) == 3
    for row, batch in zip(rows, model.batches, strict=True):
        record = records[row["user_name"]]
        prefix = memory.render_critic_memory_prefix(
            record["user_id"]
        ) + render_critic_reference_prefix(task["ground_truth"])
        trajectory = reconstruct_trajectory(record, tokenizer)
        expected = tokenizer.encode(prefix) + trajectory.input_ids
        assert batch[0, : len(expected)].tolist() == expected
        assert row["values"][0] == [
            trajectory.input_ids[pos] for pos in trajectory.action_positions
        ]
        assert len(row["raw_gae"]) == 5
    overall = json.loads(summary)["overall"]
    assert overall["first"]["n"] == 3
    assert overall["by_turn"]["2"]["n"] == 2
    assert overall["turn_starts"]["n"] == 5
    assert overall["all_actions"]["n"] == 10

    with pytest.raises(ValueError, match="mismatch"):
        replay.scenario_ids(record, {**task, "problem_description": "wrong"}, tokenizer)
    config["actor"]["kl_ctl"] = 0.01
    with pytest.raises(ValueError, match="VAPO"):
        replay.validate_recipe(config)
