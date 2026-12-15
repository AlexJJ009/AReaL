# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForTokenClassification

from scripts.colbench.replay_critic import (
    SEEN_USERS,
    load_critic,
    reconstruct_trajectory,
    sample_records,
    score_trajectory,
)


class ChatTokenizer:
    eos_token_id = 257

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        assert kwargs["enable_thinking"] is False
        tokens = []
        for message in messages:
            tokens.extend(self.encode(message["role"] + "\n" + message["content"]))
            tokens.extend([self.eos_token_id, ord("\n")])
        if add_generation_prompt:
            tokens.extend(self.encode("assistant\n"))
        return {"input_ids": tokens}


@pytest.mark.parametrize("unfinished_reply", [False, True])
def test_reconstruction_scores_assistant_actions_and_reply_boundaries(unfinished_reply):
    tokenizer = ChatTokenizer()
    history = [
        {"role": "user", "content": "Problem"},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "Reply"},
        {"role": "assistant", "content": "B"},
    ]
    if unfinished_reply:
        history.append({"role": "user", "content": "Unprocessed"})
    trajectory = reconstruct_trajectory(
        {
            "steps": 2,
            "dialogue_history": history,
            "context_limit_hit": unfinished_reply,
        },
        tokenizer,
    )
    assert [trajectory.input_ids[i + 1] for i in trajectory.action_positions] == [
        ord("A"),
        tokenizer.eos_token_id,
        ord("B"),
        tokenizer.eos_token_id,
    ]
    assert trajectory.turn_ids == [0, 0, 1, 1]
    assert trajectory.boundaries == [
        (trajectory.action_positions[1] + 1, trajectory.action_positions[2])
    ]
    before, after = trajectory.boundaries[0]
    assert trajectory.input_ids[before + 1 : after + 1] == [
        *tokenizer.encode("\nuser\nReply"),
        tokenizer.eos_token_id,
        *tokenizer.encode("\nassistant\n"),
    ]


def test_sampling_is_reproducible_and_balanced_across_multi_turn_users(tmp_path):
    for user in SEEN_USERS:
        for task_id in range(6):
            path = tmp_path / f"task{task_id}_{user}.json"
            path.write_text(
                json.dumps(
                    {
                        "user_name": user,
                        "task_id": task_id,
                        "steps": 1 if task_id < 2 else 3,
                        "require_answer_format": True,
                    }
                )
            )
    selected = sample_records(tmp_path, per_user=2, seed=42)
    assert selected == sample_records(tmp_path, per_user=2, seed=42)
    assert len({path for path, _ in selected}) == 6
    assert [
        sum(r["user_name"] == user for _, r in selected) for user in SEEN_USERS
    ] == [2, 2, 2]
    assert all(record["steps"] == 3 for _, record in selected)


def test_load_and_score_saved_qwen3_with_scalar_weight_and_bias(tmp_path):
    config = Qwen3Config(
        vocab_size=258,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        num_labels=1,
        areal_value_head_bias=True,
    )
    expected = Qwen3ForTokenClassification(config).eval()
    with torch.no_grad():
        expected.score.bias.fill_(0.7)
    expected.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    saved_config = json.loads(config_path.read_text())
    saved_config["architectures"] = ["Qwen3ForCausalLM"]
    config_path.write_text(json.dumps(saved_config))

    device = torch.device("cpu")
    loaded = load_critic(tmp_path, device, "sdpa")
    torch.testing.assert_close(loaded.score.weight, expected.score.weight)
    torch.testing.assert_close(loaded.score.bias, expected.score.bias)
    trajectory = reconstruct_trajectory(
        {
            "steps": 2,
            "dialogue_history": [
                {"role": "user", "content": "Problem"},
                {"role": "assistant", "content": "A"},
                {"role": "user", "content": "Reply"},
                {"role": "assistant", "content": "B"},
            ],
            "context_limit_hit": False,
        },
        ChatTokenizer(),
    )
    actions, boundaries = score_trajectory(loaded, trajectory, device)
    assert len(actions) == 4
    before, after = trajectory.boundaries[0]
    assert boundaries[0]["after"] == actions[2]
    for index in (before, after):
        with torch.inference_mode():
            prefix = torch.tensor([trajectory.input_ids[: index + 1]])
            score = expected(input_ids=prefix).logits[0, -1, 0].item()
        name = "before" if index == before else "after"
        assert boundaries[0][name] == pytest.approx(score, abs=1e-6)
