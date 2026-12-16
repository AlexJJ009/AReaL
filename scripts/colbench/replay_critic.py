# SPDX-License-Identifier: Apache-2.0
"""Score archived ColBench VAPO-fmt dialogues with its frozen blind critic."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForTokenClassification

from examples.colbench.env import encode_initial_chat_prompt, encode_next_user_turn_ids

SEEN_USERS = ("qwen3-4b", "qwen35-4b", "qwen38-27b")
MAX_COMPLETION_TOKENS = 1024
CONTEXT_WINDOW_TOKENS = 16384


@dataclass
class ReconstructedTrajectory:
    input_ids: list[int]
    action_positions: list[int]
    turn_ids: list[int]
    boundaries: list[tuple[int, int]]
    turns_without_assumed_eos: list[int]
    turns_clipped: list[int]


def sample_records(
    rollout_dir: Path, per_user: int, seed: int, *, min_steps: int = 2
) -> list[tuple[Path, dict[str, Any]]]:
    """Uniformly sample archived dialogues, by default requiring a reply boundary."""
    paths = sorted(rollout_dir.glob("task*.json"))
    random.Random(seed).shuffle(paths)
    counts = dict.fromkeys(SEEN_USERS, 0)
    selected = []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            record = json.load(stream)
        user = record["user_name"]
        if (
            user not in counts
            or counts[user] == per_user
            or record["steps"] < min_steps
        ):
            continue
        if record["require_answer_format"] is not True:
            raise ValueError(f"Expected a format-gated training rollout in {path}")
        counts[user] += 1
        selected.append((path, record))
        if len(selected) == per_user * len(SEEN_USERS):
            return selected
    raise ValueError(
        f"Need {per_user} records with >= {min_steps} steps per user. Found {counts}"
    )


def reconstruct_trajectory(
    record: dict[str, Any], tokenizer: PreTrainedTokenizerFast
) -> ReconstructedTrajectory:
    """Rebuild the training template over archived text with an EOS assumption.

    The original sampled token IDs, EOS flags and any assistant text discarded
    by parse_agent_reply are absent from the archive. Re-encoding may differ
    even when the reconstructed action count matches the archived count.
    """
    history = record["dialogue_history"]
    roles = [message["role"] for message in history]
    expected_roles = ["user", "assistant"] * record["steps"]
    if roles == [*expected_roles, "user"] and record["context_limit_hit"]:
        history = history[:-1]
        roles = roles[:-1]
    if roles != expected_roles or not history:
        raise ValueError(f"Unexpected ColBench message roles {roles}")

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("ColBench tokenizer must define an EOS token")
    input_ids = encode_initial_chat_prompt(tokenizer, history[0]["content"])
    action_positions = []
    turn_ids = []
    boundaries = []
    turns_without_assumed_eos = []
    turns_clipped = []
    ended_with_eos = False

    for turn, (user_message, assistant_message) in enumerate(
        zip(history[::2], history[1::2], strict=True)
    ):
        if turn:
            before = len(input_ids) - 1
            input_ids.extend(
                encode_next_user_turn_ids(
                    tokenizer,
                    user_message["content"],
                    prev_ended_with_eos=ended_with_eos,
                )
            )
            boundaries.append((before, len(input_ids) - 1))
        remaining = CONTEXT_WINDOW_TOKENS - len(input_ids)
        if remaining <= 16:
            raise ValueError("Reconstructed prefix exceeds the training context limit")
        turn_budget = min(MAX_COMPLETION_TOKENS, remaining)
        assistant_ids = tokenizer.encode(
            assistant_message["content"], add_special_tokens=False
        )
        if len(assistant_ids) > turn_budget:
            assistant_ids = assistant_ids[:turn_budget]
            turns_clipped.append(turn)
        if len(assistant_ids) < turn_budget:
            assistant_ids.append(eos_id)
        ended_with_eos = assistant_ids[-1] == eos_id
        if not ended_with_eos:
            turns_without_assumed_eos.append(turn)

        action_start = len(input_ids) - 1
        action_positions.extend(range(action_start, action_start + len(assistant_ids)))
        turn_ids.extend([turn] * len(assistant_ids))
        input_ids.extend(assistant_ids)

    return ReconstructedTrajectory(
        input_ids,
        action_positions,
        turn_ids,
        boundaries,
        turns_without_assumed_eos,
        turns_clipped,
    )


def load_critic(
    checkpoint: Path, device: torch.device, attn_implementation: str
) -> Qwen3ForTokenClassification:
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.model_type != "qwen3" or not getattr(
        config, "areal_value_head_bias", False
    ):
        raise ValueError("Expected a Qwen3 checkpoint with the AReaL biased value head")
    config.num_labels = 1
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model, loading_info = Qwen3ForTokenClassification.from_pretrained(
        checkpoint,
        config=config,
        local_files_only=True,
        dtype=dtype,
        attn_implementation=attn_implementation,
        output_loading_info=True,
    )
    errors = {key: value for key, value in loading_info.items() if value}
    if errors:
        raise ValueError(f"Could not load the complete critic checkpoint: {errors}")
    if model.score.weight.shape != (1, config.hidden_size) or model.score.bias is None:
        raise ValueError("Expected a scalar critic score.weight and score.bias")
    if not all(torch.isfinite(p).all() for p in model.score.parameters()):
        raise ValueError("Critic score.weight or score.bias is non-finite")
    return model.eval().to(device)


@torch.inference_mode()
def score_trajectory(
    model: Qwen3ForTokenClassification,
    trajectory: ReconstructedTrajectory,
    device: torch.device,
) -> tuple[list[float], list[dict[str, float]]]:
    input_ids = torch.tensor([trajectory.input_ids], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits
    if logits.shape != (*input_ids.shape, 1):
        raise ValueError(f"Unexpected critic output shape {logits.shape}")
    values = logits[0, :, 0].float().cpu()
    if not torch.isfinite(values).all():
        raise ValueError("Critic returned a non-finite token value")
    positions = values.tolist()
    actions = [positions[index] for index in trajectory.action_positions]
    boundaries = [
        {"before": positions[before], "after": positions[after]}
        for before, after in trajectory.boundaries
    ]
    return actions, boundaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--critic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-user", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn-implementation", default="sdpa")
    args = parser.parse_args()
    if args.per_user <= 0:
        parser.error("--per-user must be positive")

    selected = sample_records(args.rollout_dir, args.per_user, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.critic, local_files_only=True)
    device = torch.device(args.device)
    critic = load_critic(args.critic, device, args.attn_implementation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output.parent, delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            for path, record in selected:
                reward = record["reward"]
                if not math.isfinite(reward) or not 0 <= reward <= 1:
                    raise ValueError(f"Invalid format-gated pass_frac reward in {path}")
                trajectory = reconstruct_trajectory(record, tokenizer)
                values, boundaries = score_trajectory(critic, trajectory, device)
                row = {
                    key: record[key]
                    for key in (
                        "user_name",
                        "task_id",
                        "reward",
                        "steps",
                        "asst_tokens",
                    )
                }
                row.update(
                    source_file=path.name,
                    values=values,
                    turn_ids=trajectory.turn_ids,
                    boundaries=boundaries,
                    reconstructed_asst_tokens=len(values),
                    asst_token_delta=len(values) - record["asst_tokens"],
                    reconstructed_sequence_tokens=len(trajectory.input_ids),
                    reconstruction="archived_text_assumed_eos",
                    turns_without_assumed_eos=trajectory.turns_without_assumed_eos,
                    turns_clipped=trajectory.turns_clipped,
                    context_limit_hit=record["context_limit_hit"],
                )
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.close()
            tmp.replace(args.output)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
