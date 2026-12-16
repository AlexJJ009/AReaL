# SPDX-License-Identifier: Apache-2.0
"""Replay archived ColBench VAPO training dialogues with frozen Memory swaps.

The archive lacks optimizer-step IDs and original action tokens. The final Memory
snapshot can contain information from these outcomes. This measures retrospective
sensitivity on matched reconstructions, not out-of-sample predictive performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from examples.colbench.train import load_colbench_jsonl
from examples.colbench.workflow import render_critic_reference_prefix
from examples.tau2.user_memory import OnlineUserMemory
from scripts.colbench.replay_critic import (
    CONTEXT_WINDOW_TOKENS,
    MAX_COMPLETION_TOKENS,
    SEEN_USERS,
    ReconstructedTrajectory,
    load_critic,
    reconstruct_trajectory,
    sample_records,
)

from areal.trainer.ppo.critic_input import align_critic_values, prepare_critic_input
from areal.trainer.ppo.gae import _compute_token_level_gae
from areal.trainer.ppo.lambda_fn import vapo_length_adaptive_gae

CONDITIONS = ("matched", "full_1", "full_2", "stats_1", "stats_2")


def validate_recipe(config: dict[str, Any]) -> None:
    """Require the reconstruction template and outcome-only token GAE recipe."""
    env = config["econfig"]
    actor = config["actor"]
    if not (
        config["algorithm"] == "vapo"
        and config["critic_user_scenario"]
        and config["critic_user_memory"]
        and config["critic_memory_include_user_name"]
        and tuple(u["name"] for u in env["user_pool"]) == SEEN_USERS
        and env["prompt_format"] == "chat"
        and not env["enable_thinking"]
        and env["context_window_tokens"] == CONTEXT_WINDOW_TOKENS
        and env["max_completion_tokens"] == MAX_COMPLETION_TOKENS
        and env["require_answer_format"]
        and env["reward_mode"] == "pass_frac"
        and actor["gae_timestep_unit"] == "token"
        and actor["gae_lambda"]
        == "areal.trainer.ppo.lambda_fn.vapo_length_adaptive_gae"
        and actor["critic_gae_lambda"] == actor["discount"] == 1
        and actor["kl_ctl"] == actor["reward_bias"] == 0
        and actor["reward_scaling"] == 1
        and actor["reward_clip"] >= 1
        and not actor["mask_no_eos_with_zero"]
        and not actor["overlong_reward_penalty"]
        and not actor["reward_norm"]
    ):
        raise ValueError("Expected three-user format-gated Memory + Scenario VAPO")


def memory_variants(memory: OnlineUserMemory, uid: int) -> list[str]:
    """Rotate the entire block, then only the statistics with the true name."""
    blocks = [
        memory.render_critic_memory_prefix((uid + offset) % len(SEEN_USERS))
        for offset in range(len(SEEN_USERS))
    ]
    stats_only = []
    for offset, text in enumerate(blocks[1:], start=1):
        donor = SEEN_USERS[(uid + offset) % len(SEEN_USERS)]
        swapped = text.replace(
            f"user_name: {donor}\n", f"user_name: {SEEN_USERS[uid]}\n"
        )
        if swapped == text:
            raise ValueError("Missing Memory donor name")
        stats_only.append(swapped)
    return blocks + stats_only


def scenario_ids(
    record: dict[str, Any], task: dict[str, Any], tokenizer: PreTrainedTokenizerFast
) -> list[int]:
    if (
        task["task_id"] != record["task_id"]
        or task["problem_description"] != record["dialogue_history"][0]["content"]
    ):
        raise ValueError(f"Training task mismatch for {record['task_id']}")
    reference = render_critic_reference_prefix(task["ground_truth"])
    if not reference:
        raise ValueError(f"Missing Scenario for {record['task_id']}")
    return tokenizer.encode(reference, add_special_tokens=False)


@torch.inference_mode()
def score_variants(
    model: torch.nn.Module,
    device: torch.device,
    trajectory: ReconstructedTrajectory,
    prefixes: list[list[int]],
) -> torch.Tensor:
    """Return [conditions, actions] using training prefix offsets and next-token alignment."""
    width = max(map(len, prefixes)) + len(trajectory.input_ids)
    if width > model.config.max_position_embeddings:
        raise ValueError("Critic context exceeded with Memory and Scenario")
    batch_size = max(1, CONTEXT_WINDOW_TOKENS // width)
    scores = []
    for start in range(0, len(prefixes), batch_size):
        chunk = prefixes[start : start + batch_size]
        ids = torch.tensor(trajectory.input_ids).expand(len(chunk), -1)
        data = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids, dtype=torch.bool),
            "critic_prefix_input_ids": torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(p) for p in chunk], batch_first=True
            ),
            "critic_prefix_lengths": torch.tensor(list(map(len, chunk))),
        }
        # The model is causal. Right padding after the final action cannot
        # affect any selected logit, so keep the efficient causal SDPA path.
        inputs = prepare_critic_input(data)["input_ids"].to(device)
        logits = model(input_ids=inputs, use_cache=False).logits
        if logits.shape != (*inputs.shape, 1):
            raise ValueError(f"Unexpected critic output shape {logits.shape}")
        aligned = align_critic_values(logits[..., 0].float().cpu(), data)
        scores.append(aligned[:, trajectory.action_positions])
    result = torch.cat(scores)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite critic value")
    return result


def raw_gae(values: torch.Tensor, reward: float, alpha: float) -> torch.Tensor:
    """Compress out masked observations. Assume terminal outcome, zero bootstrap."""
    batch, actions = values.shape
    lengths = torch.full((batch,), actions)
    trace = vapo_length_adaptive_gae(
        {
            "effective_token_lengths": lengths,
            "timestep_lengths": lengths,
            "turn_counts": torch.zeros_like(lengths),
        },
        alpha=alpha,
    )
    # Training GAE reserves one trailing non-action position.
    padded = torch.nn.functional.pad(values, (0, 1))
    rewards = torch.zeros_like(padded)
    rewards[:, -2] = reward
    mask = torch.ones_like(padded)
    mask[:, -1] = 0
    advantages, _ = _compute_token_level_gae(
        rewards,
        padded,
        mask,
        torch.zeros(batch, dtype=torch.bool),
        discount=1.0,
        gae_lambda=trace,
    )
    return advantages[:, :-1]


def shifts(x: torch.Tensor, baseline: torch.Tensor) -> dict[str, float | None]:
    delta = x - baseline
    rms = baseline.square().mean().sqrt().item()
    rms_delta = delta.square().mean().sqrt().item()
    return {
        "mean": x.mean().item(),
        "mean_delta": delta.mean().item(),
        "mean_abs_delta": delta.abs().mean().item(),
        "rms": rms,
        "rms_delta": rms_delta,
        "relative_rms_delta": rms_delta / rms if rms else None,
    }


def compare(
    values: torch.Tensor, advantages: torch.Tensor, rewards: torch.Tensor
) -> dict[str, Any]:
    """Compare [condition, observation] arrays to the same matched observations."""
    result = {}
    groups = {name: [i] for i, name in enumerate(CONDITIONS)}
    groups.update(full=[1, 2], stats=[3, 4])
    for name, indices in groups.items():
        v = values[indices]
        a = advantages[indices]
        error = v - rewards
        result[name] = {
            "value": shifts(v, values[0]),
            "gae": shifts(a, advantages[0]),
            "gae_sign_change": (a.sign() != advantages[0].sign()).float().mean().item(),
            "bias": error.mean().item(),
            "mse": error.square().mean().item(),
            "delta_mse": (error.square() - (values[0] - rewards).square())
            .mean()
            .item(),
        }
    return {"n": rewards.numel(), "reward": rewards.mean().item(), **result}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool paired differences, first predictions, turn starts and all action tokens."""
    values = torch.cat([row["values"] for row in rows], dim=1).double()
    advantages = torch.cat([row["raw_gae"] for row in rows], dim=1).double()
    rewards = torch.cat(
        [
            torch.full((len(row["turn_ids"]),), row["reward"], dtype=torch.float64)
            for row in rows
        ]
    )
    turns = torch.cat([torch.tensor(row["turn_ids"]) for row in rows])
    starts = torch.cat(
        [
            torch.tensor(
                [True] + [a != b for a, b in zip(row["turn_ids"], row["turn_ids"][1:])]
            )
            for row in rows
        ]
    )

    def subset(mask: torch.Tensor) -> dict[str, Any]:
        return compare(values[:, mask], advantages[:, mask], rewards[mask])

    return {
        "trajectories": len(rows),
        "token_count_mismatches": sum(row["asst_token_delta"] != 0 for row in rows),
        "clipped_dialogues": sum(bool(row["turns_clipped"]) for row in rows),
        "first": subset(starts & (turns == 0)),
        "turn_starts": subset(starts),
        "by_turn": {
            str(i + 1): subset(starts & (turns == i)) for i in turns.unique().tolist()
        },
        "all_actions": compare(values, advantages, rewards),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--critic", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-user", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn-implementation", default="sdpa")
    args = parser.parse_args()
    if args.per_user <= 0:
        parser.error("--per-user must be positive")

    logs = args.run_dir / "logs/root/colbench-user-aware-ppo" / args.run_dir.name
    config = yaml.safe_load((logs / "config.yaml").read_text())
    validate_recipe(config)
    env = config["econfig"]
    alpha = config["actor"]["gae_lambda_kwargs"]["alpha"]
    snapshot = (args.run_dir / "user_memory_state.json").read_bytes()
    state = json.loads(snapshot)
    memory = OnlineUserMemory(SEEN_USERS, **state["config"])
    memory.load_state_dict(state)
    if memory.step != config["total_train_steps"] or set(memory.states) != set(
        range(len(SEEN_USERS))
    ):
        raise ValueError("Expected the final snapshot for all users")
    rollout = logs / "colbench-trajectories/rollout"
    selected = sample_records(rollout, args.per_user, args.seed, min_steps=1)
    tasks, _ = load_colbench_jsonl(
        env["train_file"], limit=env["num_train_tasks"], split_name="train"
    )
    by_id = {task["task_id"]: task for task in tasks}
    if len(tasks) != len(by_id):
        raise ValueError("Ambiguous training task IDs")
    tokenizer = AutoTokenizer.from_pretrained(args.critic, local_files_only=True)
    device = torch.device(args.device)
    critic = load_critic(args.critic, device, args.attn_implementation)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    with (args.output_dir / "scores.jsonl").open("x", encoding="utf-8") as stream:
        for path, record in selected:
            uid = record["user_id"]
            if (
                uid not in memory.states
                or SEEN_USERS[uid] != record["user_name"]
                or record["reward_mode"] != "pass_frac"
                or not 0 <= record["reward"] <= 1
            ):
                raise ValueError(f"Unexpected archived rollout {path.name}")
            trajectory = reconstruct_trajectory(record, tokenizer)
            scenario = scenario_ids(record, by_id[record["task_id"]], tokenizer)
            prefixes = [
                tokenizer.encode(text, add_special_tokens=False) + scenario
                for text in memory_variants(memory, uid)
            ]
            values = score_variants(critic, device, trajectory, prefixes)
            gae = raw_gae(values, record["reward"], alpha)
            row = {
                k: record[k]
                for k in (
                    "user_name",
                    "task_id",
                    "reward",
                    "steps",
                    "asst_tokens",
                    "context_limit_hit",
                )
            }
            row.update(
                source_file=path.name,
                turn_ids=trajectory.turn_ids,
                prefix_lengths=list(map(len, prefixes)),
                asst_token_delta=values.shape[1] - record["asst_tokens"],
                turns_without_assumed_eos=trajectory.turns_without_assumed_eos,
                turns_clipped=trajectory.turns_clipped,
                values=values,
                raw_gae=gae,
            )
            rows.append(row)
            stream.write(
                json.dumps(row, default=torch.Tensor.tolist, allow_nan=False) + "\n"
            )
    summary = {
        "run": args.run_dir.name,
        "checkpoint": args.critic.name,
        "users": SEEN_USERS,
        "memory_interactions": {
            memory.user_name(i): st.n for i, st in memory.states.items()
        },
        "memory_step": memory.step,
        "memory_sha256": hashlib.sha256(snapshot).hexdigest(),
        "seed": args.seed,
        "per_user": args.per_user,
        "archive_files": sum(1 for _ in rollout.glob("task*.json")),
        "conditions": CONDITIONS,
        "alpha": alpha,
        "notes": [
            "Retrospective final Memory may include sampled outcomes. Archive membership does not imply optimizer consumption.",
            "Re-encoded text with assumed EOS. Original action IDs and step assignments unavailable. Raw token GAE uses zero terminal bootstrap.",
            "Offsets 1 and 2 rotate through users. Full swaps include the donor name. Stats swaps preserve the original name.",
            "Pooled swaps average both paired contrasts. Bias = V - reward. Delta = condition - matched. Relative RMS = RMS(delta) / RMS(matched).",
            "First and by_turn score the first action of the indicated turn. Turn starts and all actions pool by turn and token respectively.",
        ],
        "overall": summarize(rows),
        "by_user": {
            user: summarize([r for r in rows if r["user_name"] == user])
            for user in SEEN_USERS
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
