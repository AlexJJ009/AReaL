# SPDX-License-Identifier: Apache-2.0
# Adapted from langfengQ/verl-agent@20bd331b, gigpo/core_gigpo.py.
# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
"""Exact-observation GiGPO for one ColBench prompt group at a time."""

from __future__ import annotations

import json
from collections import defaultdict

import torch

STEP_GAMMA = 0.95


def encode_observations(observations: list[str] | dict[str, object]) -> torch.Tensor:
    """Lossless [bytes, 1] transport. RTensor trims the last axis to token length."""
    payload = json.dumps(observations, ensure_ascii=False).encode("utf-8")
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8).unsqueeze(-1)


def encode_tau2_observations(task_key: str, observations: list[str]) -> torch.Tensor:
    """Encode τ² prompt-group identity plus per-turn canonical observations."""
    if not task_key or not observations:
        raise ValueError("τ² GiGPO requires a non-empty task_key and observations")
    return encode_observations({"task_key": task_key, "observations": observations})


def _normalize(scores: torch.Tensor) -> torch.Tensor:
    # Avoid turning float32 reduction error into a signal for constant groups.
    if scores.numel() == 1 or scores.min() == scores.max():
        return torch.zeros_like(scores)
    return (scores - scores.mean()) / (scores.std() + 1e-6)


def compute_gigpo_advantages(
    rewards: torch.Tensor,
    observations: list[list[str]],
    *,
    require_same_initial_obs: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute [trajectory, turn] advantages on the controller before DP padding.

    As in verl-agent's episode_norm_reward(compute_mean_std_cross_steps=True),
    count the terminal score once per actual action when estimating prompt
    statistics. Return to go discounts by action, never by token.
    """
    if (
        not observations
        or not all(observations)
        or rewards.shape != (len(observations),)
    ):
        raise ValueError(
            "GiGPO requires one reward and at least one observation per trajectory"
        )
    if require_same_initial_obs and len({row[0] for row in observations}) != 1:
        raise ValueError("GiGPO prompt group contains different initial observations")

    lengths = torch.tensor([len(row) for row in observations])
    turns = torch.arange(max(map(len, observations)))
    remaining = lengths[:, None] - turns - 1
    valid = remaining >= 0
    scores = rewards.float()[:, None].expand_as(valid)
    episode = torch.zeros_like(scores)
    episode[valid] = _normalize(scores[valid])
    discounted = scores * STEP_GAMMA ** remaining.clamp_min(0)

    clusters = defaultdict(list)
    for row, trajectory in enumerate(observations):
        for turn, obs in enumerate(trajectory):
            clusters[obs].append((row, turn))

    step = torch.zeros_like(scores)
    cross = torch.zeros_like(valid)
    revisit = torch.zeros_like(valid)
    for members in clusters.values():
        if len(members) < 2:
            continue
        rows, cols = zip(*members, strict=True)
        step[rows, cols] = _normalize(discounted[rows, cols])
        mask = cross if len(set(rows)) > 1 else revisit
        mask[rows, cols] = True

    stats = {"gigpo/actions": float(valid.sum())}
    for name, mask in (
        ("first", valid & (turns == 0)),
        ("later_cross", cross & (turns > 0)),
        ("later_revisit", revisit & (turns > 0)),
    ):
        signal = step[mask]
        stats[f"gigpo/{name}_actions"] = float(signal.numel())
        stats[f"gigpo/{name}_nonzero"] = float(signal.count_nonzero())
        stats[f"gigpo/{name}_abs_sum"] = float(signal.abs().sum())
    return episode + step, stats


def token_advantages(
    rewards: torch.Tensor,
    encoded: torch.Tensor,
    turn_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Broadcast to generated tokens in unshifted rollout coordinates."""
    decoded = [json.loads(row.numpy().tobytes().rstrip(b"\0")) for row in encoded]
    if decoded and isinstance(decoded[0], dict):
        if not all(
            isinstance(item, dict)
            and isinstance(item.get("task_key"), str)
            and item["task_key"]
            and isinstance(item.get("observations"), list)
            for item in decoded
        ):
            raise ValueError("Malformed τ² GiGPO observation payload")
        if len({item["task_key"] for item in decoded}) != 1:
            raise ValueError("GiGPO prompt group contains different τ² tasks")
        observations = [item["observations"] for item in decoded]
        require_same_initial_obs = False
    else:
        observations = decoded
        require_same_initial_obs = True
    advantages, stats = compute_gigpo_advantages(
        rewards,
        observations,
        require_same_initial_obs=require_same_initial_obs,
    )
    active = loss_mask.bool()
    for ids, mask, row in zip(turn_ids, active, observations, strict=True):
        if ids[mask].unique_consecutive().tolist() != list(range(len(row))):
            raise ValueError("GiGPO turn IDs must match observed actions in order")
    indices = turn_ids.masked_fill(~active, 0).long()
    return advantages.gather(1, indices).masked_fill(~active, 0), stats
