# SPDX-License-Identifier: Apache-2.0

"""Turn per-episode self-check scores into the training batch's omega tensor.

The rollout workflow reports one ``selfcheck_q`` per episode in its metadata.
This module expands it into the token-aligned ``selfcheck_weight`` that
:mod:`areal.trainer.ppo.actor` multiplies into the policy advantages, which is
also the shape turn-level ``omega_it`` will take.

It runs on the real training groups **before** DP padding, in the same place as
``examples/tau2/user_reliability.apply``, so the reported statistics count real
episodes and not padding rows.
"""

from __future__ import annotations

import statistics
from collections import Counter

import torch

from areal.infra.rpc.rtensor import RTensor
from areal.selfcheck.scoring import Q_CANDIDATES
from areal.trainer.ppo.omega import compute_omega_weights
from areal.utils import logging

logger = logging.getLogger("SelfCheckWeights")

__all__ = ["attach_selfcheck_weights"]

# An episode whose self-check never produced a usable record trains unweighted;
# `selfcheck/missing` counts how often that happened.
MISSING_Q: float = 1.0


def attach_selfcheck_weights(
    groups: list[dict[str, torch.Tensor]],
    *,
    key: str = "selfcheck_q",
    reward_key: str | None = "rewards",
) -> dict[str, float]:
    """Write ``selfcheck_weight`` onto every group; return logging statistics.

    ``omega_i`` is reward-gated: a successful episode keeps ``1.0`` whatever the
    self-check reported, so a misattributed event cannot suppress a behaviour
    that worked. See :mod:`areal.trainer.ppo.omega` for the evidence.

    Args:
        groups: Real (unpadded) training groups, each holding ``input_ids`` and,
            when the self-check ran, a per-episode ``key`` column.
        key: Metadata column carrying ``Q_i``.
        reward_key: Column carrying ``R_i``. ``None`` disables the gate, which
            reproduces the ungated weighting the pre-experiments measured.

    Returns:
        Statistics under the ``selfcheck/`` prefix.
    """
    omegas: list[float] = []
    missing = 0
    gated = 0
    for group in groups:
        shape = group["input_ids"].shape
        if key in group:
            values = RTensor.localize(group[key]).reshape(-1).float().tolist()
        else:
            # The whole group predates the switch or the request never returned.
            values = [MISSING_Q] * shape[0]
            missing += shape[0]
        if len(values) != shape[0]:
            raise ValueError(
                f"{key} has {len(values)} entries for {shape[0]} sequences"
            )
        for value in values:
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{key} must be in [0, 1], got {value}")

        scores = torch.tensor(values, dtype=torch.float32)
        rewards = None
        if reward_key is not None and reward_key in group:
            rewards = RTensor.localize(group[reward_key]).reshape(-1).float()
            if rewards.shape != scores.shape:
                raise ValueError(
                    f"{reward_key} has {rewards.numel()} entries for "
                    f"{shape[0]} sequences"
                )
        weights = compute_omega_weights(scores, rewards=rewards)
        gated += int(((weights > scores) & (scores < 1.0)).sum())

        values = weights.tolist()
        omegas.extend(values)
        group["selfcheck_weight"] = weights.unsqueeze(1).expand(shape).clone()

    stats: dict[str, float] = {
        "selfcheck/episodes": float(len(omegas)),
        "selfcheck/missing": float(missing),
        # Episodes the self-check wanted to downweight but the reward gate spared.
        # A large number here means the scorer is penalising successful behaviour.
        "selfcheck/reward_gated": float(gated),
        "selfcheck/omega_mean": statistics.mean(omegas) if omegas else 1.0,
        "selfcheck/omega_min": min(omegas) if omegas else 1.0,
        "selfcheck/downweighted_fraction": (
            sum(omega < 1.0 for omega in omegas) / len(omegas) if omegas else 0.0
        ),
    }
    counts = Counter(omegas)
    # Every tier is logged at every step, including the empty ones, so a run's
    # curves do not change shape when a tier stops appearing.
    for tier in Q_CANDIDATES:
        stats[f"selfcheck/tier_{tier}"] = float(counts.get(tier, 0))
    off_table = sum(n for q, n in counts.items() if q not in Q_CANDIDATES)
    if off_table:
        logger.warning(
            "%d episodes carry a Q outside the four tiers; check the scorer",
            off_table,
        )
    stats["selfcheck/off_table"] = float(off_table)
    return stats
