# SPDX-License-Identifier: Apache-2.0

"""Turn per-episode self-check scores into the training batch's omega tensor.

The rollout workflow reports one ``selfcheck_q`` per episode in its metadata.
This module expands it into the token-aligned ``selfcheck_weight`` that
:mod:`areal.trainer.ppo.actor` multiplies into the policy advantages. Under turn
weighting the episode also carries a token-aligned ``selfcheck_turn_q``, which
becomes ``selfcheck_weight`` directly (``omega_it``).

It runs on the real training groups **before** DP padding, in the same place as
``examples/tau2/user_reliability.apply``, so the reported statistics count real
episodes and not padding rows.
"""

from __future__ import annotations

import statistics
from collections import Counter

import torch

from examples.tau2.selfcheck_scorer import SELFCHECK_STATUS

from areal.infra.rpc.rtensor import RTensor
from areal.selfcheck.scoring import Q_CANDIDATES
from areal.trainer.ppo.omega import compute_omega_weights
from areal.utils import logging

logger = logging.getLogger("SelfCheckWeights")

__all__ = ["attach_selfcheck_weights"]

# An episode whose self-check never produced a usable record trains unweighted;
# `selfcheck/missing` counts how often that happened.
MISSING_Q: float = 1.0

# Outcomes logged as fractions of the scored batch.
_REPORTED_STATUSES: tuple[str, ...] = (
    "invalid",
    "request_error",
    "deadline",
    "no_script",
    "skipped_success",
)
# Outcomes decided without sending a request.
_SKIPPED_STATUSES: frozenset[int] = frozenset(
    SELFCHECK_STATUS[name]
    for name in ("skipped_success", "skipped_no_policy_turn", "no_script")
)


def attach_selfcheck_weights(
    groups: list[dict[str, torch.Tensor]],
    *,
    key: str = "selfcheck_q",
    turn_key: str = "selfcheck_turn_q",
    reward_key: str | None = "original_rewards",
    require_column: bool = False,
) -> dict[str, float]:
    """Write ``selfcheck_weight`` onto every group; return logging statistics.

    ``omega_i`` is reward-gated: a successful episode keeps ``1.0`` whatever the
    self-check reported, so a misattributed event cannot suppress a behaviour
    that worked. See :mod:`areal.trainer.ppo.omega` for the evidence.

    Args:
        groups: Real (unpadded) training groups, each holding ``input_ids`` and,
            when the self-check ran, a per-episode ``key`` column.
        key: Metadata column carrying ``Q_i``.
        turn_key: Token-aligned column carrying the turn-level ``Q_it``. A
            group that has it (turn weighting) takes its ``selfcheck_weight``
            from it, reward-gated per row; ``key`` then only feeds the
            statistics, which stay per episode.
        reward_key: Column carrying ``R_i``. The default reads the raw task
            reward: ``rewards`` is the group-normalised value whenever
            ``gconfig.reward_normalization`` is on, and a normalised 1.0 is not
            a success. The column must be present; ``None`` disables the gate,
            which reproduces the ungated weighting the pre-experiments measured.
        require_column: Raise when a group lacks ``key`` instead of training it
            unweighted. Training sets this: with the self-check on, a missing
            column can only mean the workflow never received its settings, and
            treating it as ``Q=1`` would turn the run into a silent baseline.

    Returns:
        Statistics under the ``selfcheck/`` prefix.

    Raises:
        ValueError: On a missing ``key`` column under ``require_column``, a
            missing reward column while the gate is on, or a malformed column.
    """
    omegas: list[float] = []
    turn_groups = 0
    missing = 0
    gated = 0
    statuses: list[int] = []
    elapsed: list[float] = []
    for index, group in enumerate(groups):
        shape = group["input_ids"].shape
        if key in group:
            values = RTensor.localize(group[key]).reshape(-1).float().tolist()
        elif require_column:
            raise ValueError(
                f"group {index} has no {key} column although the self-check is "
                "on; the rollout workflow did not score it"
            )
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
        if reward_key is not None:
            if reward_key not in group:
                raise ValueError(
                    f"group {index} has no {reward_key} column for the reward "
                    "gate; pass reward_key=None to train ungated on purpose"
                )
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
        if turn_key in group:
            # Turn weighting: the column is already token-aligned (1.0 on
            # context tokens, 0.0 on concat padding where loss_mask is 0).
            # The per-episode values above stay the statistics.
            turn_scores = RTensor.localize(group[turn_key]).float()
            if turn_scores.shape != shape:
                raise ValueError(
                    f"{turn_key} has shape {tuple(turn_scores.shape)} for "
                    f"input_ids {tuple(shape)}"
                )
            if not bool(((turn_scores >= 0) & (turn_scores <= 1)).all()):
                raise ValueError(f"{turn_key} must be in [0, 1]")
            group["selfcheck_weight"] = compute_omega_weights(
                turn_scores, rewards=rewards
            )
            turn_groups += 1
        else:
            group["selfcheck_weight"] = weights.unsqueeze(1).expand(shape).clone()
        statuses.extend(_episode_column(group, "selfcheck_status", shape[0], int))
        elapsed.extend(_episode_column(group, "selfcheck_elapsed_s", shape[0], float))

    stats: dict[str, float] = {
        "selfcheck/episodes": float(len(omegas)),
        "selfcheck/missing": float(missing),
        # Groups weighted per turn; 0 under trajectory weighting.
        "selfcheck/turn_groups": float(turn_groups),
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
    stats.update(_outcome_stats(statuses, elapsed))
    return stats


def _episode_column(
    group: dict[str, torch.Tensor], name: str, size: int, cast: type
) -> list:
    """One value per sequence from an optional per-episode column."""
    if name not in group:
        return []
    values = [cast(v) for v in RTensor.localize(group[name]).reshape(-1).tolist()]
    if len(values) != size:
        raise ValueError(f"{name} has {len(values)} entries for {size} sequences")
    return values


def _outcome_stats(statuses: list[int], elapsed: list[float]) -> dict[str, float]:
    """How the scorer requests ended, and how long the scored ones took.

    Fractions are over the episodes that carry a status. Every key is logged at
    every step, as zeros when no episode reported one, so curves keep their
    shape. ``elapsed_*`` leaves out the episodes skipped without a request; they
    would pull the median towards zero and hide the scorer's latency.
    """
    counts = Counter(statuses)
    total = len(statuses)
    stats = {
        f"selfcheck/{name}": counts.get(SELFCHECK_STATUS[name], 0) / total
        if total
        else 0.0
        for name in _REPORTED_STATUSES
    }
    if elapsed and len(elapsed) != total:
        raise ValueError(
            f"selfcheck_elapsed_s covers {len(elapsed)} episodes but "
            f"selfcheck_status covers {total}"
        )
    requested = [
        seconds
        for status, seconds in zip(statuses, elapsed)
        if status not in _SKIPPED_STATUSES
    ]
    stats["selfcheck/elapsed_p50"] = statistics.median(requested) if requested else 0.0
    stats["selfcheck/elapsed_max"] = max(requested) if requested else 0.0
    return stats
