# SPDX-License-Identifier: Apache-2.0

"""Critic-first batch updates using production engine operations."""

import copy
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch

from areal.api.io_struct import FinetuneSpec
from areal.utils import stats_tracker


def critic_optimizer_spec(spec: FinetuneSpec, updates: int) -> FinetuneSpec:
    """Budget scheduler steps for the critic's repeated dataset passes."""
    return replace(spec, total_train_epochs=spec.total_train_epochs * max(updates, 1))


def summarize_updates(stats: list[dict[str, float]]) -> dict[str, float]:
    """Report engine-confirmed optimizer work, never infer success from calls."""
    successful = sum(s.get("update_successful", 0) == 1 for s in stats)
    effective = sum(
        s.get("update_successful", 0) == 1
        and math.isfinite(s.get("grad_norm", float("nan")))
        and s.get("grad_norm", 0) > 0
        and s.get("lr", 0) > 0
        for s in stats
    )
    return {
        "attempted": float(len(stats)),
        "successful": float(successful),
        "skipped": float(len(stats) - successful),
        "effective": float(effective),
        "nonfinite": float(
            sum(not math.isfinite(s.get("grad_norm", float("nan"))) for s in stats)
        ),
        "all_masked": float(sum(s.get("dis_all_masked", 0) for s in stats)),
    }


def require_single_update(report: Any, role: str) -> None:
    """Controller tensor dispatch repeats each DP report per assigned row."""
    reports = report if isinstance(report, list) else [report]
    if not reports:
        raise RuntimeError(f"Missing {role} optimizer report")
    for item in reports:
        expected = {"attempted": 1.0, "successful": 1.0, "skipped": 0.0}
        if (
            not isinstance(item, dict)
            or any(item.get(key) != value for key, value in expected.items())
            or item.get("nonfinite", 0) != 0
        ):
            raise RuntimeError(f"{role} did not complete one optimizer update: {item}")


def _effective_updates(report: Any) -> float:
    reports = report if isinstance(report, list) else [report]
    return min(item["effective"] for item in reports)


def actor_update_completed(report: Any) -> bool:
    reports = report if isinstance(report, list) else [report]
    if reports and all(
        isinstance(item, dict)
        and item.get("all_masked", 0) == 1
        and item.get("successful") == 0
        and item.get("effective") == 0
        for item in reports
    ):
        return False
    require_single_update(report, "actor")
    return True


def update_critic_before_actor(
    actor: Any,
    critic: Any,
    rollout_batch: list[dict[str, Any]],
    critic_batch: list[dict[str, Any]],
    updates: int,
    before_actor_update: Callable[[], None] | None = None,
    *,
    before_critic_update: Callable[[], None] | None = None,
    compute_user_grad_cosine: bool = False,
    extra_batches: list[Any] | None = None,
) -> dict[str, Any]:
    """Fit K times, then update the actor once using the last pre-fit GAE.

    The caller supplies the initial rollout and its V0-based GAE. Each subsequent
    pass uses fresh values for both GAE and value clipping. As in CompactionRL
    train_critic, the last forward is V_{K-1}, before the last optimizer step.
    In controller mode, retain both RPC outputs per refresh for step-end cleanup.
    """
    if isinstance(updates, bool) or not isinstance(updates, int) or updates < 1:
        raise ValueError("critic updates must be a positive integer")
    if not rollout_batch or len(rollout_batch) != len(critic_batch):
        raise ValueError("Expected matching non-empty rollout and critic batches")
    # Keep ordinary PPO's padding-derived bootstrap when no flags are provided.
    # Explicit episodes are validated on the actor worker during GAE.
    explicit = "terminated" in rollout_batch[0]
    if any(
        ("terminated" in row) != explicit
        or ("truncated" in row) != explicit
        or (not explicit and "bootstrap_mask" in row)
        for row in rollout_batch
    ):
        raise ValueError("Provide terminated and truncated together for every row")

    batch = critic_batch
    actor_value_update_index = 0
    critic_reports = []
    for update_index in range(1, updates + 1):
        if update_index > 1:
            # Always restart with unshifted rollout masks and log probabilities,
            # including the original critic-only prefix and per-user weights.
            raw = copy.deepcopy(rollout_batch)
            values = critic.compute_values(raw)
            actor_value_update_index = len(critic_reports)
            if len(values) != len(raw):
                raise RuntimeError(
                    "Critic returned the wrong number of value trajectories"
                )
            for row, value in zip(raw, values, strict=True):
                row["values"] = (
                    value.detach() if isinstance(value, torch.Tensor) else value
                )
            # RPC moves tensors to CUDA before entering compute_advantages.
            # Resume the actor's TMS allocations even for this tensor-only call.
            if before_actor_update is not None:
                before_actor_update()
            batch = actor.compute_advantages(raw)
            if len(batch) != len(raw):
                raise RuntimeError(
                    "Actor returned the wrong number of advantage trajectories"
                )
            if extra_batches is not None:
                extra_batches.extend((values, batch))

        if before_critic_update is not None:
            before_critic_update()
        report = critic.ppo_update(
            copy.deepcopy(batch), critic_update_index=update_index
        )
        require_single_update(report, "critic")
        critic_reports.append(report)
        critic.step_lr_scheduler()

    if before_actor_update is not None:
        before_actor_update()
    actor_report = (
        actor.ppo_update(batch, compute_user_grad_cosine=True)
        if compute_user_grad_cosine
        else actor.ppo_update(batch)
    )
    all_masked = not actor_update_completed(actor_report)
    if not all_masked:
        actor.step_lr_scheduler()
    with stats_tracker.scope("sao_updates"):
        stats_tracker.scalar(
            critic_attempted=float(updates),
            critic_successful=float(updates),
            critic_effective=sum(_effective_updates(r) for r in critic_reports),
            actor_value_update_index=float(actor_value_update_index),
            actor_attempted=1.0,
            actor_successful=0.0 if all_masked else 1.0,
            actor_effective=_effective_updates(actor_report),
        )
    return {
        "critic": critic_reports,
        "actor": actor_report,
        "actor_updated": not all_masked,
    }
