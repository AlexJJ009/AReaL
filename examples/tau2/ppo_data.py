# SPDX-License-Identifier: Apache-2.0
"""Shared PPO-matched multi-pack training and fixed three-domain test set."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset

from examples.tau2 import benchmark_variant, task_pack
from examples.tau2.contracts import build_sampling_schedule
from examples.tau2.utils import Tau2PPOConfig

from areal.utils import logging

logger = logging.getLogger("Tau2Train")


def build_ppo_train_dataset(
    config: Tau2PPOConfig, dataset_kwargs: dict[str, Any]
) -> Dataset:
    """Use official fixed A/R train plus packs; budgets cannot bias task coverage.

    A pack domain outside ``config.domains`` is skipped rather than refused, so one
    multi-domain pack serves runs that train on a subset of its domains.
    """
    from examples.tau2.train import get_tau2_dataset

    selected = set(config.domains)
    if not selected or not selected <= {"airline", "retail", "telecom"}:
        raise ValueError(f"Unsupported PPO training domains: {sorted(selected)}")
    if not config.train_task_packs:
        raise ValueError("PPO requires train_task_packs (AReaL task pack)")
    packs = [str(Path(p).resolve(strict=True)) for p in config.train_task_packs]
    if len(set(packs)) != len(packs):
        raise ValueError("Duplicate task pack paths")
    config.train_task_packs = packs
    official_domains = tuple(d for d in ("airline", "retail") if d in selected)
    rows = (
        [
            {**r, "task_pack": None}
            for r in get_tau2_dataset(
                **{**dataset_kwargs, "domain": official_domains}, split="train"
            )
        ]
        if official_domains
        else []
    )
    for pack in packs:
        pack_domains = tuple(task_pack.domains(pack))
        if not pack_domains:
            raise ValueError(f"Pack declares no domains: {pack}")
        # A pack may carry domains this run does not train on (the self-check
        # ablation pins `domains: [airline, retail]` and uses a pack that also
        # carries Telecom), so an unselected domain is filtered out here. A pack
        # with no selected domain at all is still a configuration mistake: it
        # would contribute nothing to the pool.
        domains = tuple(d for d in pack_domains if d in selected)
        if not domains:
            raise ValueError(
                f"Pack domains {pack_domains} are all outside the selected "
                f"domains {tuple(sorted(selected))}: {pack}"
            )
        if domains != pack_domains:
            logger.info(
                "Pack %s: training on %s, skipping %s (not in `domains`)",
                pack,
                domains,
                tuple(d for d in pack_domains if d not in selected),
            )
        pack_rows = task_pack._task_pack_rows(
            pack, domains, provenance=dataset_kwargs["provenance"], seed=config.seed
        )
        # The source_id is also used for traces and retry identity. Include the
        # manifest-verified pack root, not only its domain-local task id.
        rows.extend(
            {**r, "source_id": f"pack:{pack}:{r['domain']}:{r['task_id']}"}
            for r in pack_rows
        )
    identities = [(r["domain"], r["task_id"], r["task_pack"]) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate tasks in PPO pool")
    counts = Counter(r["domain"] for r in rows)
    if set(counts) != selected:
        raise ValueError("Every selected training domain requires tasks")
    expected = {
        d: n * config.samples_per_task_per_epoch * config.gconfig.n_samples
        for d, n in counts.items()
    }
    if (
        config.domain_effective_episodes
        and config.domain_effective_episodes != expected
    ):
        raise ValueError(
            f"PPO budgets must repeat every task equally: expected {expected}"
        )
    config.domain_effective_episodes = expected
    scheduled = build_sampling_schedule(
        rows,
        domain_effective_episodes={
            d: n // config.gconfig.n_samples for d, n in expected.items()
        },
        # Schedule prompt groups with PPO's one-row rule; sampling expands each
        # prompt later. This preserves PPO order for any proposed GRPO group size.
        algorithm="ppo",
        seed=config.seed,
    )
    if config.task_limit is not None and config.task_limit < len(scheduled):
        raise ValueError("task_limit must not truncate the PPO schedule")
    if config.train_dataset.drop_last:
        raise ValueError("PPO uniform coverage requires drop_last=false")
    random.Random(config.seed).shuffle(scheduled)
    return Dataset.from_list(scheduled)


_OFFICIAL_TEST_COUNTS: dict[str, int] = {
    "airline": 20,
    "retail": 40,
    "telecom": 40,
}


def build_ppo_eval_dataset(
    config: Tau2PPOConfig, dataset_kwargs: dict[str, Any]
) -> Dataset:
    """Official test tasks, filtered to ``eval_domains`` (or ``domains``)."""
    from examples.tau2.train import get_tau2_dataset

    eval_domains = (
        tuple(config.eval_domains)
        if getattr(config, "eval_domains", None)
        else tuple(config.domains)
        if config.domains
        else tuple(_OFFICIAL_TEST_COUNTS)
    )
    benchmark_variant.validate_task_files("fixed", eval_domains)
    kwargs = {**dataset_kwargs, "domain": eval_domains, "experiment_mode": "formal"}
    rows = list(get_tau2_dataset(**kwargs, split="test"))
    counts = Counter(r["domain"] for r in rows)
    expected = {d: _OFFICIAL_TEST_COUNTS[d] for d in eval_domains}
    if counts != expected:
        raise ValueError(f"PPO evaluation requires {expected} test tasks, got {counts}")
    if len({(r["domain"], r["task_id"]) for r in rows}) != sum(expected.values()):
        raise ValueError("Duplicate PPO evaluation tasks")
    return Dataset.from_list(rows)


def ppo_config_summary(config: Tau2PPOConfig, train: Dataset, valid: Dataset) -> dict:
    """Small readback of resolved settings, coverage, and global/policy clocks."""
    return {
        "model": config.actor.path,
        "critic_init": config.critic.path,
        "critic_head_init": (
            {"weight": 0, "bias": config.critic_head_bias_init}
            if config.critic.path == config.actor.path
            else "checkpoint unchanged"
        ),
        "parser": config.rollout.agent.tool_call_parser,
        "seed": config.seed,
        "algorithm": config.algorithm,
        "loss": "clipped PPO (decoupled async correction)",
        "gamma": config.actor.discount,
        "actor_lambda": config.actor.gae_lambda,
        "actor_lambda_kwargs": dict(config.actor.gae_lambda_kwargs or {}),
        "critic_lambda": config.actor.critic_gae_lambda,
        "advantage_whitening": config.actor.adv_norm is not None,
        "actor_clip": config.actor.eps_clip,
        "actor_clip_upper": config.actor.eps_clip_higher,
        "value_clip": config.critic.eps_clip,
        "actor_lr": config.actor.optimizer.lr,
        "critic_lr": config.critic.optimizer.lr,
        "freeze_critic_attention": config.critic.freeze_critic_attention,
        "warmup_steps": config.num_critic_only_steps,
        "batch_episodes": config.train_batch_episodes,
        "samples_per_task_per_epoch": config.samples_per_task_per_epoch,
        "domain_budgets_per_epoch": config.domain_effective_episodes,
        "scheduled_episodes_per_epoch": len(train),
        "epochs": config.total_train_epochs,
        "global_train_steps": config.total_train_steps,
        "actor_update_steps": config.total_train_steps - config.num_critic_only_steps,
        "total_train_episodes": config.effective_episodes,
        "train_domains": list(config.domains),
        "eval_domains": list(getattr(config, "eval_domains", None) or config.domains),
        "eval_tasks": dict(Counter(r["domain"] for r in valid)),
        "eval_repeats": config.eval_gconfig.n_samples,
        "eval_temperature": config.eval_gconfig.temperature,
        "eval_before_train": False
        if config.offline_eval_only
        else config.evaluator.eval_before_train,
        "eval_every_global_steps": None
        if config.offline_eval_only
        else config.evaluator.freq_steps,
        "saver_every_global_steps": config.saver.freq_steps,
        "eval_steps": []
        if config.offline_eval_only
        else sorted(
            {
                *([0] if config.evaluator.eval_before_train else []),
                *range(
                    config.evaluator.freq_steps,
                    config.total_train_steps + 1,
                    config.evaluator.freq_steps,
                ),
                config.total_train_steps,
            }
        ),
        "max_head_offpolicyness": config.rollout.max_head_offpolicyness,
        "recompute_logprob": config.actor.recompute_logprob,
        "use_decoupled_loss": config.actor.use_decoupled_loss,
    }
