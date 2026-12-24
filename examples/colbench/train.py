# SPDX-License-Identifier: Apache-2.0
"""ColBench-Backend online PPO / User-Aware PPO training entrypoint."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
import warnings
from pathlib import Path
from typing import Any

from datasets import Dataset
from omegaconf import OmegaConf

from examples.colbench.config import (
    PINNED_ACTOR_MODELS,
    ColBenchEnvConfig,
    ColBenchPPOConfig,
)
from examples.colbench.gigpo import STEP_GAMMA
from examples.colbench.trainer import ColBenchPPOTrainer
from examples.tau2.user_memory import EpochStratifiedUserDataset, normalize_user_pool

from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import load_expr_config
from areal.utils import logging

logger = logging.getLogger("ColBenchTrain")


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except PermissionError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except PermissionError:
        return False


def resolve_pinned_hf_snapshot(source: str) -> str:
    """Resolve ``org/repo@commit`` (or an existing local dir) to an immutable path."""
    local = Path(source)
    if _safe_is_dir(local):
        return str(local.resolve())
    try:
        repo_id, revision = source.rsplit("@", 1)
    except ValueError as exc:
        raise ValueError(
            f"Actor source must be pinned as org/repo@revision or an existing local directory, got {source!r}"
        ) from exc
    if repo_id.count("/") != 1 or not repo_id or not revision:
        raise ValueError(f"Invalid pinned HF model spec: {source!r}")
    from huggingface_hub import snapshot_download

    resolved = str(snapshot_download(repo_id=repo_id, revision=revision))
    if not resolved:
        raise ValueError(f"Empty snapshot path resolved for {source!r}")
    return resolved


def resolve_actor_and_critic_snapshots(config: ColBenchPPOConfig) -> str:
    """Bind actor, rollout, tokenizer, and critic paths to resolved local directories."""
    source = config.actor.path
    snapshot = resolve_pinned_hf_snapshot(source)
    config.actor.path = snapshot
    config.tokenizer_path = snapshot
    config.rollout.tokenizer_path = snapshot
    config.sglang.model_path = snapshot
    config.vllm.model = snapshot
    if config.ref is not None and config.ref.path == source:
        config.ref.path = snapshot
    if config.critic is not None:
        if config.critic.path == source:
            config.critic.path = snapshot
        else:
            config.critic.path = resolve_pinned_hf_snapshot(config.critic.path)
    config.validate_vapo_critic_controls()
    return snapshot


def load_colbench_jsonl(
    path: str | Path,
    *,
    limit: int,
    split_name: str,
    allow_placeholder: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load up to ``limit`` ColBench-Backend JSONL tasks.

    Returns ``(rows, source_tag)`` where ``source_tag`` is ``'file'`` or
    ``'placeholder_for_check_config'`` when ``allow_placeholder=True`` and the
    GPFS path is unavailable on a CPU config-check host.
    """
    fpath = Path(path)
    if not _safe_is_file(fpath):
        if not allow_placeholder:
            raise FileNotFoundError(f"ColBench {split_name} JSONL not found: {fpath}")
        rows = [
            {
                "task_id": idx,
                "problem_description": f"Placeholder {split_name} problem {idx}",
                "ground_truth": f"def solve_{split_name}_{idx}(x):\n    return x\n",
                "test_cases": json.dumps(
                    {"t0": f"solve_{split_name}_{idx}(1)"}, ensure_ascii=False
                ),
            }
            for idx in range(limit)
        ]
        return rows, "placeholder_for_check_config"

    rows = []
    with open(fpath, encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            raw = json.loads(line)
            for req in ("problem_description", "ground_truth", "test_cases"):
                if req not in raw:
                    raise ValueError(
                        f"Missing required key {req!r} at {fpath}:{idx + 1}"
                    )
            tests = raw["test_cases"]
            rows.append(
                {
                    "task_id": int(raw.get("task_id", idx)),
                    "problem_description": str(raw["problem_description"]),
                    "ground_truth": str(raw["ground_truth"]),
                    # Serialize nested test_cases dict as JSON string so HuggingFace
                    # Arrow Dataset preserves heterogeneously keyed dicts cleanly.
                    "test_cases": (
                        tests
                        if isinstance(tests, str)
                        else json.dumps(tests, ensure_ascii=False)
                    ),
                }
            )
            if len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"ColBench {split_name} file {fpath} is empty")
    return rows, "file"


def build_colbench_datasets(
    config: ColBenchPPOConfig,
    *,
    allow_placeholder: bool = False,
) -> tuple[Dataset | EpochStratifiedUserDataset, Dataset | None, dict[str, str]]:
    """Build train and validation datasets and enforce zero train/eval overlap."""
    econfig = config.econfig
    train_rows, train_src = load_colbench_jsonl(
        econfig.train_file,
        limit=econfig.num_train_tasks,
        split_name="train",
        allow_placeholder=allow_placeholder,
    )
    if (
        config.experiment_mode == "formal"
        and train_src == "file"
        and len(train_rows) != econfig.num_train_tasks
    ):
        raise ValueError(
            f"Formal ColBench training expected {econfig.num_train_tasks} tasks in "
            f"{econfig.train_file}, found {len(train_rows)}"
        )

    eval_rows: list[dict[str, Any]] = []
    eval_src = "disabled"
    if config.valid_dataset is not None and config.online_eval_enabled:
        eval_rows, eval_src = load_colbench_jsonl(
            econfig.test_file,
            limit=econfig.num_eval_tasks,
            split_name="test",
            allow_placeholder=allow_placeholder,
        )
        if (
            config.experiment_mode == "formal"
            and eval_src == "file"
            and len(eval_rows) != econfig.num_eval_tasks
        ):
            raise ValueError(
                f"Formal ColBench eval expected {econfig.num_eval_tasks} tasks in "
                f"{econfig.test_file}, found {len(eval_rows)}"
            )
        if train_src == "file" and eval_src == "file":
            train_fps = {
                (r["problem_description"].strip(), r["ground_truth"].strip())
                for r in train_rows
            }
            overlap = sum(
                1
                for r in eval_rows
                if (r["problem_description"].strip(), r["ground_truth"].strip())
                in train_fps
            )
            if overlap > 0:
                raise ValueError(
                    f"Detected {overlap} overlapping tasks between train_file "
                    f"({econfig.train_file}) and test_file[:{len(eval_rows)}] "
                    f"({econfig.test_file})!"
                )

    rng = random.Random(config.seed)
    rng.shuffle(train_rows)
    if config.task_limit is not None:
        if config.task_limit < 1:
            raise ValueError("task_limit must be positive")
        train_rows = train_rows[: min(config.task_limit, len(train_rows))]

    train_ds: Dataset | EpochStratifiedUserDataset = Dataset.from_list(train_rows)
    if econfig.user_pool:
        pool = normalize_user_pool(econfig.user_pool)
        train_ds = EpochStratifiedUserDataset(
            train_ds,
            num_users=len(pool),
            mode=econfig.user_sampling,
            seed=config.seed,
        )
        # Preserve stratified 1/K interleaving order inside DistributedSampler.
        config.train_dataset.shuffle = False

    valid_ds = Dataset.from_list(eval_rows) if eval_rows else None
    return train_ds, valid_ds, {"train_source": train_src, "eval_source": eval_src}


def validate_colbench_recipe(config: ColBenchPPOConfig) -> None:
    """Verify all locked ColBench PPO / UA-PPO hyperparameters and GPU layout."""
    econfig = config.econfig
    actor = config.actor
    critic = config.critic

    config.validate_vapo_critic_controls()
    if config.enable_offload or (critic is not None and critic.offload):
        for role_name, specs in (
            ("actor", actor.scheduling_spec),
            ("critic", critic.scheduling_spec if critic is not None else ()),
        ):
            for spec in specs:
                alloc_conf = (spec.env_vars or {}).get("PYTORCH_CUDA_ALLOC_CONF", "")
                if "expandable_segments:True" in alloc_conf:
                    raise ValueError(
                        f"{role_name}.scheduling_spec env_vars sets "
                        f"PYTORCH_CUDA_ALLOC_CONF={alloc_conf!r}, which disables "
                        "torch_memory_saver when enable_offload/critic.offload is active"
                    )
    vapo_no_norm = config.algorithm == "vapo" and actor.adv_norm is None
    ablations = {
        "-lambda1": config.vapo_actor_lambda1,
        "-nocenter": not actor.center_advantages,
        "-sao": config.vapo_actor_sao,
        "-defermem": config.vapo_defer_memory,
    }
    if config.algorithm == "vapo":
        ablations["-nonorm"] = vapo_no_norm
    active = [tag for tag, enabled in ablations.items() if enabled]
    if len(active) > 1 and active not in (
        ["-lambda1", "-nocenter"],
        ["-nocenter", "-defermem"],
    ):
        raise ValueError(
            "ColBench VAPO ablations are mutually exclusive except "
            "no centering paired with actor lambda=1 or deferred memory"
        )
    scenario_trial = "warmup-vapo-3user-scenario-colbench-"
    if config.vapo_scenario_warmup or config.trial_name.startswith(scenario_trial):
        expected = f"{scenario_trial}s{config.num_critic_only_steps}-fmt"
        if (
            not config.vapo_scenario_warmup
            or active != ["-defermem"]
            or config.trial_name != expected
            or Path(config.cluster.fileroot).name != expected
        ):
            raise ValueError(f"Deferred memory requires a separate {expected} warmup")
    elif active or config.trial_name.endswith(tuple(ablations)):
        suffix = "".join(active)
        if config.critic_updates_before_actor:
            suffix += f"-k{config.critic_updates_before_actor}"
        if config.vapo_memory_init != "inherit":
            suffix += f"-{config.vapo_memory_init}"
        suffix += config.vapo_control_suffix
        if config.algorithm == "vapo" and config.user_loss_agg_mode != "none":
            suffix += config.vapo_loss_agg_tag
        single_27b = (
            not econfig.user_pool and econfig.user_llm == ColBenchEnvConfig.user_llm
        )
        if (
            not active
            or not config.trial_name.endswith(suffix)
            or config.trial_name.removesuffix(suffix).endswith(tuple(ablations))
            or Path(config.cluster.fileroot).name != config.trial_name
            or config.algorithm != "vapo"
            or config.experiment_mode != "formal"
            or config.num_critic_only_steps != 0
            or not econfig.require_answer_format
            or (
                len(econfig.user_pool or []) != 3
                and not (
                    single_27b
                    and (
                        active == ["-lambda1"]
                        or config.vapo_warmup_input == "memory_scenario"
                    )
                )
                and not config.vapo_memory_control
            )
            or (
                (config.vapo_actor_sao or vapo_no_norm)
                and (config.critic_user_scenario or config.critic_user_memory)
            )
            or (config.vapo_defer_memory and not config.vapo_joint_critic)
        ):
            raise ValueError(
                "ColBench VAPO ablations require a separate matching trial for formal "
                "three-user format-gated main training (also single-27B for -lambda1 "
                "or an MS warmup without centering), "
                "with a blind critic for -sao or -nonorm and Memory + Scenario for -defermem"
            )

    if econfig.prompt_format != "chat":
        raise ValueError(
            f"ColBench RL training requires econfig.prompt_format='chat', got {econfig.prompt_format!r}"
        )
    if econfig.enable_thinking:
        raise ValueError("ColBench RL recipe requires enable_thinking=False")
    if config.gconfig.max_new_tokens != econfig.max_completion_tokens:
        raise ValueError(
            f"gconfig.max_new_tokens ({config.gconfig.max_new_tokens}) must match "
            f"econfig.max_completion_tokens ({econfig.max_completion_tokens})"
        )
    if config.gconfig.max_tokens != econfig.context_window_tokens:
        raise ValueError(
            f"gconfig.max_tokens ({config.gconfig.max_tokens}) must match "
            f"econfig.context_window_tokens ({econfig.context_window_tokens})"
        )
    if config.sglang.context_length != econfig.context_window_tokens:
        raise ValueError(
            f"sglang.context_length ({config.sglang.context_length}) must match "
            f"econfig.context_window_tokens ({econfig.context_window_tokens})"
        )

    samples = int(config.gconfig.n_samples)
    if config.algorithm in ("ppo", "vapo") and samples != 1:
        raise ValueError(
            f"ColBench {config.algorithm.upper()} requires gconfig.n_samples=1, got {samples}"
        )
    if config.train_batch_episodes % samples != 0:
        raise ValueError("train_batch_episodes must be divisible by gconfig.n_samples")
    prompt_groups = config.train_batch_episodes // samples
    if config.train_dataset.batch_size != prompt_groups:
        raise ValueError(
            f"train_dataset.batch_size ({config.train_dataset.batch_size}) must equal "
            f"train_batch_episodes / n_samples = {prompt_groups}"
        )
    if config.rollout.queue_size < 2 * config.train_dataset.batch_size:
        raise ValueError(
            f"rollout.queue_size ({config.rollout.queue_size}) must be >= "
            f"2 * train_dataset.batch_size ({2 * config.train_dataset.batch_size})"
        )

    if (
        config.gconfig.greedy
        or config.gconfig.temperature <= 0
        or config.gconfig.top_p != 1.0
        or config.gconfig.top_k != int(1e8)
        or config.gconfig.frequency_penalty != 0.0
    ):
        raise ValueError(
            "ColBench RL rollout requires non-greedy temperature>0, top_p=1.0, "
            "top_k=100000000, and frequency_penalty=0.0"
        )
    if actor.temperature != config.gconfig.temperature:
        raise ValueError("actor.temperature must match gconfig.temperature")

    # Verify GPU allocation totals match cluster.n_gpus_per_node (default: 3 AReaL GPUs
    # = 1 rollout SGLang GPU + 2 colocated FSDP Actor/Critic GPUs; or 1 GPU when rollout
    # is explicitly colocated with actor via rollout.scheduling_strategy.type=colocation).
    rollout_alloc = ModelAllocation.from_str(config.rollout.backend, name="rollout")
    actor_alloc = ModelAllocation.from_str(config.actor.backend, name="actor")
    rollout_strat = getattr(config.rollout, "scheduling_strategy", None)
    rollout_strat_type = getattr(rollout_strat, "type", None)
    if str(rollout_strat_type) == "colocation":
        expected_gpus = max(rollout_alloc.world_size, actor_alloc.world_size)
    else:
        expected_gpus = rollout_alloc.world_size + actor_alloc.world_size
    if config.cluster.n_gpus_per_node != expected_gpus:
        raise ValueError(
            f"cluster.n_gpus_per_node ({config.cluster.n_gpus_per_node}) must equal "
            f"expected GPUs ({expected_gpus}; rollout={rollout_alloc.world_size}, "
            f"actor/critic={actor_alloc.world_size}, strategy={rollout_strat_type})"
        )

    if config.algorithm == "ppo":
        actor_is_local = _safe_is_dir(Path(actor.path))
        if not actor_is_local and actor.path not in PINNED_ACTOR_MODELS:
            raise ValueError(
                f"ColBench PPO requires pinned actor in {PINNED_ACTOR_MODELS!r} "
                f"(or an existing local snapshot dir), got {actor.path!r}"
            )
        if critic is None or not critic.is_critic:
            raise ValueError("ColBench PPO requires a learned scalar critic")
        if not (
            not actor.use_direct_dis_loss
            and not actor.use_sapo_loss
            and not actor.use_cispo_loss
            and actor.eps_clip == 0.2
            and actor.eps_clip_higher in (None, 0.2)
            and actor.discount == 1.0
            and actor.gae_lambda == 1.0
            and actor.critic_gae_lambda == 1.0
            and actor.reward_scaling == 1.0
            and actor.reward_bias == 0.0
            and actor.reward_norm is None
            and not actor.overlong_reward_penalty
            and not config.gconfig.reward_normalization
            and config.critic_updates_before_actor == 0
            and not critic.freeze_critic_attention
            and not critic.use_lora
            and not critic.init_from_scratch
            and critic.eps_clip == 0.5
            and not critic.mask_no_eos_with_zero
            and config.ref is None
            and config.teacher is None
            and actor.kl_ctl == 0.0
        ):
            raise ValueError(
                "ColBench PPO contract violated: expected clipped surrogate eps=0.2, "
                "gamma=1.0, lambda=1.0, critic value clip=0.5, no KL/ref/reward_norm"
            )

        adv_norm = actor.adv_norm
        if (
            adv_norm is None
            or adv_norm.mean_level not in ("batch", None)
            or (
                adv_norm.std_level,
                adv_norm.mean_leave1out,
                adv_norm.std_unbiased,
                adv_norm.eps,
            )
            != ("batch", False, True, 1e-8)
        ):
            raise ValueError(
                "ColBench PPO requires actor.adv_norm with mean_level in ('batch', null) "
                "and std_level='batch'"
            )

        rejection = actor.rejection_sampling
        if not (
            actor.use_decoupled_loss
            and actor.recompute_logprob
            and actor.prox_logp_method == "recompute"
            and actor.importance_sampling_level == "token"
            and config.rollout.max_head_offpolicyness == 2
            and rejection is not None
            and (
                rejection.level,
                rejection.action,
                rejection.metric,
                rejection.upper,
                rejection.lower,
            )
            == ("token", "mask", "ratio", 5.0, None)
        ):
            raise ValueError(
                "ColBench async PPO requires decoupled loss, recompute_logprob, "
                "token ratio mask > 5.0, and max_head_offpolicyness=2"
            )
    elif config.algorithm in ("grpo", "gigpo"):
        actor_is_local = _safe_is_dir(Path(actor.path))
        if not actor_is_local and actor.path not in PINNED_ACTOR_MODELS:
            raise ValueError(
                f"ColBench GRPO requires pinned actor in {PINNED_ACTOR_MODELS!r} "
                f"(or an existing local snapshot dir), got {actor.path!r}"
            )
        if critic is not None:
            raise ValueError("ColBench GRPO requires critic=None")
        if samples < 2 or (config.experiment_mode == "formal" and samples != 8):
            raise ValueError(
                f"ColBench formal GRPO requires gconfig.n_samples=8 (>=2 in qualification), got {samples}"
            )
        reward_norm = actor.reward_norm
        if config.algorithm == "gigpo":
            if not (
                actor.gigpo
                and reward_norm is None
                and actor.critic_gae_lambda is None
                and econfig.user_sampling == "group_mixed"
                and len(econfig.user_pool) == 3
                and econfig.require_answer_format
                and econfig.reward_mode == "pass_frac"
                and config.trial_name.startswith("colbench-gigpo-3user-groupmixed-fmt")
                and Path(config.cluster.fileroot).name == config.trial_name
            ):
                raise ValueError(
                    "ColBench GiGPO requires a separate gigpo trial, three group_mixed users, "
                    "format-gated pass_frac and no additional reward normalization or critic"
                )
        elif reward_norm is None or (
            reward_norm.mean_level,
            reward_norm.std_level,
            reward_norm.group_size,
        ) != ("group", "group", samples):
            raise ValueError(
                f"ColBench GRPO requires group reward_norm matching n_samples={samples}"
            )
        if not (
            not actor.use_direct_dis_loss
            and not actor.use_sapo_loss
            and not actor.use_cispo_loss
            and actor.eps_clip == 0.2
            and actor.eps_clip_higher in (0.2, 0.28)
            and actor.discount == 1.0
            and actor.reward_scaling == 1.0
            and actor.reward_bias == 0.0
            and actor.adv_norm is None
            and not actor.user_adv_norm
            and not actor.overlong_reward_penalty
            and not config.gconfig.reward_normalization
            and config.num_critic_only_steps == 0
            and config.critic_updates_before_actor == 0
            and config.ref is None
            and config.teacher is None
            and actor.kl_ctl == 0.0
        ):
            raise ValueError(
                f"ColBench {config.algorithm.upper()} contract violated: expected eps_clip=0.2, "
                "eps_clip_higher in {0.2, 0.28}, actor.discount=1.0, "
                "no adv_norm/critic/KL/ref"
            )
        rejection = actor.rejection_sampling
        if not (
            actor.use_decoupled_loss
            and actor.recompute_logprob
            and actor.prox_logp_method == "recompute"
            and actor.importance_sampling_level == "token"
            and config.rollout.max_head_offpolicyness == 2
            and rejection is not None
            and (
                rejection.level,
                rejection.action,
                rejection.metric,
                rejection.upper,
                rejection.lower,
            )
            == ("token", "mask", "ratio", 5.0, None)
        ):
            raise ValueError(
                "ColBench async GRPO requires decoupled loss, recompute_logprob, "
                "token ratio mask > 5.0, and max_head_offpolicyness=2"
            )
    elif config.algorithm == "vapo":
        actor_is_local = _safe_is_dir(Path(actor.path))
        if not actor_is_local and actor.path not in PINNED_ACTOR_MODELS:
            raise ValueError(
                f"ColBench VAPO requires pinned actor in {PINNED_ACTOR_MODELS!r} "
                f"(or an existing local snapshot dir), got {actor.path!r}"
            )
        if critic is None or not critic.is_critic:
            raise ValueError("ColBench VAPO requires a learned scalar critic")
        if config.vapo_actor_lambda1:
            has_valid_actor_gae = (
                isinstance(actor.gae_lambda, float) and actor.gae_lambda == 1.0
            )
        else:
            expected_gae, expected_alpha = (
                ("areal.trainer.ppo.lambda_fn.sao_length_adaptive_gae", 1.5)
                if config.vapo_actor_sao
                else ("areal.trainer.ppo.lambda_fn.vapo_length_adaptive_gae", 0.05)
            )
            gae_kwargs = dict(actor.gae_lambda_kwargs or {})
            alpha = gae_kwargs.get("alpha")
            has_valid_actor_gae = (
                actor.gae_lambda == expected_gae
                and set(gae_kwargs) == {"alpha"}
                and not isinstance(alpha, bool)
                and isinstance(alpha, int | float)
                and math.isclose(alpha, expected_alpha, rel_tol=0.0, abs_tol=1e-9)
            )
        if not (
            not actor.use_direct_dis_loss
            and not actor.use_sapo_loss
            and not actor.use_cispo_loss
            and actor.eps_clip == 0.2
            and actor.eps_clip_higher == 0.28
            and actor.loss_reduction == "token_mean"
            and actor.discount == 1.0
            and actor.gae_timestep_unit == "token"
            and has_valid_actor_gae
            and actor.critic_gae_lambda == 1.0
            and actor.reward_scaling == 1.0
            and actor.reward_bias == 0.0
            and actor.reward_norm is None
            and not actor.overlong_reward_penalty
            and not config.gconfig.reward_normalization
            and (
                config.vapo_joint_critic
                or config.vapo_scenario_warmup
                or config.vapo_scenario_only
                or config.vapo_memory_control
                or not (config.critic_user_memory or config.critic_user_scenario)
            )
            and (
                config.user_loss_agg_mode == "none"
                or (
                    (
                        config.vapo_memory_control
                        or (config.vapo_joint_critic and not actor.center_advantages)
                    )
                    and config.num_critic_only_steps == 0
                    and config.user_loss_agg_mode
                    in ("batch_turn_sqrt", "turn_sqrt", "turn_mean", "user_bal")
                )
            )
            and not actor.user_adv_norm
            and bool(config.user_memory_init_path)
            == (
                config.critic_user_memory
                and config.num_critic_only_steps == 0
                and not config.vapo_defer_memory
                and not config.vapo_no_warmup
            )
            and not critic.freeze_critic_attention
            and not critic.use_lora
            and not critic.init_from_scratch
            and critic.eps_clip == 0.5
            and not critic.mask_no_eos_with_zero
            and config.ref is None
            and config.teacher is None
            and actor.kl_ctl == 0.0
        ):
            raise ValueError(
                "ColBench VAPO contract violated: expected eps_clip=0.2, "
                "eps_clip_higher=0.28, token_mean loss, gamma=1.0, "
                "VAPO actor alpha=0.05, SAO alpha=1.5 or explicit actor lambda=1.0, "
                "critic_gae_lambda=1.0, critic value clip=0.5, blind, Scenario-only, "
                "Memory-only or Memory + Scenario critic with matching initialization, "
                "no UA actor changes/KL/ref"
            )
        adv_norm = actor.adv_norm
        if adv_norm is not None and (
            adv_norm.mean_level,
            adv_norm.std_level,
            adv_norm.mean_leave1out,
            adv_norm.std_unbiased,
            adv_norm.eps,
        ) != ("batch", "batch", False, True, 1e-8):
            raise ValueError(
                "ColBench VAPO requires batch-whitened actor.adv_norm "
                "(mean_level='batch', std_level='batch') or null for -nonorm"
            )
        rejection = actor.rejection_sampling
        if not (
            actor.use_decoupled_loss
            and actor.recompute_logprob
            and actor.prox_logp_method == "recompute"
            and actor.importance_sampling_level == "token"
            and config.rollout.max_head_offpolicyness == 2
            and rejection is not None
            and (
                rejection.level,
                rejection.action,
                rejection.metric,
                rejection.upper,
                rejection.lower,
            )
            == ("token", "mask", "ratio", 5.0, None)
        ):
            raise ValueError(
                "ColBench async VAPO requires decoupled loss, recompute_logprob, "
                "token ratio mask > 5.0, and max_head_offpolicyness=2"
            )

    if config.online_eval_enabled:
        if config.eval_gconfig is None or config.eval_gconfig.temperature != 0.0:
            raise ValueError(
                "ColBench online evaluation requires eval_gconfig.temperature=0.0"
            )
        if config.eval_gconfig.n_samples != 1:
            raise ValueError("ColBench online evaluation uses eval_gconfig.n_samples=1")


def bind_schedule_and_episodes(
    config: ColBenchPPOConfig, train_items: int
) -> dict[str, int | float]:
    """Verify epoch count covers ``total_train_steps`` and compute exact episode budget."""
    bs = int(config.train_dataset.batch_size)
    steps_per_epoch = (
        train_items // bs
        if config.train_dataset.drop_last
        else math.ceil(train_items / bs)
    )
    if steps_per_epoch <= 0:
        raise ValueError(
            f"train_dataset size ({train_items}) is smaller than batch_size ({bs}) with drop_last=True"
        )
    available_steps = steps_per_epoch * int(config.total_train_epochs)
    if config.total_train_steps is None:
        config.total_train_steps = available_steps
    if not 0 < config.total_train_steps <= available_steps:
        raise ValueError(
            f"total_train_steps ({config.total_train_steps}) must be in "
            f"[1, {available_steps}] (steps_per_epoch={steps_per_epoch} * "
            f"total_train_epochs={config.total_train_epochs})"
        )
    if config.num_critic_only_steps > config.total_train_steps:
        raise ValueError(
            f"num_critic_only_steps ({config.num_critic_only_steps}) cannot exceed "
            f"total_train_steps ({config.total_train_steps})"
        )

    # Calculate consumed prompt count across epochs.
    if config.train_dataset.drop_last:
        epoch_batches = [bs] * steps_per_epoch
    else:
        epoch_batches = [
            min(bs, train_items - start) for start in range(0, train_items, bs)
        ]
    consumed_prompts = 0
    rem = int(config.total_train_steps)
    for _ in range(int(config.total_train_epochs)):
        for bsz in epoch_batches:
            if rem <= 0:
                break
            consumed_prompts += bsz
            rem -= 1
        if rem <= 0:
            break
    effective_eps = consumed_prompts * int(config.gconfig.n_samples)
    if config.effective_episodes is None:
        config.effective_episodes = effective_eps
    elif int(config.effective_episodes) != effective_eps:
        raise ValueError(
            f"Configured effective_episodes={config.effective_episodes} != "
            f"actual scheduled episodes={effective_eps}"
        )
    return {
        "train_items": train_items,
        "steps_per_epoch": steps_per_epoch,
        "available_steps": available_steps,
        "total_train_steps": int(config.total_train_steps),
        "effective_episodes": effective_eps,
        "effective_epochs_equivalent": round(effective_eps / max(train_items, 1), 4),
    }


def colbench_config_summary(
    config: ColBenchPPOConfig,
    schedule: dict[str, Any],
    eval_items: int,
    sources: dict[str, str],
) -> dict[str, Any]:
    """Compact human-readable verification summary for ``--check-config``."""
    pool = normalize_user_pool(config.econfig.user_pool)
    return {
        "trial_name": config.trial_name,
        "seed": config.seed,
        "algorithm": config.algorithm,
        **(
            {
                "gigpo_step_gamma": STEP_GAMMA,
                "gigpo_step_weight": 1.0,
                "gigpo_mode": "mean_std_norm",
                "gigpo_grouping": "exact_observation",
            }
            if config.algorithm == "gigpo"
            else {}
        ),
        "experiment_mode": config.experiment_mode,
        "actor_path": config.actor.path,
        "critic_path": config.critic.path if config.critic else None,
        "reward_mode": config.econfig.reward_mode,
        "require_answer_format": config.econfig.require_answer_format,
        "prompt_format": config.econfig.prompt_format,
        "context_window_tokens": config.econfig.context_window_tokens,
        "max_completion_tokens": config.econfig.max_completion_tokens,
        "max_dialogue_rounds": config.econfig.max_steps,
        "train_tasks": schedule["train_items"],
        "eval_tasks": eval_items,
        "dataset_sources": sources,
        "train_batch_episodes": config.train_batch_episodes,
        "train_batch_prompts": config.train_dataset.batch_size,
        "n_samples": config.gconfig.n_samples,
        "user_sampling": config.econfig.user_sampling,
        "steps_per_epoch": schedule["steps_per_epoch"],
        "total_train_epochs": config.total_train_epochs,
        "total_train_steps": schedule["total_train_steps"],
        "num_critic_only_steps": config.num_critic_only_steps,
        "critic_updates_before_actor": config.critic_updates_before_actor,
        "effective_episodes": schedule["effective_episodes"],
        "effective_epochs_equivalent": schedule["effective_epochs_equivalent"],
        "actor_lr": config.actor.optimizer.lr,
        "critic_lr": config.critic.optimizer.lr if config.critic else None,
        "eps_clip": config.actor.eps_clip,
        "eps_clip_higher": config.actor.eps_clip_higher,
        "gae_lambda": config.actor.gae_lambda,
        "gae_lambda_kwargs": dict(config.actor.gae_lambda_kwargs or {}),
        "critic_gae_lambda": config.actor.critic_gae_lambda,
        "critic_head_bias_init": config.critic_head_bias_init,
        "reward_norm_mean_level": (
            config.actor.reward_norm.mean_level if config.actor.reward_norm else None
        ),
        "reward_norm_std_level": (
            config.actor.reward_norm.std_level if config.actor.reward_norm else None
        ),
        "reward_norm_group_size": (
            config.actor.reward_norm.group_size if config.actor.reward_norm else None
        ),
        "adv_norm_center": bool(
            config.actor.center_advantages
            and config.actor.adv_norm
            and config.actor.adv_norm.mean_level is not None
        ),
        "adv_norm_mean_level": (
            config.actor.adv_norm.mean_level if config.actor.adv_norm else None
        ),
        "adv_norm_std_level": (
            config.actor.adv_norm.std_level if config.actor.adv_norm else None
        ),
        "user_adv_norm": bool(getattr(config.actor, "user_adv_norm", False)),
        "critic_user_memory": config.critic_user_memory,
        "critic_user_scenario": config.critic_user_scenario,
        "user_loss_agg_mode": config.user_loss_agg_mode,
        "user_seq_min_tokens": config.user_seq_min_tokens,
        "user_turn_min_tokens": config.user_turn_min_tokens,
        "user_ema_len_clip_min": config.user_ema_len_clip_min,
        "user_ema_len_clip_max": config.user_ema_len_clip_max,
        "user_memory_init_path": config.user_memory_init_path,
        "vapo_memory_init": config.vapo_memory_init,
        "vapo_warmup_input": config.vapo_warmup_input,
        "vapo_shuffle_warmup_memory": config.vapo_shuffle_warmup_memory,
        "align_user_adv_mean": config.actor.align_user_adv_mean,
        "user_pool": [
            {"name": u.name, "llm": u.user_llm, "url": u.user_llm_base_url}
            for u in pool
        ]
        if pool
        else [
            {
                "name": "single_user",
                "llm": config.econfig.user_llm,
                "url": config.econfig.user_llm_base_url,
            }
        ],
        "areal_gpus": config.cluster.n_gpus_per_node,
        "rollout_backend": config.rollout.backend,
        "actor_backend": config.actor.backend,
        "critic_backend": config.critic.backend if config.critic else None,
        "enable_offload": bool(config.enable_offload),
        "critic_offload": bool(config.critic.offload) if config.critic else None,
        "actor_worker_env_vars": dict(config.actor.scheduling_spec[0].env_vars),
        "critic_worker_env_vars": (
            dict(config.critic.scheduling_spec[0].env_vars) if config.critic else None
        ),
        "actor_max_tokens_per_mb": config.actor.mb_spec.max_tokens_per_mb,
        "sglang_mem_fraction_static": config.sglang.mem_fraction_static,
        "radix_cache_enabled": not config.sglang.disable_radix_cache,
        "saver_freq_steps": config.saver.freq_steps,
        "evaluator_freq_steps": config.evaluator.freq_steps,
        "online_eval_enabled": config.online_eval_enabled,
        "online_eval_mode": (
            f"gpu0_async_3user ({config.async_eval_policy_url}, conc={config.async_eval_concurrency})"
            if config.online_eval_enabled and config.async_eval_policy_url
            else ("gpu1_sync" if config.online_eval_enabled else "disabled")
        ),
    }


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
    raw_args = sys.argv[1:] if argv is None else list(argv)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--check-config", action="store_true")
    options, config_args = parser.parse_known_args(raw_args)

    config, _ = load_expr_config(config_args, ColBenchPPOConfig)
    validate_colbench_recipe(config)

    train_dataset, valid_dataset, sources = build_colbench_datasets(
        config,
        allow_placeholder=options.check_config,
    )
    schedule = bind_schedule_and_episodes(config, len(train_dataset))
    ColBenchPPOTrainer.validate_config(config)

    summary = colbench_config_summary(
        config,
        schedule,
        len(valid_dataset) if valid_dataset is not None else 0,
        sources,
    )
    if options.check_config:
        logger.info("ColBench PPO resolved summary:\n%s", OmegaConf.to_yaml(summary))
        return

    resolve_actor_and_critic_snapshots(config)
    econfig_dict = dataclasses.asdict(config.econfig)

    from areal.utils.stats_logger import StatsLogger

    log_path = StatsLogger.get_log_path(
        experiment_name=config.experiment_name,
        trial_name=config.trial_name,
        fileroot=config.cluster.fileroot,
    )
    workflow_kwargs: dict[str, Any] = {
        "econfig": econfig_dict,
        "gconfig": dataclasses.asdict(config.gconfig),
        "tokenizer_path": config.tokenizer_path,
        "evaluation": False,
        "gigpo": config.algorithm == "gigpo",
        "critic_user_scenario": config.critic_user_scenario,
        "dump_dir": str(Path(log_path) / "colbench-trajectories" / "rollout"),
    }

    eval_econfig = dict(econfig_dict)
    eval_econfig["user_pool"] = []
    eval_workflow_kwargs: dict[str, Any] | None = (
        {
            "econfig": eval_econfig,
            "gconfig": dataclasses.asdict(config.eval_gconfig),
            "tokenizer_path": config.tokenizer_path,
            "evaluation": True,
            "critic_user_scenario": False,
            "dump_dir": None,
        }
        if config.online_eval_enabled and valid_dataset is not None
        else None
    )
    eval_wf = (
        "examples.colbench.workflow.ColBenchRolloutWorkflow"
        if eval_workflow_kwargs is not None
        else None
    )

    with ColBenchPPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        from areal.utils.runtime_audit import write_runtime_audit

        write_runtime_audit(
            "colbench-controller-initialized",
            {
                "summary": summary,
                "resolved_actor_path": config.actor.path,
                "resolved_critic_path": (
                    config.critic.path if config.critic is not None else None
                ),
                "recovered": trainer.recover_info is not None,
            },
        )
        trainer.train(
            workflow="examples.colbench.workflow.ColBenchRolloutWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow=eval_wf,
            eval_workflow_kwargs=eval_workflow_kwargs,
        )


if __name__ == "__main__":
    main()
