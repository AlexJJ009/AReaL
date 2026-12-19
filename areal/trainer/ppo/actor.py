# SPDX-License-Identifier: Apache-2.0

import functools
import gc
import math
from typing import Any

import torch
import torch.distributed as dist

from areal.api import TrainEngine
from areal.api.cli_args import MicroBatchSpec, PPOActorConfig, RejectionSamplingConfig
from areal.infra import TrainController
from areal.infra.rpc.serialization import serialize_value
from areal.trainer.ppo.critic_input import actor_input
from areal.trainer.ppo.dis import DirectDISLoss
from areal.trainer.ppo.gae import (
    _build_gae_lambda_context,
    _compute_token_level_gae,
    _compute_turn_level_gae,
)
from areal.trainer.ppo.lambda_fn import resolve_gae_lambda_fn
from areal.trainer.ppo.stats import infer_token_denominator, training_sequence_mask
from areal.trainer.ppo.trajectory import (
    action_token_rewards,
    action_trajectory_metadata,
)
from areal.trainer.ppo.update import summarize_updates
from areal.trainer.ppo.user_boundary import user_boundary_mask
from areal.utils import logging, stats_tracker
from areal.utils.constants import (
    PROX_APPROX_METHOD_LINEAR,
    PROX_APPROX_METHOD_LOGLINEAR,
    PROX_APPROX_METHOD_ROLLOUT,
    PROX_APPROX_METHODS_ALL,
    PROX_LOGP_METHOD_LOGLINEAR,
    PROX_LOGP_METHOD_METRICS,
    PROX_LOGP_METHOD_RECOMPUTE,
    ProxLogpMethod,
)
from areal.utils.data import (
    KLEstimator,
    Normalization,
    TrajBatchMeta,
    batched_call,
    split_padded_tensor_dict_into_mb_list,
)
from areal.utils.functional import (
    cispo_loss_fn,
    loss_reduction_weight,
    ppo_actor_loss_fn,
    reward_overlong_penalty,
    sapo_loss_fn,
)
from areal.utils.perf_tracer import trace_perf
from areal.v2.training_service.controller.controller import (
    GatewayTrainController,
)

logger = logging.getLogger("PPOActor")


def _infer_prompt_lens(
    attention_mask: torch.Tensor, loss_mask: torch.Tensor
) -> torch.Tensor:
    """Return the index of the first generated token for each trajectory.

    ``loss_mask`` arrives rolled left by one (see ``_compute_advantages``), so it
    marks the position that *predicts* each generated token. Undo the roll before
    locating the first one, otherwise every prompt length comes out one short.
    """
    loss_mask_long = torch.roll(loss_mask.long(), shifts=1, dims=-1)
    first_gen_idx = loss_mask_long.argmax(dim=-1)
    has_gen = loss_mask_long.any(dim=-1)
    return torch.where(has_gen, first_gen_idx, attention_mask.long().sum(-1))


class PPOActor:
    def __init__(self, config: PPOActorConfig, engine: TrainEngine):
        self.config = config
        self.engine = engine

        self.reward_bias = config.reward_bias
        self.reward_scaling = config.reward_scaling
        self.reward_clip = config.reward_clip

        self.kl_ctl = config.kl_ctl
        self.kl_estimator = KLEstimator(config.kl_estimator)

        self.adv_norm = Normalization(config.adv_norm) if config.adv_norm else None
        self.user_adv_norm = bool(getattr(config, "user_adv_norm", False))
        self.reward_norm = (
            Normalization(config.reward_norm) if config.reward_norm else None
        )

        self.discount = config.discount
        self.gae_lambda = config.gae_lambda
        self.gae_lambda_fn, self._gae_lambda_is_custom = resolve_gae_lambda_fn(
            config.gae_lambda
        )
        self.gae_lambda_kwargs = (
            dict(config.gae_lambda_kwargs) if self._gae_lambda_is_custom else {}
        )
        self.critic_gae_lambda = config.critic_gae_lambda
        self.gae_timestep_unit = config.gae_timestep_unit
        self.mask_no_eos_with_zero = config.mask_no_eos_with_zero

        self.temperature = config.temperature

        self.m2_threshold = config.m2_threshold

        # Log critical GSPO/GRPO configuration for reproducibility
        self._log_configuration()

    def _log_configuration(self):
        """Log PPO configuration including how proximal policy is computed."""
        config = self.config

        logger.info("=" * 70)
        logger.info("PPOActor Configuration")
        logger.info("=" * 70)

        # Log PPO mode and proximal policy computation
        if not config.use_decoupled_loss:
            logger.info("Mode: Standard PPO (on-policy)")
            if config.recompute_logprob:
                logger.info("  old_logp (π_old): RECOMPUTED from current policy")
            else:
                logger.info(
                    "  old_logp (π_old): FROM INFERENCE (cached during rollout)"
                )
        else:
            logger.info("Mode: Decoupled PPO (off-policy)")
            logger.info("  log_p_behave (π_behave): FROM INFERENCE (behavior policy)")

            # Log proximal policy computation method
            method_descriptions = {
                PROX_LOGP_METHOD_RECOMPUTE: "RECOMPUTED via forward pass (standard decoupled PPO)",
                PROX_LOGP_METHOD_LOGLINEAR: "LOG-LINEAR APPROXIMATION (no forward pass)",
                PROX_LOGP_METHOD_METRICS: "RECOMPUTED + APPROXIMATION METRICS (for evaluation)",
            }
            desc = method_descriptions.get(
                config.prox_logp_method, f"UNKNOWN ({config.prox_logp_method})"
            )
            logger.info(f"  Proximal policy (π_prox): {desc}")

            logger.info("  log_p_theta (π_θ): TRAINING FORWARD PASS (current policy)")

            if config.rejection_sampling is not None:
                rs = config.rejection_sampling
                logger.info(
                    f"  Rejection sampling: level={rs.level}, metric={rs.metric}, "
                    f"action={rs.action}, upper={rs.upper}"
                    + (f", lower={rs.lower}" if rs.lower is not None else "")
                    + (f", agg={rs.agg}" if rs.level == "sequence" else "")
                )

        # Log other critical config
        logger.info("=" * 70)
        logger.info("Training Parameters:")
        logger.info(
            f"  importance_sampling_level: {getattr(config, 'importance_sampling_level', 'token')}"
        )
        logger.info(
            f"  adv_norm: {config.adv_norm if config.adv_norm else 'DISABLED (None)'}"
        )
        logger.info(f"  user_adv_norm: {getattr(self, 'user_adv_norm', False)}")
        logger.info(
            f"  reward_norm: {config.reward_norm if config.reward_norm else 'DISABLED (None)'}"
        )
        logger.info(
            f"  loss: {'direct_dis' if config.use_direct_dis_loss else 'ppo_family'}"
        )
        logger.info(f"  gae_lambda: {config.gae_lambda}")
        logger.info(f"  critic_gae_lambda: {config.critic_gae_lambda}")
        logger.info(f"  gae_timestep_unit: {config.gae_timestep_unit}")
        logger.info(f"  eps_clip: {config.eps_clip}")
        logger.info("=" * 70)

    @trace_perf("ppo_actor.compute_logp", category="compute")
    @torch.no_grad()
    def compute_logp(self, data: list[dict[str, Any]]) -> list[torch.Tensor] | None:
        return batched_call(self._compute_logp, data)

    def _compute_logp(self, data: dict[str, Any]) -> torch.Tensor | None:
        self.engine.eval()
        return self.engine.forward(
            input_=actor_input(data),
            aggregate_fn=lambda xs: torch.cat(xs, dim=-1),
        )

    @trace_perf("ppo_actor.compute_advantages", category="compute")
    def compute_advantages(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return batched_call(self._compute_advantages, data, pass_meta=True)

    def _compute_advantages(
        self, data: dict[str, Any], meta: TrajBatchMeta | None = None
    ) -> dict[str, Any]:
        bs = data["input_ids"].shape[0]
        batch_indices = torch.arange(
            bs, device=data["input_ids"].device, dtype=torch.long
        )

        # Reward Penalty on length
        if self.config.overlong_reward_penalty:
            overlong_tokens = self.config.overlong_tokens
            overlong_penalty_factor = self.config.overlong_penalty_factor

            assert overlong_tokens is not None
            assert overlong_penalty_factor is not None
            data = reward_overlong_penalty(
                data,
                overlong_tokens=overlong_tokens,
                overlong_penalty_factor=overlong_penalty_factor,
                max_response_length=self.config.max_new_tokens,
            )

        # Reward Scaling
        reward_score = data["rewards"]
        reward_score = (reward_score + self.reward_bias) * self.reward_scaling
        reward_score = torch.clip(
            reward_score, max=self.reward_clip, min=-self.reward_clip
        )
        # Use actual trajectory group sizes when available so group-level
        # normalization handles failed/filtered rollout samples without slicing
        # across prompts. Direct calls without batched metadata keep the legacy
        # fixed-group-size behavior.
        group_sizes = meta.traj_group_sizes if meta is not None else None
        real = training_sequence_mask(data)
        if self.reward_norm:
            reward_score = self.reward_norm(
                reward_score,
                real if "is_padding" in data else None,
                group_sizes=group_sizes,
            )
        reward_score = torch.where(real, reward_score, 0.0)

        loss_mask = data["loss_mask"].float()
        loss_mask = torch.roll(loss_mask, shifts=-1, dims=-1)
        explicit_episode = "terminated" in data or "truncated" in data
        if explicit_episode:
            terminated, episode_lengths, last_action = action_trajectory_metadata(
                data, loss_mask
            )

        # Align structural turn IDs to the same next-token prediction
        # convention used by loss_mask and log probabilities.
        turn_ids = data.get("turn_ids")
        if turn_ids is not None:
            turn_ids = torch.roll(turn_ids, shifts=-1, dims=-1)
            turn_ids[:, -1] = -1
        elif self.gae_timestep_unit == "turn":
            raise ValueError(
                "actor.gae_timestep_unit='turn' requires rollout data to "
                "include 'turn_ids'."
            )
        # Apply the mask to log probabilities.
        if not self.config.use_decoupled_loss and self.config.recompute_logprob:
            # Overwrite logprobs produced by the inference engine
            prox_logp_value = data["prox_logp"]
            if prox_logp_value is None:
                raise ValueError(
                    "prox_logp is None but recompute_logprob=True. "
                    "This indicates compute_logp() was skipped incorrectly."
                )
            old_logp = data["logprobs"] = prox_logp_value
        else:
            old_logp = torch.roll(data["logprobs"], shifts=-1, dims=-1)
            if not self.config.use_decoupled_loss:
                # prox logp not available, use inferenced logp
                data["prox_logp"] = old_logp
        ref_logp = data.get("ref_logp")
        if ref_logp is None:
            ref_logp = torch.zeros_like(old_logp)
        ref_logp *= loss_mask
        old_logp *= loss_mask

        # Compute KL-regularized rewards.
        attn_mask = data["attention_mask"]
        seqlens = attn_mask.sum(-1).long()
        seq_no_eos_mask = seqlens == attn_mask.shape[1]
        if explicit_episode:
            seq_no_eos_mask = ~terminated
        rewards = -self.kl_ctl * self.kl_estimator(old_logp, ref_logp)
        kl_rewards = rewards.clone()
        # KL rewards at the next token after eos is zero.
        rewards[batch_indices, seqlens - 1] = 0
        gae_kl_rewards = rewards.clone()
        indices = torch.clip(seqlens - 2, min=0)
        if explicit_episode:
            indices = last_action
        gae_outcome_rewards = torch.zeros_like(rewards)
        if self.mask_no_eos_with_zero:
            gae_outcome_rewards[batch_indices, indices] = torch.where(
                seq_no_eos_mask, 0, reward_score
            )
        else:
            gae_outcome_rewards[batch_indices, indices] = reward_score
        if explicit_episode:
            gae_outcome_rewards += action_token_rewards(data, loss_mask)

        # Turn-level GAE treats each generated turn as a macro timestep. Keep
        # token KL as a local actor penalty rather than broadcasting a turn's
        # summed KL into every token and into critic targets.
        if self.gae_timestep_unit == "turn":
            rewards = gae_outcome_rewards
        else:
            rewards = gae_kl_rewards + gae_outcome_rewards

        # Compute GAE.
        if "values" not in data:
            values = torch.zeros_like(rewards)
        else:
            values = data["values"]
        bootstrap_values = None
        if explicit_episode:
            final_values = values.gather(1, (episode_lengths - 1).unsqueeze(1)).squeeze(
                1
            )
            bootstrap_mask = data.get("bootstrap_mask", ~terminated)
            if (
                not isinstance(bootstrap_mask, torch.Tensor)
                or bootstrap_mask.dtype != torch.bool
                or bootstrap_mask.shape != (bs,)
                or bootstrap_mask.device != values.device
            ):
                raise ValueError(
                    "bootstrap_mask must be a bool tensor of shape (batch_size,) on the values device"
                )
            torch._assert_async(
                torch.all(~bootstrap_mask | ~terminated),
                "bootstrap_mask may only enable continuation for truncated episodes",
            )
            bootstrap_values = torch.where(bootstrap_mask, final_values, 0.0).detach()
        if self._gae_lambda_is_custom:
            gae_lambda = self._compute_gae_lambda(
                loss_mask, turn_ids, real if "is_padding" in data else None
            )
        else:
            gae_lambda = float(self.gae_lambda)
            if not math.isfinite(gae_lambda):
                raise ValueError(f"Static gae_lambda must be finite, got {gae_lambda}")
        boundary_kwargs = {}
        u_mask = None
        if (
            any(
                key in data
                for key in (
                    "user_boundary_flags",
                    "user_td_beta_flagged",
                    "user_boundary_detector_ids",
                )
            )
            and "user_boundary_types" not in data
        ):
            raise ValueError("Flagged user boundaries require user_boundary_types")
        if "user_boundary_types" in data:
            if (
                self.gae_timestep_unit != "token"
                or self.discount != 1.0
                or self.config.critic_gae_lambda != 1.0
                or self.kl_ctl != 0
                or "values" not in data
            ):
                raise ValueError(
                    "User TD splitting requires token GAE, gamma=1, critic lambda=1, "
                    "zero KL and full critic values"
                )
            if "token_rewards" in data:
                torch._assert_async(
                    torch.all(data["token_rewards"] == 0),
                    "User TD splitting requires outcome-only rewards",
                )
            if bootstrap_values is not None:
                torch._assert_async(
                    torch.all(~bootstrap_mask),
                    "User TD splitting requires tau2 bootstrap_mask=False",
                )
            u_mask = user_boundary_mask(data, loss_mask)
            boundary_kwargs = dict(
                user_boundary_types=data["user_boundary_types"],
            )
            for key in ("user_td_beta", "user_boundary_flags", "user_td_beta_flagged"):
                if key in data:
                    boundary_kwargs[key] = data[key]
        if "gigpo_advantages" in data and not getattr(self.config, "gigpo", False):
            raise ValueError("GiGPO advantages require a GiGPO actor")
        if getattr(self.config, "gigpo", False):
            # The controller already normalized and combined both GiGPO terms
            # using the whole prompt group, before data-parallel dispatch.
            joint = data.pop("gigpo_advantages", None)
            if joint is None or joint.shape != loss_mask.shape or turn_ids is None:
                raise ValueError("GiGPO requires token-aligned advantages and turn_ids")
            if "values" in data or self.kl_ctl or self.reward_norm or self.adv_norm:
                raise ValueError(
                    "GiGPO requires no critic, KL or additional normalization"
                )
            advantages = joint.roll(-1, -1).masked_fill(
                ~loss_mask.bool() | ~real[:, None], 0
            )
            returns = advantages
        elif self.gae_timestep_unit == "turn":
            assert turn_ids is not None
            advantages, returns = _compute_turn_level_gae(
                rewards=rewards,
                values=values,
                loss_mask=loss_mask,
                turn_ids=turn_ids,
                seq_no_eos_mask=seq_no_eos_mask,
                discount=self.discount,
                gae_lambda=gae_lambda,
                bootstrap_values=bootstrap_values,
            )
            advantages = advantages + gae_kl_rewards
        else:
            advantages, returns = _compute_token_level_gae(
                rewards=rewards,
                values=values,
                loss_mask=loss_mask,
                seq_no_eos_mask=seq_no_eos_mask,
                discount=self.discount,
                gae_lambda=gae_lambda,
                bootstrap_values=bootstrap_values,
                **boundary_kwargs,
            )
        # Critic targets have their own trace decay. Never derive them from
        # normalized policy advantages or a later actor-only transformation.
        if self.config.critic_gae_lambda is not None:
            critic_kwargs = dict(
                rewards=rewards.detach(),
                values=values.detach(),
                loss_mask=loss_mask,
                seq_no_eos_mask=seq_no_eos_mask,
                discount=self.discount,
                gae_lambda=self.config.critic_gae_lambda,
                bootstrap_values=bootstrap_values,
            )
            if self.gae_timestep_unit == "turn":
                _, returns = _compute_turn_level_gae(**critic_kwargs, turn_ids=turn_ids)
            else:
                _, returns = _compute_token_level_gae(**critic_kwargs)
        if u_mask is not None:
            # U is not an action timestep. Copy the existing lambda-critic=1
            # outcome target at b-1; never use the carried inactive returns[b].
            returns = torch.where(u_mask, returns.roll(1, -1), returns)
            data["critic_loss_mask"] = loss_mask.bool() | u_mask
        data["returns"] = returns.detach()

        # Optionally perform advantage normalization.
        if getattr(self, "user_adv_norm", False):
            advantages = self._normalize_advantages_per_user(
                advantages, loss_mask, data, real
            )
        elif self.adv_norm is not None:
            # Use the same actual trajectory group sizes as reward normalization;
            # ignored when adv_norm is batch-level.
            advantages = self.adv_norm(
                advantages,
                loss_mask,
                group_sizes=group_sizes,
                center=getattr(self.config, "center_advantages", True),
            )
            if getattr(self.config, "align_user_adv_mean", False):
                advantages = self._align_user_adv_mean(
                    advantages, loss_mask, data, real
                )

        # Reliability is an actor-only multiplier, after advantage whitening.
        # Returns and critic eligibility above must never depend on it.
        if "user_reliability_weight" in data:
            weight = data["user_reliability_weight"]
            if weight.shape != advantages.shape or not torch.is_floating_point(weight):
                raise ValueError(
                    "user_reliability_weight must be token-aligned floating"
                )
            torch._assert_async(
                torch.all(torch.isfinite(weight) & (weight >= 0)),
                "user_reliability_weight must be finite and non-negative",
            )
            advantages = advantages * weight

        # User-aware loss aggregation multiplier (Methods 1 / 2 / 3), applied
        # strictly after advantage normalization and only to the actor branch.
        if "user_aware_weight" in data:
            weight = data["user_aware_weight"]
            if weight.shape != advantages.shape or not torch.is_floating_point(weight):
                raise ValueError("user_aware_weight must be token-aligned floating")
            torch._assert_async(
                torch.all(torch.isfinite(weight) & (weight >= 0)),
                "user_aware_weight must be finite and non-negative",
            )
            advantages = advantages * weight

        # Store data in the dict.
        data["advantages"] = advantages.detach()
        data["kl_rewards"] = kl_rewards
        data["tot_rewards"] = gae_kl_rewards + gae_outcome_rewards
        data["loss_mask"] = loss_mask
        # because we have rolled old_logp by -1
        data["logprobs"] = old_logp

        return data

    @torch.no_grad()
    def _align_user_adv_mean(
        self,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
        data: dict[str, Any],
        real: torch.Tensor,
    ) -> torch.Tensor:
        """Shift each ColBench user's scaled action-token mean to the batch mean."""
        uids = data.get("user_id")
        if not isinstance(uids, torch.Tensor) or uids.numel() != advantages.shape[0]:
            raise ValueError("align_user_adv_mean requires one user_id per trajectory")

        active = (loss_mask > 0) & real[:, None]
        counts = active.sum(dim=1, dtype=torch.float64)
        masked = advantages.masked_fill(~active, 0)
        sums = masked.sum(dim=1, dtype=torch.float64)
        uids = uids.reshape(-1).to(device=advantages.device, dtype=torch.long)
        uids = uids.masked_fill(counts == 0, 0)

        # Fixed ColBench IDs let every DP rank (including padding-only ranks)
        # reduce the same six scalars without discovering users on the host.
        stats = sums.new_zeros((3, 2))
        torch._assert_async(
            ((uids >= 0) & (uids < stats.size(0))).all(),
            "align_user_adv_mean requires ColBench user_id in {0, 1, 2}",
        )
        stats.index_add_(0, uids, torch.stack((sums, counts), dim=1))
        if dist.is_initialized():
            dist.all_reduce(stats, group=self.engine.data_parallel_group)

        user_sums, user_counts = stats.unbind(dim=1)
        batch_mean = user_sums.sum() / user_counts.sum().clamp_min(1)
        offsets = user_sums / user_counts.clamp_min(1) - batch_mean
        return torch.where(
            active, advantages - offsets[uids, None].to(advantages.dtype), 0
        )

    @torch.no_grad()
    def _normalize_advantages_per_user(
        self,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
        data: dict[str, Any],
        real: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize active-token advantages independently within each user's global sub-batch.

        Aggregates float64 token counts, sums, and centered sums of squares per ``user_id``
        across ``engine.data_parallel_group`` when distributed is active, excluding padding
        trajectories (``~real``) and inactive tokens (``loss_mask <= 0``).
        """
        tok_uids = _expand_token_user_ids(data, loss_mask)
        if tok_uids is None:
            raise ValueError(
                "actor.user_adv_norm=True requires rollout data to include a valid 'user_id' tensor."
            )

        adv_norm = getattr(self, "adv_norm", None)
        unbiased = adv_norm.std_unbiased if adv_norm is not None else True
        std_enabled = adv_norm.std_level is not None if adv_norm is not None else True
        eps = (adv_norm.eps if adv_norm is not None else 1e-8) if std_enabled else 0.0

        real_2d = real.unsqueeze(1).expand_as(loss_mask)
        zero_f64 = torch.zeros((), dtype=torch.float64, device=loss_mask.device)
        active_mask_f64 = torch.where(real_2d, loss_mask.to(torch.float64), zero_f64)
        active_bool = active_mask_f64 > 0.0

        if active_bool.any():
            min_uid = int(tok_uids[active_bool].min().item())
            if min_uid < 0:
                raise ValueError(
                    f"actor.user_adv_norm=True requires non-negative user_id on active tokens, got {min_uid}"
                )
            local_max_uid = int(tok_uids[active_bool].max().item())
        else:
            local_max_uid = -1

        engine = getattr(self, "engine", None)
        dp_group = (
            getattr(engine, "data_parallel_group", None) if engine is not None else None
        )
        if not isinstance(dp_group, dist.ProcessGroup):
            dp_group = getattr(engine, "dp_group", None) if engine is not None else None
            if not isinstance(dp_group, dist.ProcessGroup):
                dp_group = None
        use_dist = dist.is_initialized()

        max_uid_t = torch.tensor(
            local_max_uid, dtype=torch.int64, device=advantages.device
        )
        if use_dist:
            dist.all_reduce(max_uid_t, op=dist.ReduceOp.MAX, group=dp_group)
        global_max_uid = int(max_uid_t.item())
        if global_max_uid < 0:
            return (advantages.to(torch.float64) * active_mask_f64).float()

        num_buckets = global_max_uid + 1
        x_f64 = advantages.to(torch.float64)
        flat_uids = tok_uids[active_bool].long()
        flat_vals = x_f64[active_bool]
        flat_weights = active_mask_f64[active_bool]

        stats1 = torch.zeros(
            (num_buckets, 2), dtype=torch.float64, device=advantages.device
        )
        if flat_uids.numel() > 0:
            stats1[:, 0].scatter_add_(0, flat_uids, flat_weights)
            stats1[:, 1].scatter_add_(0, flat_uids, flat_weights * flat_vals)
        if use_dist:
            dist.all_reduce(stats1, op=dist.ReduceOp.SUM, group=dp_group)

        counts = stats1[:, 0]
        means = torch.where(
            counts > 0.0,
            stats1[:, 1] / torch.clamp(counts, min=1.0),
            torch.zeros_like(counts),
        )

        if std_enabled:
            sum_sq = torch.zeros(
                num_buckets, dtype=torch.float64, device=advantages.device
            )
            if flat_uids.numel() > 0:
                centered_flat = flat_vals - means[flat_uids]
                sum_sq.scatter_add_(
                    0, flat_uids, flat_weights * (centered_flat * centered_flat)
                )
            if use_dist:
                dist.all_reduce(sum_sq, op=dist.ReduceOp.SUM, group=dp_group)
            if unbiased:
                stds = torch.where(
                    counts > 1.0,
                    torch.sqrt(sum_sq / torch.clamp(counts - 1.0, min=1.0)),
                    torch.ones_like(sum_sq),
                )
            else:
                stds = torch.where(
                    counts > 0.0,
                    torch.sqrt(sum_sq / torch.clamp(counts, min=1.0)),
                    torch.ones_like(sum_sq),
                )
        else:
            stds = torch.ones_like(counts)

        safe_uids = torch.where(active_bool, tok_uids.long(), 0)
        centered = (x_f64 - means[safe_uids]) * active_mask_f64
        return (centered / (stds[safe_uids] + eps)).float()

    def _compute_gae_lambda(
        self,
        loss_mask: torch.Tensor,
        turn_ids: torch.Tensor | None,
        real: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Resolve one lambda value per local trajectory without changing masks."""
        context = _build_gae_lambda_context(
            loss_mask,
            turn_ids,
            gae_timestep_unit=self.gae_timestep_unit,
        )
        if real is not None:
            # Custom lambda functions see only real trajectories, retaining
            # their nonempty-action validation (notably SAO's 1/L rule).
            context = {key: value[real] for key, value in context.items()}
        gae_lambda = self.gae_lambda_fn(context, **self.gae_lambda_kwargs)
        if not isinstance(gae_lambda, torch.Tensor):
            raise TypeError(
                "gae_lambda function must return a torch.Tensor with shape "
                f"[{loss_mask.shape[0]}], got {type(gae_lambda).__name__}"
            )
        expected_shape = context["timestep_lengths"].shape
        if gae_lambda.shape != expected_shape:
            raise ValueError(
                "gae_lambda function must return one value per local trajectory: "
                f"expected shape {expected_shape}, got {gae_lambda.shape}"
            )
        if gae_lambda.device != loss_mask.device:
            raise ValueError(
                "gae_lambda output and loss_mask must be on the same device, got "
                f"{gae_lambda.device} and {loss_mask.device}"
            )
        if not torch.is_floating_point(gae_lambda):
            raise TypeError(
                "gae_lambda function must return a floating-point tensor, got "
                f"{gae_lambda.dtype}"
            )
        torch._assert_async(
            torch.all(torch.isfinite(gae_lambda)),
            "gae_lambda function returned a non-finite value",
        )
        gae_lambda = gae_lambda.detach().float()
        if real is not None:
            full_lambda = loss_mask.new_zeros(loss_mask.shape[0])
            full_lambda[real] = gae_lambda
            return full_lambda
        return gae_lambda

    @trace_perf("ppo_actor.ppo_update", category="compute")
    @stats_tracker.scope_func_wrapper("ppo_actor")
    def ppo_update(
        self,
        data: list[dict[str, Any]],
        *,
        compute_user_grad_cosine: bool = False,
    ) -> dict[str, float]:
        if compute_user_grad_cosine:
            return batched_call(
                functools.partial(self._ppo_update, compute_user_grad_cosine=True),
                data,
                unpack=False,
            )
        return batched_call(self._ppo_update, data, unpack=False)

    def _compute_user_grad_cosine(
        self,
        data: dict[str, Any],
        *,
        current_version: int | None,
    ) -> dict[str, float]:
        """Measure exact pairwise full-parameter gradient cosine similarity across users.

        Runs one masked forward-backward pass per user on the current batch without
        calling optimizer_step(), offloading each user's local sharded gradient vector
        to CPU immediately so GPU VRAM overhead is zero. Every DP rank runs the exact
        same ordered user list to prevent FSDP collective mismatches.
        """
        engine = self.engine
        if not (
            hasattr(engine, "forward_backward_batch")
            and hasattr(engine, "optimizer_zero_grad")
            and hasattr(engine, "_prepare_mb_list")
            and hasattr(engine, "_compute_logprobs_and_loss")
            and hasattr(engine, "model")
        ):
            return {}
        if "user_id" not in data:
            return {}

        import copy

        from areal.engine.fsdp_engine import FSDPTrainContext
        from areal.engine.fsdp_utils.grad import (
            get_main_grads_for_grad_norm,
            to_local_if_dtensor,
        )

        real = training_sequence_mask(data)
        local_uids = sorted(
            {int(x) for x in data["user_id"].reshape(-1)[real].tolist()}
        )
        dp_group = getattr(engine, "dp_group", None)
        if dist.is_initialized() and dp_group is not None:
            gathered: list[list[int]] = [None] * dist.get_world_size(dp_group)  # type: ignore[list-item]
            dist.all_gather_object(gathered, local_uids, group=dp_group)
            all_uids = sorted({u for sub in gathered for u in sub})
        else:
            all_uids = local_uids

        if len(all_uids) < 2:
            return {}

        # Expand per-sequence [B] user_id to token-level [B, S] so microbatch
        # splitting and sequence packing preserve exact token->user alignment.
        # "user_id" is already in NON_MODEL_FORWARD_METADATA_KEYS and dropped
        # before model forward.
        probe_data = dict(data)
        lm_2d = data.get("loss_mask")
        raw_uids_in = data["user_id"]
        if (
            torch.is_tensor(lm_2d)
            and lm_2d.ndim == 2
            and torch.is_tensor(raw_uids_in)
            and raw_uids_in.numel() == lm_2d.shape[0]
        ):
            probe_data["user_id"] = (
                raw_uids_in.reshape(lm_2d.shape[0], 1)
                .expand(lm_2d.shape[0], lm_2d.shape[1])
                .contiguous()
            )
        mb_list = engine._prepare_mb_list(probe_data).to(engine.device)
        loss_weight_fn = lambda x: loss_reduction_weight(  # noqa: E731
            x["loss_mask"],
            self.config.loss_reduction,
            x.get("cu_seqlens"),
        )

        def _probe_loss_fn(logprobs, entropy, input_data, **_kw):
            del entropy
            old_lp = input_data["logprobs"]
            adv = input_data["advantages"]
            lm = input_data["loss_mask"].bool()
            prox_lp = _resolve_proximal_logp(
                prox_logp_gt=(
                    logprobs.detach()
                    if ProxLogpMethod(self.config.prox_logp_method)
                    == ProxLogpMethod.REUSE_TRAIN_LOGP
                    else input_data.get("prox_logp")
                ),
                prox_logp_method=self.config.prox_logp_method,
                old_logp=old_lp,
                logprobs=logprobs.detach(),
                versions=input_data.get("versions"),
                current_version=current_version,
            )
            loss, _ = ppo_actor_loss_fn(
                logprobs=logprobs,
                old_logprobs=old_lp,
                advantages=adv,
                eps_clip=self.config.eps_clip,
                eps_clip_higher=self.config.eps_clip_higher,
                loss_mask=lm,
                c_clip=self.config.c_clip,
                proximal_logprobs=prox_lp,
                rejection_sampling=self.config.rejection_sampling,
                importance_sampling_level=self.config.importance_sampling_level,
                cu_seqlens=input_data.get("cu_seqlens"),
                loss_reduction=self.config.loss_reduction,
            )
            return loss

        world_mesh = getattr(engine, "world_mesh", None)
        tp_rank = 0
        tp_group = None
        fsdp_group = dp_group
        if world_mesh is not None:
            if "tp" in world_mesh.mesh_dim_names:
                tp_group = world_mesh["tp"].get_group()
                tp_rank = dist.get_rank(tp_group)
            if "dp_sp" in world_mesh.mesh_dim_names:
                fsdp_group = world_mesh["dp_sp"].get_group()

        user_vecs: dict[int, torch.Tensor] = {}
        dp_mult = float(getattr(getattr(engine, "parallel_helper", None), "dp_size", 1))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            for uid in all_uids:
                masked_mbs = []
                for mb in mb_list.mbs:
                    mb_copy = dict(mb)
                    lm = mb["loss_mask"].bool()
                    tok_uids = _expand_token_user_ids(mb, lm)
                    if tok_uids is None:
                        mb_copy["loss_mask"] = torch.zeros_like(lm)
                    else:
                        mb_copy["loss_mask"] = lm & (tok_uids == uid)
                    masked_mbs.append(mb_copy)
                u_mb_list = copy.copy(mb_list)
                u_mb_list.mbs = masked_mbs

                total_w = sum(
                    (
                        loss_weight_fn(m).to(dtype=torch.float32, device=engine.device)
                        for m in u_mb_list.mbs
                    ),
                    torch.zeros((), dtype=torch.float32, device=engine.device),
                )
                if dist.is_initialized() and dp_group is not None:
                    dist.all_reduce(total_w, group=dp_group)
                if float(total_w.item()) <= 0.0:
                    continue

                engine.optimizer_zero_grad()

                def _process_output(
                    logits: torch.Tensor,
                    ctx_dict: dict[str, Any],
                    _tw: torch.Tensor = total_w,
                ) -> torch.Tensor:
                    ctx = FSDPTrainContext(**ctx_dict)
                    return engine._compute_logprobs_and_loss(
                        logits,
                        ctx,
                        _probe_loss_fn,
                        loss_weight_fn,
                        _tw,
                        loss_multiplier=dp_mult,
                    )

                engine.forward_backward_batch(
                    u_mb_list, _process_output, forward_only=False
                )
                grads = get_main_grads_for_grad_norm(
                    list(engine.model.parameters()), tp_rank
                )
                if grads:
                    local_grads = [
                        to_local_if_dtensor(g).detach().reshape(-1) for g in grads
                    ]
                    total_numel = sum(g.numel() for g in local_grads)
                    buf = torch.empty(total_numel, dtype=torch.bfloat16, device="cpu")
                    offset = 0
                    for g_flat in local_grads:
                        n_elem = g_flat.numel()
                        if n_elem > 0:
                            buf[offset : offset + n_elem].copy_(
                                g_flat.to(dtype=torch.bfloat16)
                            )
                            offset += n_elem
                    del local_grads
                    user_vecs[uid] = buf
                del grads
                engine.optimizer_zero_grad()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            engine.optimizer_zero_grad()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        present = sorted(user_vecs.keys())
        if len(present) < 2:
            user_vecs.clear()
            return {}
        pairs = [
            (present[i], present[j])
            for i in range(len(present))
            for j in range(i, len(present))
        ]
        pairs_idx = [
            (i, j) for i in range(len(present)) for j in range(i, len(present))
        ]
        local_dots = [0.0 for _ in pairs]
        total_len = user_vecs[present[0]].numel()
        chunk_size = 16_777_216
        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            chunks = [user_vecs[u][start:end].to(torch.float64) for u in present]
            for pidx, (i, j) in enumerate(pairs_idx):
                local_dots[pidx] += float(torch.dot(chunks[i], chunks[j]).item())
            del chunks
        user_vecs.clear()
        gc.collect()
        dot_t = torch.tensor(local_dots, dtype=torch.float64, device=engine.device)
        if dist.is_initialized():
            if fsdp_group is not None:
                dist.all_reduce(dot_t, op=dist.ReduceOp.SUM, group=fsdp_group)
            if tp_group is not None and dist.get_world_size(tp_group) > 1:
                dist.all_reduce(dot_t, op=dist.ReduceOp.SUM, group=tp_group)

        dot_map = {pair: float(dot_t[idx].item()) for idx, pair in enumerate(pairs)}
        out: dict[str, float] = {}
        norms: dict[int, float] = {}
        for u in present:
            n = math.sqrt(max(dot_map[(u, u)], 0.0))
            norms[u] = n
            out[f"grad_norm/u{u}"] = n
        for i, a in enumerate(present):
            for b in present[i + 1 :]:
                denom = norms[a] * norms[b]
                if denom > 0.0:
                    out[f"grad_cos/u{a}_vs_u{b}"] = max(
                        -1.0, min(1.0, dot_map[(a, b)] / denom)
                    )
        return out

    def _ppo_update(
        self,
        data: dict[str, Any],
        *,
        compute_user_grad_cosine: bool = False,
    ) -> dict[str, float]:
        data = actor_input(data)
        attn_mask = data["attention_mask"]
        loss_mask = data["loss_mask"]
        reward_score = data["rewards"]
        seqlens = attn_mask.sum(-1)
        real = training_sequence_mask(data)

        ########## Logging code starts ##########
        task_reward = (
            data["original_rewards"].float()
            if "original_rewards" in data
            else reward_score.float()
        )
        result_denominators = {
            "correct_n_seqs": (task_reward > 0) & real,
            "incorrect_n_seqs": (task_reward <= 0) & real,
        }
        if self.config.log_agent_stats:
            if "begin_of_trajectory" not in data:
                raise RuntimeError(
                    "'begin_of_trajectory' is expected to log agent statistics"
                )
            if len(self.config.log_agent_stats_keys) == 0:
                raise RuntimeError(
                    "`log_agent_stats_keys` should not be empty when log_agent_stats=True"
                )
            agent_denominator = (data["begin_of_trajectory"] > 0).bool() & real
            result_denominators["agent"] = agent_denominator
        global_denominators = dict(
            n_seqs=real,
            n_tokens=infer_token_denominator(data, loss_mask),
            n_valid_tokens=loss_mask.bool(),
            **result_denominators,
        )
        stats_tracker.denominator(**global_denominators)
        stats_tracker.stat(
            correct_seq_len=seqlens.float(), denominator="correct_n_seqs"
        )
        stats_tracker.stat(
            incorrect_seq_len=seqlens.float(), denominator="incorrect_n_seqs"
        )

        stats = dict(
            advantages=data["advantages"],
            kl_rewards=data["kl_rewards"],
            final_reward=data["tot_rewards"],
        )
        stats_tracker.stat(**stats, denominator="n_valid_tokens")

        if "user_id" in data:
            uids_1d = data["user_id"].reshape(-1).to(loss_mask.device)
            uid_tok = uids_1d.unsqueeze(1).expand_as(loss_mask)
            real_2d = real.unsqueeze(1).expand_as(loss_mask)
            adv_f = data["advantages"].float()
            for u in sorted({int(x) for x in uids_1d[real].tolist()}):
                u_mask = loss_mask.bool() & (uid_tok == u) & real_2d
                denom_name = f"n_valid_tokens_u{u}"
                stats_tracker.denominator(**{denom_name: u_mask})
                stats_tracker.stat(
                    **{
                        f"adv_u{u}": adv_f,
                        f"adv_pos_u{u}": (adv_f > 0).float(),
                        f"adv_neg_u{u}": (adv_f < 0).float(),
                        f"adv_sq_u{u}": adv_f * adv_f,
                    },
                    denominator=denom_name,
                )

        prompt_lens = _infer_prompt_lens(data["attention_mask"], data["loss_mask"])
        seq_stats = dict(
            no_eos_ratios=(
                data["truncated"]
                if "truncated" in data
                else seqlens == attn_mask.shape[-1]
            ).float(),
            task_reward=task_reward,
            prompt_len=prompt_lens.float(),
            seq_len=seqlens.float(),
        )
        if "terminated" in data and "truncated" in data:
            seq_stats["terminated_ratios"] = data["terminated"].float()
            seq_stats["truncated_ratios"] = data["truncated"].float()
        stats_tracker.stat(**seq_stats, denominator="n_seqs")
        scalars = dict(
            mask_no_eos_with_zero=self.config.mask_no_eos_with_zero,
            eps_clip=self.config.eps_clip,
        )
        scalars["explicit_termination"] = int(
            "terminated" in data and "truncated" in data
        )
        if self.config.c_clip is not None:
            scalars["c_clip"] = self.config.c_clip
            scalars["use_dual_clip"] = 1
        else:
            scalars["use_dual_clip"] = 0
        if self.config.rejection_sampling is not None:
            rs = self.config.rejection_sampling
            scalars["rs_upper"] = rs.upper
            if rs.lower is not None:
                scalars["rs_lower"] = rs.lower
        stats_tracker.scalar(**scalars)

        if self.config.log_agent_stats:
            stats_tracker.stat(
                **{k: data[k].float() for k in self.config.log_agent_stats_keys},
                denominator="agent",
            )
        ########## Logging code ends ##########

        # Pop keys that are no longer needed after advantage computation
        # Note: "versions" is kept if needed for approximation/metrics in loss function
        for key in ["rewards", "tot_rewards", "kl_rewards"]:
            data.pop(key, None)
        # NOTE: calling engine.train() is critical to enabling gradient checkpointing
        self.engine.train()
        mb_inputs = split_padded_tensor_dict_into_mb_list(
            data,
            mb_spec=MicroBatchSpec(n_mbs=self.config.ppo_n_minibatches),
        )

        update_stats = []
        with stats_tracker.scope("update"):
            # Get current version for proximal approximation metrics
            current_version = self.engine.get_version()

            if compute_user_grad_cosine and "user_id" in data:
                grad_cos_stats = self._compute_user_grad_cosine(
                    data, current_version=current_version
                )
                if grad_cos_stats:
                    stats_tracker.scalar(**grad_cos_stats)

            for mb in mb_inputs.mbs:
                loss_fn = (
                    DirectDISLoss(
                        self.config.dis_epsilon_low, self.config.dis_epsilon_high
                    )
                    if self.config.use_direct_dis_loss
                    else functools.partial(
                        grpo_loss_fn,
                        eps_clip=self.config.eps_clip,
                        eps_clip_higher=self.config.eps_clip_higher,
                        c_clip=self.config.c_clip,
                        rejection_sampling=self.config.rejection_sampling,
                        m2_threshold=self.m2_threshold,
                        importance_sampling_level=self.config.importance_sampling_level,
                        current_version=current_version,
                        prox_logp_method=self.config.prox_logp_method,
                        use_sapo_loss=self.config.use_sapo_loss,
                        sapo_tau_pos=self.config.sapo_tau_pos,
                        sapo_tau_neg=self.config.sapo_tau_neg,
                        use_cispo_loss=self.config.use_cispo_loss,
                        use_decoupled_loss=self.config.use_decoupled_loss,
                        loss_reduction=self.config.loss_reduction,
                    )
                )
                loss_weight_fn = (
                    (lambda x: x["loss_mask"].count_nonzero())
                    if self.config.use_direct_dis_loss
                    else (
                        lambda x: loss_reduction_weight(
                            x["loss_mask"],
                            self.config.loss_reduction,
                            x.get("cu_seqlens"),
                        )
                    )
                )
                train_stat = self.engine.train_batch(
                    mb,
                    loss_fn=loss_fn,
                    loss_weight_fn=loss_weight_fn,
                )
                stats_tracker.scalar(**train_stat)
                update_stats.append(train_stat)
        return summarize_updates(update_stats)


class PPOActorController(TrainController):
    def compute_logp(self, *args, **kwargs):
        return self._custom_function_call(
            "compute_logp", *args, rpc_meta={"broadcast": True}, **kwargs
        )

    def compute_advantages(self, *args, **kwargs):
        return self._custom_function_call(
            "compute_advantages", *args, rpc_meta={"broadcast": True}, **kwargs
        )

    def ppo_update(self, *args, **kwargs):
        return self._custom_function_call(
            "ppo_update", *args, rpc_meta={"broadcast": True}, **kwargs
        )


class PPOActorControllerV2(GatewayTrainController):
    def compute_logp(self, *args, **kwargs):
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        return self._gateway_post_result("/ppo/actor/compute_logp", payload)

    def compute_advantages(self, *args, **kwargs):
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        return self._gateway_post_result("/ppo/actor/compute_advantages", payload)

    def ppo_update(self, *args, **kwargs):
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        return self._gateway_post_result("/ppo/actor/update", payload)


def _expand_token_user_ids(
    input_data: dict[str, Any], loss_mask: torch.Tensor
) -> torch.Tensor | None:
    """Expand per-sequence ``user_id`` [B] (or token-aligned ``user_id``) to ``loss_mask``."""
    raw_uids = input_data.get("user_id")
    if raw_uids is None:
        return None
    if raw_uids.shape == loss_mask.shape:
        return raw_uids.to(loss_mask.device)
    uids = raw_uids.reshape(-1).to(loss_mask.device)
    if loss_mask.ndim == 1 and "cu_seqlens" in input_data:
        cu = input_data["cu_seqlens"].to(loss_mask.device)
        lens = (cu[1:] - cu[:-1]).to(torch.long)
        if uids.numel() != lens.numel():
            return None
        return torch.repeat_interleave(uids, lens)
    if loss_mask.ndim == 2 and uids.numel() == loss_mask.shape[0]:
        return uids.unsqueeze(1).expand_as(loss_mask)
    return None


def grpo_loss_fn(
    logprobs: torch.Tensor,
    entropy: torch.Tensor,
    input_data: dict,
    eps_clip: float,
    eps_clip_higher: float | None,
    c_clip: float | None,
    rejection_sampling: RejectionSamplingConfig | None = None,
    m2_threshold: float | None = None,
    importance_sampling_level: str = "token",
    current_version: int | None = None,
    prox_logp_method: str = PROX_LOGP_METHOD_RECOMPUTE,
    use_sapo_loss: bool = False,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.05,
    use_cispo_loss: bool = False,
    use_decoupled_loss: bool = False,
    loss_reduction: str = "token_mean",
    vocab_min_logits: torch.Tensor | None = None,
    vocab_max_logits: torch.Tensor | None = None,
    vocab_mean_logits: torch.Tensor | None = None,
    vocab_norm_logits: torch.Tensor | None = None,
):
    """Loss function for actor step, all inputs should be splitted into
    pipeline micro batches, returns loss and logging stats."""
    old_logp = input_data["logprobs"]
    advantages = input_data["advantages"]
    loss_mask = input_data["loss_mask"].bool()
    prox_logp_gt = input_data.get("prox_logp")  # Could be None if skipped

    entropy = entropy.detach()

    if loss_reduction == "sequence_mean":
        if use_cispo_loss:
            raise ValueError("loss_reduction='sequence_mean' does not support CISPO")
        if use_sapo_loss:
            raise ValueError("loss_reduction='sequence_mean' does not support SAPO")
        if m2_threshold is not None:
            raise ValueError("loss_reduction='sequence_mean' does not support M2PO")
        if input_data.get("teacher_logp") is not None:
            raise ValueError(
                "loss_reduction='sequence_mean' does not support teacher distillation"
            )

    if ProxLogpMethod(prox_logp_method) == ProxLogpMethod.REUSE_TRAIN_LOGP:
        prox_logp_gt = logprobs.detach()

    # Resolve proximal log-probabilities based on method
    prox_logp = _resolve_proximal_logp(
        prox_logp_gt=prox_logp_gt,
        prox_logp_method=prox_logp_method,
        old_logp=old_logp,
        logprobs=logprobs.detach(),
        versions=input_data.get("versions"),
        current_version=current_version,
    )

    # Apply M2PO masking if threshold is set
    if m2_threshold is not None:
        loss_mask = _apply_m2po_masking(old_logp, prox_logp, loss_mask, m2_threshold)

    # Use CISPO, SAPO, or PPO loss
    if use_cispo_loss:
        if use_sapo_loss:
            raise ValueError(
                "CISPO and SAPO are mutually exclusive surrogates. "
                "Set at most one of use_cispo_loss / use_sapo_loss."
            )
        if importance_sampling_level != "token":
            raise ValueError(
                "CISPO only supports importance_sampling_level='token'. "
                "Sequence-level (GSPO-style) CISPO has no published surrogate."
            )
        loss, stat = cispo_loss_fn(
            logprobs=logprobs,
            proximal_logprobs=prox_logp,
            advantages=advantages,
            eps_clip=eps_clip,
            eps_clip_higher=eps_clip_higher,
            loss_mask=loss_mask,
            old_logprobs=old_logp,
            rejection_sampling=rejection_sampling,
            cu_seqlens=input_data.get("cu_seqlens"),
        )
    elif use_sapo_loss:
        if use_decoupled_loss:
            raise ValueError(
                "SAPO is not compatible with `use_decoupled_loss=True`. "
                "Please set `actor.use_decoupled_loss=false` in your configuration."
            )
        loss, stat = sapo_loss_fn(
            logprobs=logprobs,
            old_logprobs=old_logp,
            advantages=advantages,
            tau_pos=sapo_tau_pos,
            tau_neg=sapo_tau_neg,
            loss_mask=loss_mask,
            importance_sampling_level=importance_sampling_level,
            cu_seqlens=input_data.get("cu_seqlens"),
        )
    else:
        loss, stat = ppo_actor_loss_fn(
            logprobs=logprobs,
            old_logprobs=old_logp,
            advantages=advantages,
            eps_clip=eps_clip,
            eps_clip_higher=eps_clip_higher,
            loss_mask=loss_mask,
            c_clip=c_clip,
            proximal_logprobs=prox_logp,
            rejection_sampling=rejection_sampling,
            importance_sampling_level=importance_sampling_level,
            cu_seqlens=input_data.get("cu_seqlens"),
            loss_reduction=loss_reduction,
        )

    # Joint Distillation KL Loss
    teacher_logp = input_data.get("teacher_logp")
    rkl_stat = None
    if teacher_logp is not None:
        # Coefficients for RL and Knowledge Distillation
        rl_loss_weight = input_data.get("rl_loss_weight", 1.0)
        distill_loss_weight = input_data.get("distill_loss_weight", 0.005)

        teacher_logp = (
            teacher_logp.detach()
        )  # detach to prevent gradient backprop to teacher

        if rl_loss_weight == 0:
            # Pure KD using reverse KL (importance-sampling)
            rkl_reward = teacher_logp - logprobs.detach()
            importance_weight = torch.exp(logprobs - old_logp)

            rkl_weighted_term = importance_weight * rkl_reward * loss_mask

            kd_coef = -1 * distill_loss_weight
            loss = kd_coef * rkl_weighted_term.sum() / loss_mask.sum().clamp(min=1)

            rkl_stat = -1 * rkl_weighted_term
        else:
            # KDRL: Knowledge Distillation + Reinforcement Learning (joint loss)
            rkl_penalty_per_token = (logprobs - teacher_logp) * loss_mask
            rkl_penalty = rkl_penalty_per_token.sum() / loss_mask.sum().clamp(min=1)

            loss = rl_loss_weight * loss + distill_loss_weight * rkl_penalty

            rkl_stat = rkl_penalty_per_token

    # Log training statistics
    stats_tracker.denominator(
        n_tokens=infer_token_denominator(input_data, loss_mask),
        n_valid_tokens=loss_mask.bool(),
        clipped_tokens=stat["clip_mask"],
        dual_clipped_tokens=stat["dual_clip_mask"],
    )

    if rkl_stat is not None:
        stats_tracker.stat(
            rkl_loss=rkl_stat,
            denominator="n_valid_tokens",
        )

    logp_diff = (old_logp - logprobs.detach()) * loss_mask
    stats_tracker.stat(
        importance_weight=stat["importance_weight"],
        approx_kl=stat["approx_kl"],
        new_logp=logprobs.detach(),
        old_logp=old_logp,
        entropy=entropy.float(),
        actor_loss=stat["loss"],
        clip_ratio=stat["clip_mask"].float(),
        dual_clip_ratio=stat["dual_clip_mask"].float(),
        logp_diff=logp_diff,
        logp_abs_diff=logp_diff.abs(),
        denominator="n_valid_tokens",
    )

    tok_uids = _expand_token_user_ids(input_data, loss_mask)
    if tok_uids is not None and bool(loss_mask.any().item()):
        ent_f = entropy.float()
        for u in sorted({int(x) for x in tok_uids[loss_mask].unique().tolist()}):
            u_mask = loss_mask & (tok_uids == u)
            denom_name = f"n_valid_tokens_u{u}"
            stats_tracker.denominator(**{denom_name: u_mask})
            stats_tracker.stat(
                **{f"entropy_u{u}": ent_f},
                denominator=denom_name,
            )

    if "behave_imp_weight" in stat:
        stats_tracker.denominator(unclipped_behave_tokens=stat["behave_mask"])
        stats_tracker.stat(
            behave_imp_weight=stat["behave_imp_weight"],
            behave_approx_kl=stat["behave_approx_kl"],
            denominator="unclipped_behave_tokens",
        )
        behave_filtered_mask = loss_mask & ~stat["behave_mask"]
        stats_tracker.stat(
            behave_filtered_ratio=behave_filtered_mask.float(),
            denominator="n_valid_tokens",
        )

    if "n_valid_tokens" in stat:
        if "is_padding" in input_data:
            total = infer_token_denominator(input_data, loss_mask).count_nonzero()
            stat["n_total_tokens"] = total
            stat["n_masked_tokens"] = total - stat["n_valid_tokens"]
            stat["masked_token_ratio"] = 1 - stat["n_valid_tokens"] / total.clamp_min(1)
        stats_tracker.scalar(
            n_total_tokens=stat["n_total_tokens"],
            n_valid_tokens_in_loss=stat["n_valid_tokens"],
            n_masked_tokens=stat["n_masked_tokens"],
            masked_token_ratio=stat["masked_token_ratio"],
        )
    if "filtered_fraction" in stat:
        stats_tracker.scalar(rs_filtered_fraction=stat["filtered_fraction"])

    if vocab_min_logits is not None and vocab_max_logits is not None:
        stats_tracker.stat(
            vocab_min_logits=vocab_min_logits,
            vocab_max_logits=vocab_max_logits,
            denominator="n_tokens",
        )

    # Log SAPO-specific statistics
    if use_sapo_loss:
        stats_tracker.stat(
            sapo_soft_gate=stat["sapo_soft_gate"],
            sapo_scaled_gate_pos=stat["sapo_scaled_gate_pos"],
            sapo_scaled_gate_neg=stat["sapo_scaled_gate_neg"],
            denominator="n_valid_tokens",
        )
    else:
        # Log clipping statistics (PPO only)
        clip_mask = stat["clip_mask"]
        clipped_new_logp = torch.where(clip_mask, logprobs.detach(), 0.0)
        clipped_old_logp = torch.where(clip_mask, old_logp, 0.0)
        stats_tracker.stat(
            clipped_new_logp=clipped_new_logp,
            clipped_old_logp=clipped_old_logp,
            denominator="clipped_tokens",
        )

    # Log proximal approximation metrics
    compute_logp_mask = stat.get("behave_mask", loss_mask)
    _log_proximal_approximation_stats(
        prox_logp_method=prox_logp_method,
        prox_logp_gt=prox_logp_gt,
        old_logp=old_logp,
        logprobs=logprobs.detach(),
        versions=input_data.get("versions"),
        current_version=current_version,
        compute_logp_mask=compute_logp_mask,
    )

    # Log version staleness metrics
    if "versions" in input_data and current_version is not None:
        version_metrics_mask = stat.get("behave_mask", loss_mask)
        _log_version_staleness_stats(
            versions=input_data["versions"],
            current_version=current_version,
            version_metrics_mask=version_metrics_mask,
        )

    return loss


# =============================================================================
# Core Functions
# =============================================================================


def compute_prox_logp_approximations(
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    versions: torch.Tensor,
    current_version: int,
    method: str | None = None,
) -> dict[str, torch.Tensor]:
    """
    Compute approximation(s) for proximal policy log-probabilities.

    This function approximates the log-probabilities of the proximal policy (one training step
    behind the current policy) using version-aware interpolation between the behavior policy
    (old_logp) and current policy (logprobs). This avoids the need for an expensive forward pass
    to compute the proximal policy's log-probabilities explicitly.

    Args:
        old_logp: log_p_behave from the rollout (behavior policy)
        logprobs: log_p_theta from current training forward pass
        versions: per-token policy versions from rollout (v_behave for each token)
        current_version: current training step version (v_theta)
        method: If specified, only compute this method. If None, compute all methods.

    Returns:
        Dictionary with approximation results. Single key if method specified, all methods otherwise.
    """
    # Assume proximal version is current_version - 1 (last broadcast)
    # In AReaL, proximal policy is the last updated/broadcast policy version
    v_proximal = current_version - 1

    # Extract version information
    v_behave = versions.float()
    v_theta = float(current_version)

    # CRITICAL: Only approximate generated tokens (version >= 0)
    # Prompt tokens (version < 0) must NOT be approximated - they have no generation version
    generated_tokens_mask = versions >= 0

    # Compute interpolation factor alpha
    # When v_behave == v_proximal: alpha=0 (use old_logp)
    # When v_behave == v_theta: alpha=1 (use logprobs)
    # For prompt tokens (version < 0): alpha=0 (no interpolation)
    version_diff = v_theta - v_behave
    version_gap = v_proximal - v_behave
    # Avoid division by zero AND exclude prompt tokens
    alpha = torch.where(
        (version_diff > 0) & generated_tokens_mask,
        version_gap / version_diff,
        torch.zeros_like(v_behave),
    )
    alpha = torch.clamp(alpha, 0.0, 1.0)

    approximations = {}

    # If method is specified, only compute that one
    # Otherwise compute all methods (for metrics comparison)
    methods_to_compute = [method] if method else PROX_APPROX_METHODS_ALL

    for m in methods_to_compute:
        if m == PROX_APPROX_METHOD_LOGLINEAR:
            # Method 1: Log-linear interpolation in log-space (geometric mean in probability space)
            # log(p_prox) = (1-α)·log(p_behave) + α·log(p_theta)
            approximations[PROX_APPROX_METHOD_LOGLINEAR] = old_logp + alpha * (
                logprobs - old_logp
            )

        elif m == PROX_APPROX_METHOD_LINEAR:
            # Method 2: Linear interpolation in probability space (arithmetic mean)
            # p_prox = (1-α)·p_behave + α·p_theta
            # Then convert back to log space: log(p_prox)
            p_behave = torch.exp(old_logp)
            p_theta = torch.exp(logprobs)
            p_arithmetic = (1 - alpha) * p_behave + alpha * p_theta
            approximations[PROX_APPROX_METHOD_LINEAR] = torch.log(p_arithmetic + 1e-10)

        elif m == PROX_APPROX_METHOD_ROLLOUT:
            # Method 3: Use behavior policy from rollout as-is (no approximation)
            # p_prox = p_behave
            # Used for metrics comparison
            approximations[PROX_APPROX_METHOD_ROLLOUT] = old_logp.clone()

    return approximations


def _resolve_proximal_logp(
    prox_logp_gt: torch.Tensor | None,
    prox_logp_method: str,
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    versions: torch.Tensor | None,
    current_version: int | None,
) -> torch.Tensor:
    """
    Resolve the proximal policy log-probabilities based on the method.

    This function determines the final proximal log-probabilities to use for PPO training,
    either from ground truth (forward pass) or approximation methods.

    Args:
        prox_logp_gt: Ground truth proximal logp (from forward pass), or None if skipped.
        prox_logp_method: Method to use (recompute, loglinear, metrics).
        old_logp: Behavior policy log-probabilities.
        logprobs: Current policy log-probabilities (should be detached).
        versions: Per-token policy versions, or None.
        current_version: Current training version, or None.

    Returns:
        Resolved proximal log-probabilities tensor.

    Raises:
        ValueError: If configuration is invalid (e.g., missing required data).
        RuntimeError: If computation fails (None result, NaN, Inf).
    """
    prox_logp_is_none = prox_logp_gt is None

    # Validate configuration when prox_logp is None
    if prox_logp_is_none:
        if not ProxLogpMethod(prox_logp_method).skips_forward_pass():
            raise ValueError(
                f"prox_logp is None but prox_logp_method='{prox_logp_method}'. "
                "This indicates compute_logp() was skipped incorrectly."
            )
        if versions is None:
            raise ValueError(
                f"prox_logp is None with prox_logp_method='{prox_logp_method}' "
                "but versions not available. "
                "Cannot proceed without either ground truth or approximation."
            )

    # Determine prox_logp based on method
    prox_logp = prox_logp_gt  # Default to ground truth (could be None)

    if prox_logp_method == PROX_LOGP_METHOD_LOGLINEAR:
        # Use loglinear approximation (must compute if prox_logp is None)
        if prox_logp_is_none and versions is not None and current_version is not None:
            approximations = compute_prox_logp_approximations(
                old_logp=old_logp,
                logprobs=logprobs,
                versions=versions,
                current_version=current_version,
                method=PROX_APPROX_METHOD_LOGLINEAR,
            )
            prox_logp = approximations[PROX_APPROX_METHOD_LOGLINEAR]
    elif prox_logp_method == PROX_LOGP_METHOD_METRICS:
        # Metrics mode: use recomputed prox_logp for training,
        # but will also compute approximation metrics later
        pass  # Use prox_logp_gt as-is (should be recomputed)
    # else: PROX_LOGP_METHOD_RECOMPUTE - use prox_logp_gt as-is

    # Safety check: ensure we have prox_logp
    if prox_logp is None:
        raise RuntimeError(
            f"prox_logp is None after handling prox_logp_method='{prox_logp_method}'. "
            "This indicates configuration or computation error."
        )

    # Verify the value is valid
    if torch.isnan(prox_logp).any() or torch.isinf(prox_logp).any():
        raise RuntimeError(
            f"prox_logp contains NaN or Inf with prox_logp_method='{prox_logp_method}'. "
            "This indicates computation failed."
        )

    return prox_logp


def _apply_m2po_masking(
    old_logp: torch.Tensor,
    prox_logp: torch.Tensor,
    loss_mask: torch.Tensor,
    m2_threshold: float,
) -> torch.Tensor:
    """
    Apply M2PO (Second-Momentum PPO) masking to filter high-variance tokens.

    M2PO filters out tokens with high second-momentum (squared difference between
    old and proximal log-probabilities) to reduce gradient variance.

    Args:
        old_logp: Behavior policy log-probabilities.
        prox_logp: Proximal policy log-probabilities.
        loss_mask: Original loss mask [batch, seq_len].
        m2_threshold: Threshold for second-momentum filtering.

    Returns:
        Updated loss mask with M2PO filtering applied.
    """
    delta = old_logp - prox_logp
    m2 = delta * delta
    mask_flat = loss_mask.view(-1)
    m2_selected = m2.view(-1)[mask_flat]

    if m2_selected.numel() == 0:
        return loss_mask

    sorted_m2, indices = torch.sort(m2_selected, descending=True)
    restored_indices = torch.argsort(indices)
    sorted_m2_loss_mask = _get_m2po_loss_mask(
        sorted_m2=sorted_m2, m2_threshold=m2_threshold
    )
    m2_selected_mask = sorted_m2_loss_mask[restored_indices]

    m2_full_flat = torch.zeros_like(
        mask_flat, dtype=torch.bool, device=loss_mask.device
    )
    m2_full_flat[mask_flat] = m2_selected_mask

    return m2_full_flat.view_as(loss_mask)


def _get_m2po_loss_mask(
    sorted_m2: torch.Tensor,
    m2_threshold: float,
) -> torch.Tensor:
    """
    Get the mask for M2PO loss based on the second-momentum threshold.
    Mask the tokens whose second-momentum is the largest, until the average second-momentum is below the threshold.
    """
    n = sorted_m2.numel()
    if n == 0:
        return torch.ones_like(sorted_m2, dtype=torch.bool)

    # Suffix sums: S[i] = sum(sorted_m2[i:])
    suffix_sums = sorted_m2.flip(0).cumsum(0).flip(0)

    # Number of elements in suffix: N[i] = n - i
    counts = torch.arange(n, 0, -1, device=sorted_m2.device, dtype=sorted_m2.dtype)

    # Average of suffix: A[i] = S[i] / N[i]
    avg_m2_suffix = suffix_sums / counts

    # Find the first index `k` where the average of the rest is below threshold.
    below_threshold_indices = torch.where(avg_m2_suffix < m2_threshold)[0]

    if len(below_threshold_indices) > 0:
        num_to_mask = below_threshold_indices[0].item()
    else:
        # All suffix averages are >= threshold. Mask all but one to satisfy assertion.
        num_to_mask = n - 1

    loss_mask = torch.ones_like(sorted_m2, dtype=torch.bool)
    if num_to_mask > 0:
        loss_mask[:num_to_mask] = False

    if loss_mask.sum() == 0:
        raise RuntimeError("All tokens are masked out when getting the m2po loss mask.")

    return loss_mask


# =============================================================================
# Logging Helper Functions
# =============================================================================

_EPSILON = 1e-8  # Small constant for numerical stability in relative error calculations


def _compute_importance_weight(
    logp_numerator: torch.Tensor,
    logp_denominator: torch.Tensor,
) -> torch.Tensor:
    """Compute importance weight as exp(logp_num - logp_denom)."""
    return torch.exp(logp_numerator - logp_denominator).float()


def _compute_approximation_errors(
    ground_truth: torch.Tensor,
    approximation: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Compute error metrics between ground truth and approximation.

    Returns:
        Dictionary with abs_error, rel_error, and squared_error tensors.
    """
    diff = ground_truth - approximation
    abs_error = torch.abs(diff).float()
    rel_error = torch.abs(diff / (torch.abs(ground_truth) + _EPSILON)).float()
    squared_error = (diff * diff).float()
    return {
        "abs_error": abs_error,
        "rel_error": rel_error,
        "squared_error": squared_error,
    }


def _tensor_scalar_stats(tensor: torch.Tensor) -> dict[str, float]:
    """
    Compute scalar statistics (avg, max, min) for a tensor.

    Args:
        tensor: Input tensor to compute statistics on.

    Returns:
        Dictionary with avg, max, min as Python floats.
    """
    t = tensor.float()
    return {
        "avg": t.mean().item(),
        "max": t.max().item(),
        "min": t.min().item(),
    }


def _log_approximation_metrics_for_method(
    method_name: str,
    approx_logp: torch.Tensor,
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    prox_logp_gt: torch.Tensor | None = None,
) -> None:
    """
    Log metrics for a single approximation method.

    Args:
        method_name: Name of the approximation method (e.g., "loglinear").
        approx_logp: Approximated proximal log-probabilities.
        old_logp: Behavior policy log-probabilities.
        logprobs: Current policy log-probabilities.
        prox_logp_gt: Ground truth proximal logp, or None if unavailable.
    """
    # Compute importance weights from approximation
    behave_imp_weight = _compute_importance_weight(approx_logp, old_logp)
    importance_weight = _compute_importance_weight(logprobs, approx_logp)

    metrics = {
        f"{method_name}/approx_logp": approx_logp.float(),
        f"{method_name}/behave_imp_weight": behave_imp_weight,
        f"{method_name}/importance_weight": importance_weight,
    }

    # Add error metrics if ground truth is available
    if prox_logp_gt is not None:
        # Log-probability errors
        logp_errors = _compute_approximation_errors(prox_logp_gt, approx_logp)
        metrics.update(
            {
                f"{method_name}/abs_error": logp_errors["abs_error"],
                f"{method_name}/rel_error": logp_errors["rel_error"],
                f"{method_name}/squared_error": logp_errors["squared_error"],
            }
        )

        # Ground truth importance weights for comparison
        behave_imp_weight_gt = _compute_importance_weight(prox_logp_gt, old_logp)
        importance_weight_gt = _compute_importance_weight(logprobs, prox_logp_gt)

        # Importance weight errors
        behave_errors = _compute_approximation_errors(
            behave_imp_weight_gt, behave_imp_weight
        )
        imp_errors = _compute_approximation_errors(
            importance_weight_gt, importance_weight
        )

        metrics.update(
            {
                f"{method_name}/behave_imp_weight_abs_error": behave_errors[
                    "abs_error"
                ],
                f"{method_name}/behave_imp_weight_rel_error": behave_errors[
                    "rel_error"
                ],
                f"{method_name}/importance_weight_abs_error": imp_errors["abs_error"],
                f"{method_name}/importance_weight_rel_error": imp_errors["rel_error"],
            }
        )

    stats_tracker.stat(**metrics, denominator="n_valid_tokens")


def _log_proximal_approximation_stats(
    prox_logp_method: str,
    prox_logp_gt: torch.Tensor | None,
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    versions: torch.Tensor | None,
    current_version: int | None,
    compute_logp_mask: torch.Tensor,
) -> None:
    """
    Log proximal policy approximation metrics based on the method.

    Args:
        prox_logp_method: The proximal logp method being used.
        prox_logp_gt: Ground truth proximal logp, or None if skipped.
        old_logp: Behavior policy log-probabilities.
        logprobs: Current policy log-probabilities (detached).
        versions: Per-token policy versions, or None.
        current_version: Current training version, or None.
        compute_logp_mask: Mask for valid tokens.
    """
    with stats_tracker.scope("compute_logp"):
        stats_tracker.denominator(n_valid_tokens=compute_logp_mask.bool())

        # Log ground truth when available
        if prox_logp_gt is not None:
            stats_tracker.stat(
                prox_logp_gt=prox_logp_gt.float(),
                denominator="n_valid_tokens",
            )

        # Skip if versions not available
        if versions is None or current_version is None:
            return

        if prox_logp_method == PROX_LOGP_METHOD_LOGLINEAR:
            # Loglinear mode: log approximation without error metrics
            approximations = compute_prox_logp_approximations(
                old_logp=old_logp,
                logprobs=logprobs,
                versions=versions,
                current_version=current_version,
                method=PROX_APPROX_METHOD_LOGLINEAR,
            )
            for method_name, approx_logp in approximations.items():
                _log_approximation_metrics_for_method(
                    method_name=method_name,
                    approx_logp=approx_logp,
                    old_logp=old_logp,
                    logprobs=logprobs,
                    prox_logp_gt=None,  # No ground truth in loglinear mode
                )

        elif prox_logp_method == PROX_LOGP_METHOD_METRICS and prox_logp_gt is not None:
            # Metrics mode: compute all methods with error metrics
            approximations = compute_prox_logp_approximations(
                old_logp=old_logp,
                logprobs=logprobs,
                versions=versions,
                current_version=current_version,
                method=None,  # Compute all methods
            )
            for method_name, approx_logp in approximations.items():
                _log_approximation_metrics_for_method(
                    method_name=method_name,
                    approx_logp=approx_logp,
                    old_logp=old_logp,
                    logprobs=logprobs,
                    prox_logp_gt=prox_logp_gt,
                )

        if logprobs is not None:
            # Log KL divergence estimators to check for policy drift between the
            # training-time policy (logprobs) and the inference-time policy (old_logp).
            log_ratio = (logprobs.float() - old_logp.float()).detach()

            # Implementation of different estimators for KL divergence.
            # See: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/#true-on-policy-rl
            kl_div_estimator_direct = -log_ratio
            kl_div_estimator_taylor = log_ratio**2 / 2.0
            kl_div_estimator_dual = log_ratio.exp() - 1 - log_ratio

            # Register these to TensorBoard
            stats_tracker.stat(
                kl_div_direct=kl_div_estimator_direct,
                kl_div_taylor=kl_div_estimator_taylor,
                kl_div_dual=kl_div_estimator_dual,
                denominator="n_valid_tokens",
            )


def _log_version_staleness_stats(
    versions: torch.Tensor,
    current_version: int,
    version_metrics_mask: torch.Tensor,
) -> None:
    """
    Log sample staleness metrics based on policy versions.

    Args:
        versions: Per-token policy versions from rollout.
        current_version: Current training version.
        version_metrics_mask: Mask for valid tokens.
    """
    with stats_tracker.scope("version_stats"):
        stats_tracker.denominator(n_valid_tokens=version_metrics_mask.bool())

        v_proximal = current_version - 1
        v_theta = current_version
        v_behave = versions.float()

        # Filter to generated tokens only (version >= 0)
        valid_generated_mask = version_metrics_mask & (versions >= 0)

        if not valid_generated_mask.any():
            return

        # Compute staleness for valid tokens
        staleness_proximal = (v_proximal - v_behave)[valid_generated_mask]
        staleness_theta = (v_theta - v_behave)[valid_generated_mask]

        # Compute and log statistics
        proximal_stats = _tensor_scalar_stats(staleness_proximal)
        theta_stats = _tensor_scalar_stats(staleness_theta)

        stats_tracker.scalar(
            sample_staleness_proximal_avg=proximal_stats["avg"],
            sample_staleness_proximal_max=proximal_stats["max"],
            sample_staleness_proximal_min=proximal_stats["min"],
            sample_staleness_theta_avg=theta_stats["avg"],
            sample_staleness_theta_max=theta_stats["max"],
            sample_staleness_theta_min=theta_stats["min"],
            v_theta=v_theta,
            v_proximal=v_proximal,
            n_valid_generated_tokens=valid_generated_mask.sum().item(),
        )
