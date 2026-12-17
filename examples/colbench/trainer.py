# SPDX-License-Identifier: Apache-2.0
"""ColBench-Backend PPOTrainer with OnlineUserMemory and online-eval evidence."""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from examples.colbench.async_eval import (
    DEFAULT_SEEN_EVAL_USER_POOL,
    evaluate_seen_users_on_dedicated_server,
)
from examples.colbench.config import ColBenchPPOConfig
from examples.colbench.gigpo import token_advantages
from examples.tau2.user_memory import (
    OnlineUserMemory,
    UserMemoryState,
    load_user_memory_init_file,
    normalize_user_pool,
)

from areal import PPOTrainer
from areal.infra.rpc.rtensor import RTensor
from areal.trainer.rollout_batch import (
    FiniteEpochBatcher,
    group_episode_count,
    pad_groups_for_dispatch,
)
from areal.utils import logging
from areal.utils.environ import is_single_controller
from areal.utils.saver import Saver

logger = logging.getLogger("ColBenchTrain")

_VAPO_MEMORY_FIELDS = ("long_sr", "short_sr", "long_res_var", "long_asst_tokens")


def validate_vapo_memory_snapshot(state: dict[str, Any]) -> None:
    """Check the shared 30-step MS warmup before the loader coerces raw JSON values."""
    names = [user["name"] for user in DEFAULT_SEEN_EVAL_USER_POOL]
    states = state.get("states")
    if (
        state.get("version") != 1
        or state.get("step") != 30
        or state.get("user_names") != names
        or not isinstance(states, dict)
        or states.keys() != {"0", "1", "2"}
    ):
        raise ValueError(
            f"Expected VAPO MS memory version 1 at step=30 with user_names={names} "
            "and user IDs 0, 1, 2"
        )
    for uid, raw in states.items():
        if (
            not isinstance(raw, dict)
            or type(raw.get("n")) is not int
            or raw["n"] != 1280
        ):
            raise ValueError(f"Expected VAPO MS memory n=1280 for user {uid}")
        for field in _VAPO_MEMORY_FIELDS:
            value = raw.get(field)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (field in ("long_sr", "short_sr") and value > 1)
                or (field == "long_asst_tokens" and value == 0)
            ):
                raise ValueError(
                    f"Invalid VAPO MS memory {field}={value!r} for user {uid}"
                )


def apply_vapo_memory_init(memory: OnlineUserMemory, mode: str) -> None:
    """Initialize independent online states once, after importing warmup statistics."""
    if mode == "inherit":
        return
    if mode == "reset":
        memory.states = {uid: UserMemoryState() for uid in memory.states}
    elif mode == "pooled":
        states = memory.states
        total = sum(st.n for st in states.values())
        if total <= 0:
            raise ValueError("Pooled VAPO memory requires warmup observations")
        # Pool raw EMAs. OnlineUserMemory derives prior shrinkage and EV at read time.
        pooled = {
            field: sum(st.n * getattr(st, field) for st in states.values()) / total
            for field in _VAPO_MEMORY_FIELDS
        }
        memory.states = {
            uid: UserMemoryState(n=st.n, **pooled) for uid, st in states.items()
        }
    else:
        raise ValueError(f"Unsupported vapo_memory_init={mode!r}")
    memory.step = 0


class ColBenchPPOTrainer(PPOTrainer):
    """3-GPU AReaL PPO trainer (1 Rollout + 2 FSDP Actor/Critic) for ColBench-Backend.

    Integrates:
    - ``OnlineUserMemory`` per-user dual-timescale statistics, ``<user_memory>``
      critic prefix injection, and ``user_seq`` / ``user_bal`` loss aggregation.
    - ``ColBenchHeadFSDPPPOCritic`` value-head bias initialization.
    - ``FiniteEpochBatcher`` + ``pad_groups_for_dispatch`` for clean epoch boundaries.
    - Atomic ``evidence/online-eval/globalstep{step}.json`` records written after
      checkpoint save + online evaluation complete, gating safe checkpoint staging.
    """

    _recover_rollout_inputs = True

    @staticmethod
    def _uses_user_memory(config: ColBenchPPOConfig) -> bool:
        return bool(
            getattr(config, "user_memory_enabled", False)
            or getattr(config.econfig, "user_pool", None)
            or getattr(config, "critic_user_memory", False)
            or getattr(config, "user_loss_agg_mode", "none") != "none"
            or getattr(config.actor, "user_adv_norm", False)
        )

    @staticmethod
    def _uses_dedicated_gpu0_async_eval(config: ColBenchPPOConfig) -> bool:
        return bool(
            getattr(config, "online_eval_enabled", True)
            and getattr(config, "async_eval_policy_url", None)
        )

    def _init_rollout(self, rollout_config, is_eval: bool = False, lora_path=None):
        if is_eval and self._uses_dedicated_gpu0_async_eval(self.config):
            # Dedicated GPU 0 SGLang server handles async 3-user evaluation without
            # attaching an eval-rollout controller to GPU 1.
            return None
        return super()._init_rollout(
            rollout_config, is_eval=is_eval, lora_path=lora_path
        )

    @property
    def _evaluate_during_critic_warmup(self) -> bool:
        if not getattr(self.config, "online_eval_enabled", True):
            return False
        total = self.config.total_train_steps
        if total is not None and self.config.num_critic_only_steps >= total:
            # Pure critic-only warmup leaves actor weights untouched at version 0.
            return False
        return True

    @classmethod
    def validate_config(cls, config: ColBenchPPOConfig) -> None:
        """Run CPU preflight checks on engine, saver, and PPO microbatching config."""
        super().validate_config(config)
        saver = config.saver
        if (
            saver.mode != "sync"
            or saver.freq_steps is None
            or saver.freq_steps <= 0
            or saver.freq_epochs is not None
            or saver.freq_secs is not None
        ):
            raise ValueError(
                "ColBench checkpoint staging requires saver.mode='sync', positive "
                "saver.freq_steps, and no epoch/time checkpoint cadence"
            )
        if getattr(config, "online_eval_enabled", True):
            ev_cfg = config.evaluator
            if (
                ev_cfg.freq_steps is None
                or ev_cfg.freq_steps <= 0
                or ev_cfg.freq_epochs is not None
                or ev_cfg.freq_secs is not None
            ):
                raise ValueError(
                    "ColBench online evaluation requires positive evaluator.freq_steps "
                    "and no epoch/time evaluation cadence"
                )
        if (
            config.actor.loss_reduction != "token_mean"
            or config.actor.ppo_n_minibatches != 1
            or not config.actor.disable_dropout
        ):
            raise ValueError(
                "ColBench PPO requires actor loss_reduction='token_mean', "
                "ppo_n_minibatches=1, and disable_dropout=True"
            )
        if config.critic is not None and (
            config.critic.loss_reduction != "token_mean"
            or config.critic.ppo_n_minibatches != 1
            or not config.critic.disable_dropout
        ):
            raise ValueError(
                "ColBench PPO requires critic loss_reduction='token_mean', "
                "ppo_n_minibatches=1, and disable_dropout=True"
            )

    def _expected_recovery_trainer_state(
        self, config: ColBenchPPOConfig
    ) -> dict[str, Any]:
        expected = super()._expected_recovery_trainer_state(config)
        if self._uses_user_memory(config):
            expected["user_memory_loss_agg_mode"] = config.user_loss_agg_mode
        if getattr(config.actor, "user_adv_norm", False):
            expected["user_adv_norm"] = True
        if getattr(config.actor, "align_user_adv_mean", False):
            expected["align_user_adv_mean"] = True
        if getattr(config, "vapo_warmup_input", None):
            expected["vapo_warmup_input"] = config.vapo_warmup_input
        if getattr(config, "vapo_shuffle_warmup_memory", False):
            expected["vapo_shuffle_warmup_memory"] = True
        return expected

    def _init_impl(self, config: ColBenchPPOConfig, *args: Any, **kwargs: Any) -> None:
        self.validate_config(config)
        super()._init_impl(config, *args, **kwargs)

        self._batch_counts: dict[str, float] = {}
        self._user_memory: OnlineUserMemory | None = None
        self._user_memory_stats: dict[str, float] = {}
        self._saved_step_meta: dict[int, dict[str, Any]] = {}
        self._evaluated_steps: set[int] = set()
        self._async_eval_pending_steps: set[int] = set()
        self._async_eval_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._async_eval_futures: list[concurrent.futures.Future] = []
        self._eval_tasks_cache: list[dict[str, Any]] = []
        if getattr(config, "online_eval_enabled", True):
            # Create evidence/online-eval at Step 0 so checkpoint_stage_sweeper.sh
            # enforces the eval gate before the very first async evaluation finishes.
            (Path(config.cluster.fileroot) / "evidence" / "online-eval").mkdir(
                parents=True, exist_ok=True
            )
        if (
            self._uses_dedicated_gpu0_async_eval(config)
            and self.valid_dataloader is not None
        ):
            self._eval_tasks_cache = [
                dict(item) for batch in self.valid_dataloader for item in batch
            ]
            self._async_eval_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="colbench-gpu0-async-eval",
            )

        epoch = self.recover_info.last_step_info.epoch if self.recover_info else 0
        self.train_dataloader.sampler.seed = config.seed
        if self.recover_info is not None:
            last = self.recover_info.last_step_info
            if last.epoch_step == last.steps_per_epoch - 1:
                inputs = self.recover_info.rollout_input_state or {}
                if inputs.get("outstanding") or inputs.get("buffer"):
                    raise ValueError(
                        "Completed epoch recovery has pending rollout inputs"
                    )
                epoch = last.next().epoch
                self.train_dataloader.state_dict()
                self.train_dataloader.load_state_dict({})
            self.train_dataloader.sampler.set_epoch(epoch)
        if hasattr(self.train_dataloader.dataset, "set_epoch"):
            self.train_dataloader.dataset.set_epoch(epoch)

        self.rollout.prepare_batch = partial(
            self._prepare_training_batch,
            FiniteEpochBatcher(self.rollout, epoch),
        )

        if self._uses_user_memory(config):
            pool = normalize_user_pool(config.econfig.user_pool)
            user_names = (
                [entry.name for entry in pool]
                if pool
                else [str(config.econfig.user_llm or "default_user")]
            )
            self._user_memory = OnlineUserMemory(
                user_names,
                window_long=config.user_memory_window_long,
                window_short=config.user_memory_window_short,
                shrink_n0=config.user_memory_shrink_n0,
                ev_eps=config.user_memory_ev_eps,
                lambda_p=config.user_memory_lambda_p,
                weight_delta=config.user_memory_weight_delta,
                weight_floor=config.user_memory_weight_floor,
                weight_tau=config.user_memory_weight_tau,
                eta_warmup_steps=config.user_memory_eta_warmup_steps,
                loss_agg_mode=config.user_loss_agg_mode,
                eta_in_denom=config.user_memory_eta_in_denom,
                default_prior_sr=float(config.critic_head_bias_init or 0.4753),
                seq_min_tokens=getattr(config, "user_seq_min_tokens", 0),
                turn_min_tokens=getattr(config, "user_turn_min_tokens", 64),
                ema_len_clip_min=getattr(config, "user_ema_len_clip_min", 0.5),
                ema_len_clip_max=getattr(config, "user_ema_len_clip_max", 2.0),
            )
            if self.recover_info is not None:
                state = self.recover_info.trainer_state.get("user_memory")
                if state is None:
                    raise ValueError("Missing user_memory recover state")
                self._user_memory.load_state_dict(state)
            elif getattr(config, "user_memory_init_path", None):
                init_state = load_user_memory_init_file(config.user_memory_init_path)
                mode = config.vapo_memory_init
                if mode != "inherit" or config.vapo_control_suffix:
                    validate_vapo_memory_snapshot(init_state)
                self._user_memory.load_stats_from_state_dict(init_state)
                apply_vapo_memory_init(self._user_memory, mode)
                logger.info(
                    "Warm-started ColBench OnlineUserMemory from %s "
                    "source_step=%s vapo_memory_init=%s prior_sr=%s states=%s",
                    config.user_memory_init_path,
                    init_state.get("step"),
                    mode,
                    self._user_memory.default_prior_sr,
                    {
                        self._user_memory.user_name(u): {
                            "n": st.n,
                            **{
                                field: round(getattr(st, field), 6)
                                for field in _VAPO_MEMORY_FIELDS
                            },
                            "ev": round(self._user_memory.explained_variance(u), 4),
                        }
                        for u, st in sorted(self._user_memory.states.items())
                    },
                )

    def _prepare_training_batch(
        self, prepare: FiniteEpochBatcher, *args: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        min_group = (
            1
            if self.config.algorithm in ("ppo", "vapo")
            else self.config.gconfig.n_samples
        )
        kwargs.update(
            finite_epoch=True,
            fail_on_rejection=True,
            min_usable_group_size=min_group,
            max_skipped_inputs=self.config.max_skipped_tasks_per_epoch,
        )
        groups = prepare(*args, **kwargs)
        if self._user_memory is not None and getattr(
            self.config, "critic_user_memory", False
        ):
            # The memory step counts completed batches and survives recovery.
            # A separate stream keeps the task and rollout RNGs untouched.
            shuffle_rng = None
            if getattr(self.config, "vapo_shuffle_warmup_memory", False):
                shuffle_rng = random.Random(
                    f"colbench-memory:{self.config.seed}:{self._user_memory.step}"
                )
            superseded = self._user_memory.attach_critic_memory_prefix(
                groups,
                self.tokenizer,
                shuffle_rng=shuffle_rng,
                include_user_name=getattr(
                    self.config, "critic_memory_include_user_name", True
                ),
            )
            if superseded and hasattr(self.actor, "clear_batches"):
                self.actor.clear_batches(superseded)
        gigpo_stats = Counter()
        if self.config.algorithm == "gigpo":
            # Normalize each complete prompt before adding synthetic DP groups.
            if any(group_episode_count(group) != min_group for group in groups):
                raise ValueError("GiGPO requires complete prompt groups")
            metadata = [group.pop("gigpo_observations") for group in groups]
            inputs = RTensor.localize(
                [
                    (group["rewards"], obs, group["turn_ids"], group["loss_mask"])
                    for group, obs in zip(groups, metadata, strict=True)
                ]
            )
            for group, tensors in zip(groups, inputs, strict=True):
                group["gigpo_advantages"], stats = token_advantages(*tensors)
                gigpo_stats.update(stats)
            if any(isinstance(obs, RTensor) for obs in metadata):
                self.actor.clear_batches(metadata)
        physical, padding = pad_groups_for_dispatch(
            groups, self.actor.parallel_strategy.dp_size
        )
        generator = getattr(self.rollout, "data_generator", None)
        self._batch_counts = {
            **gigpo_stats,
            "colbench_batch/real_prompts": float(len(groups)),
            "colbench_batch/real_episodes": float(
                sum(map(group_episode_count, groups))
            ),
            "colbench_batch/physical_prompt_groups": float(len(physical)),
            "colbench_batch/padding_groups": float(padding),
            "colbench_batch/epoch_deferred_tasks": float(
                getattr(generator, "deferred_count", 0)
            ),
            "colbench_batch/epoch_skipped_tasks": float(
                len(getattr(generator, "skipped", ()))
            ),
        }
        return physical

    def _process_rollout_batch(self, rollout_batch: list[dict[str, Any]]) -> None:
        super()._process_rollout_batch(rollout_batch)
        if self._user_memory is not None:
            self._user_memory_stats = self._user_memory.process_batch(rollout_batch)
            if self._user_memory.loss_agg_mode != "none":
                missing = [
                    idx
                    for idx, group in enumerate(rollout_batch)
                    if "user_aware_weight" not in group
                ]
                if missing:
                    raise RuntimeError(
                        f"user_loss_agg_mode={self._user_memory.loss_agg_mode!r} "
                        f"requires user_aware_weight on every rollout group; "
                        f"missing indices={missing}"
                    )

    def _extra_recovery_trainer_state(self) -> dict[str, Any]:
        state = super()._extra_recovery_trainer_state()
        if self._user_memory is not None:
            state.update(
                user_memory=self._user_memory.state_dict(),
                user_memory_loss_agg_mode=self._user_memory.loss_agg_mode,
            )
        if getattr(self.config.actor, "user_adv_norm", False):
            state["user_adv_norm"] = True
        if getattr(self.config.actor, "align_user_adv_mean", False):
            state["align_user_adv_mean"] = True
        if getattr(self.config, "vapo_warmup_input", None):
            state["vapo_warmup_input"] = self.config.vapo_warmup_input
        if getattr(self.config, "vapo_shuffle_warmup_memory", False):
            state["vapo_shuffle_warmup_memory"] = True
        return state

    def _additional_stats(self) -> dict[str, float]:
        stats = super()._additional_stats()
        stats.update(self._batch_counts)
        if self._user_memory_stats:
            stats.update(self._user_memory_stats)
        return stats

    def _create_critic(self, critic_config, alloc):
        if critic_config.path == self.config.actor.path:
            from examples.colbench.critic_head import create_head_critic

            return create_head_critic(self, critic_config, alloc)
        return super()._create_critic(critic_config, alloc)

    def _save_hf(
        self,
        epoch: int,
        epoch_step: int,
        global_step: int,
        force: bool = False,
    ) -> None:
        super()._save_hf(
            epoch=epoch,
            epoch_step=epoch_step,
            global_step=global_step,
            force=force,
        )
        ckpt_name = f"epoch{epoch}epochstep{epoch_step}globalstep{global_step}"
        actor_dir = os.path.join(
            Saver.get_model_save_root(
                self.config.saver.experiment_name,
                self.config.saver.trial_name,
                self.config.saver.fileroot,
                name="default",
            ),
            ckpt_name,
        )
        critic_dir = (
            os.path.join(
                Saver.get_model_save_root(
                    self.config.saver.experiment_name,
                    self.config.saver.trial_name,
                    self.config.saver.fileroot,
                    name="critic",
                ),
                ckpt_name,
            )
            if self.critic is not None
            else None
        )
        if os.path.isdir(actor_dir) and os.listdir(actor_dir):
            self._saved_step_meta[global_step] = {
                "checkpoint_name": ckpt_name,
                "checkpoint_path": actor_dir,
                "critic_checkpoint_path": critic_dir,
                "epoch": epoch,
                "epoch_step": epoch_step,
                "global_step": global_step,
            }

    def _save_training_state(
        self,
        *,
        epoch: int,
        epoch_step: int,
        global_step: int,
        force: bool = False,
    ) -> None:
        steps_per_epoch = len(self.train_dataloader)
        max_steps = int(self.config.total_train_epochs) * steps_per_epoch
        eff_total = (
            min(max_steps, int(self.config.total_train_steps))
            if self.config.total_train_steps is not None
            else max_steps
        )
        is_final_step = eff_total > 0 and (global_step + 1) == eff_total
        super()._save_training_state(
            epoch=epoch,
            epoch_step=epoch_step,
            global_step=global_step,
            force=bool(force or is_final_step),
        )
        if self._user_memory is not None:
            out_path = Path(self.config.cluster.fileroot) / "user_memory_state.json"
            self._user_memory.save_state_file(out_path)

    def _resolve_async_eval_users(self):
        raw_pool = (
            self.config.async_eval_user_pool
            or self.config.econfig.user_pool
            or list(DEFAULT_SEEN_EVAL_USER_POOL)
        )
        return normalize_user_pool(raw_pool)

    def _poll_completed_async_evals(self) -> None:
        while self._async_eval_futures and self._async_eval_futures[0].done():
            fut = self._async_eval_futures.pop(0)
            res = fut.result()
            if res is not None:
                self.stats_logger.log_metrics(
                    res["metrics"],
                    step=res["step_num"],
                    step_metric="eval/checkpoint_step",
                )

    def _drain_all_async_evals(self) -> None:
        first_exc: BaseException | None = None
        for fut in list(self._async_eval_futures):
            try:
                res = fut.result()
                if res is not None:
                    self.stats_logger.log_metrics(
                        res["metrics"],
                        step=res["step_num"],
                        step_metric="eval/checkpoint_step",
                    )
            except BaseException as exc:  # noqa: BLE001
                if first_exc is None:
                    first_exc = exc
        self._async_eval_futures.clear()
        if first_exc is not None:
            raise first_exc

    def _run_gpu0_async_eval_job(
        self,
        *,
        global_step: int,
        meta: dict[str, Any],
        train_metrics_snapshot: dict[str, float],
    ) -> dict[str, Any]:
        eval_users = self._resolve_async_eval_users()
        econfig = self.config.econfig
        eval_gcfg = self.config.eval_gconfig or self.config.gconfig
        res = evaluate_seen_users_on_dedicated_server(
            checkpoint_path=meta["checkpoint_path"],
            policy_base_url=str(self.config.async_eval_policy_url),
            policy_model_name=str(self.config.async_eval_policy_model),
            tasks=self._eval_tasks_cache,
            eval_users=eval_users,
            reward_mode=econfig.reward_mode,
            require_answer_format=econfig.require_answer_format,
            prompt_format=econfig.prompt_format,
            max_steps=econfig.max_steps,
            max_completion_tokens=int(eval_gcfg.max_new_tokens),
            temperature=float(eval_gcfg.temperature),
            concurrency=int(self.config.async_eval_concurrency),
            human_char_limit=econfig.human_response_char_limit,
            unit_test_timeout=econfig.unit_test_timeout,
            request_timeout=econfig.user_llm_request_timeout,
        )
        merged_stats = {**train_metrics_snapshot, **res["metrics"]}
        self._evaluated_steps.add(global_step)
        self._write_online_eval_evidence(
            global_step=global_step,
            meta=meta,
            stats=merged_stats,
        )
        logger.info(
            "[GPU0 AsyncEval] step=%d (%s) complete in %.1fs across %s: "
            "strict_pass=%.4f pass_frac=%.4f",
            global_step + 1,
            meta["checkpoint_name"],
            res["wall_sec"],
            res["users"],
            res["metrics"]["eval/strict_pass"],
            res["metrics"]["eval/pass_frac"],
        )
        return {
            "global_step": global_step,
            "step_num": global_step + 1,
            "metrics": res["metrics"],
        }

    def _evaluate(
        self,
        eval_workflow: Any,
        eval_workflow_kwargs: Any,
        epoch: int,
        epoch_step: int,
        global_step: int,
    ) -> None:
        if not getattr(self.config, "online_eval_enabled", True):
            return
        if self._uses_dedicated_gpu0_async_eval(self.config):
            self._poll_completed_async_evals()
            if not self._eval_tasks_cache or self._async_eval_executor is None:
                return

            def _enqueue_gpu0_eval() -> None:
                if global_step not in self._saved_step_meta:
                    self._save_hf(
                        epoch=epoch,
                        epoch_step=epoch_step,
                        global_step=global_step,
                        force=True,
                    )
                self._async_eval_pending_steps.add(global_step)

            self.evaluator.evaluate(
                _enqueue_gpu0_eval,
                epoch,
                epoch_step,
                global_step,
            )
            return

        if (
            self.eval_rollout is None
            or self.valid_dataloader is None
            or eval_workflow is None
        ):
            return

        def _wrapped_eval() -> None:
            self._evaluate_fn(
                eval_workflow=eval_workflow,
                eval_workflow_kwargs=eval_workflow_kwargs,
            )
            self._evaluated_steps.add(global_step)

        self.evaluator.evaluate(
            _wrapped_eval,
            epoch,
            epoch_step,
            global_step,
        )

    @staticmethod
    def _check_nonorm_update(
        config: ColBenchPPOConfig, stats: dict[str, float], global_step: int
    ) -> None:
        if not (
            config.algorithm == "vapo"
            and config.experiment_mode == "formal"
            and config.num_critic_only_steps == 0
            and config.actor.adv_norm is None
        ):
            return
        # Only the full-batch metrics are required. Empty subgroups can report NaN.
        for key in (
            "ppo_actor/advantages/avg",
            "ppo_actor/update/actor_loss/avg",
            "ppo_actor/update/grad_norm",
            "ppo_actor/update/update_successful",
            "critic/ppo_critic/critic_loss/avg",
            "critic/ppo_critic/grad_norm",
            "critic/ppo_critic/update_successful",
        ):
            value = stats.get(key)
            if (
                value is None
                or not math.isfinite(value)
                or (key.endswith("/update_successful") and value != 1)
            ):
                raise FloatingPointError(
                    f"ColBench VAPO -nonorm step {global_step + 1} failed: {key}={value}"
                )

    def _export_and_commit_stats(
        self, epoch: int, epoch_step: int, global_step: int
    ) -> None:
        self._poll_completed_async_evals()
        stats = self.actor.export_stats()
        if self.critic is not None and is_single_controller():
            stats.update(
                {
                    f"critic/{key}": value
                    for key, value in self.critic.export_stats().items()
                }
            )
        self._check_nonorm_update(self.config, stats, global_step)
        stats.update(self.rollout.export_stats())
        if self.eval_rollout is not None:
            eval_raw = self.eval_rollout.export_stats()
            stats.update(eval_raw)
            if "eval-rollout/reward" in eval_raw:
                stats["eval/reward_mean"] = eval_raw["eval-rollout/reward"]
            if "eval-rollout/pass_frac" in eval_raw:
                stats["eval/pass_frac"] = eval_raw["eval-rollout/pass_frac"]
            if "eval-rollout/strict_pass" in eval_raw:
                stats["eval/strict_pass"] = eval_raw["eval-rollout/strict_pass"]
            if "eval-rollout/num_turns" in eval_raw:
                stats["eval/num_turns"] = eval_raw["eval-rollout/num_turns"]
        if self.config.num_critic_only_steps:
            stats["ppo/critic_only"] = int(
                global_step < self.config.num_critic_only_steps
            )
            stats["ppo/policy_version"] = max(
                0, global_step + 1 - self.config.num_critic_only_steps
            )
        stats.update(self._additional_stats())
        self.stats_logger.commit(epoch, epoch_step, global_step, stats)

        if global_step in self._async_eval_pending_steps:
            self._async_eval_pending_steps.discard(global_step)
            meta = self._saved_step_meta[global_step]
            train_snap = {
                k: float(v)
                for k, v in stats.items()
                if k
                in (
                    "rollout/reward",
                    "rollout/pass_frac",
                    "rollout/strict_pass",
                    "rollout/raw_strict_pass",
                    "rollout/raw_pass_frac",
                    "rollout/format_valid",
                )
                and isinstance(v, int | float)
                and not isinstance(v, bool)
            }
            assert self._async_eval_executor is not None
            fut = self._async_eval_executor.submit(
                self._run_gpu0_async_eval_job,
                global_step=global_step,
                meta=meta,
                train_metrics_snapshot=train_snap,
            )
            self._async_eval_futures.append(fut)
        elif global_step in self._saved_step_meta:
            self._write_online_eval_evidence(
                global_step=global_step,
                meta=self._saved_step_meta[global_step],
                stats=stats,
            )

    def close(self) -> None:
        first_exc: BaseException | None = None
        try:
            if getattr(self, "_async_eval_futures", None):
                self._drain_all_async_evals()
        except BaseException as exc:  # noqa: BLE001
            first_exc = exc
        finally:
            ex = getattr(self, "_async_eval_executor", None)
            if ex is not None:
                ex.shutdown(wait=True, cancel_futures=True)
                self._async_eval_executor = None
            super().close()
        if first_exc is not None:
            raise first_exc

    def _write_online_eval_evidence(
        self,
        *,
        global_step: int,
        meta: dict[str, Any],
        stats: dict[str, Any],
    ) -> None:
        """Atomically record checkpoint & online-eval completion for safe staging."""
        ev_dir = Path(self.config.cluster.fileroot) / "evidence" / "online-eval"
        ev_dir.mkdir(parents=True, exist_ok=True)
        eval_ran = global_step in self._evaluated_steps
        policy_version = max(0, global_step + 1 - self.config.num_critic_only_steps)

        metrics: dict[str, float] = {}
        for dst_k, src_k in (
            ("eval/reward_mean", "eval/reward_mean"),
            ("eval/pass_frac", "eval/pass_frac"),
            ("eval/strict_pass", "eval/strict_pass"),
            ("eval/num_turns", "eval/num_turns"),
            ("eval/asst_tokens", "eval/asst_tokens"),
            ("train/reward_mean", "rollout/reward"),
            ("train/pass_frac", "rollout/pass_frac"),
            ("train/strict_pass", "rollout/strict_pass"),
            ("train/raw_pass_frac", "rollout/raw_pass_frac"),
            ("train/raw_strict_pass", "rollout/raw_strict_pass"),
            ("train/format_valid", "rollout/format_valid"),
        ):
            val = stats.get(src_k)
            if isinstance(val, int | float) and not isinstance(val, bool):
                metrics[dst_k] = float(val)
        for k, val in stats.items():
            if (
                k.startswith("eval/")
                and k not in metrics
                and isinstance(val, int | float)
                and not isinstance(val, bool)
            ):
                metrics[k] = float(val)

        # When online eval is disabled (or during pure critic warmup), still provide
        # a fallback metric key only if explicitly using train metrics; keep eval/*
        # strictly reserved for actual online evaluation runs.
        payload = {
            "status": "completed",
            "global_step": int(global_step),
            "step_num": int(global_step + 1),
            "version": int(policy_version),
            "epoch": int(meta["epoch"]),
            "epoch_step": int(meta["epoch_step"]),
            "online_eval_enabled": bool(
                getattr(self.config, "online_eval_enabled", True)
            ),
            "online_eval_ran": bool(eval_ran),
            "require_answer_format": self.config.econfig.require_answer_format,
            "checkpoint_name": str(meta["checkpoint_name"]),
            "checkpoint_path": str(meta["checkpoint_path"]),
            "critic_checkpoint_path": meta["critic_checkpoint_path"],
            "metrics": metrics,
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }
        target = ev_dir / f"globalstep{global_step:05d}.json"
        tmp = ev_dir / f".globalstep{global_step:05d}.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
