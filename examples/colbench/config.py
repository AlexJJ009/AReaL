# SPDX-License-Identifier: Apache-2.0
"""Configuration dataclasses for ColBench-Backend online PPO / User-Aware PPO."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from examples.colbench.env import (
    HUMAN_RESPONSE_CHAR_LIMIT,
    VALID_PROMPT_FORMATS,
    VALID_REWARD_MODES,
)
from examples.tau2.user_memory import (
    VALID_USER_LOSS_AGG_MODES,
    VALID_USER_SAMPLING_MODES,
    normalize_user_pool,
)

from areal.api.cli_args import PPOActorConfig, PPOConfig, PPOCriticConfig

PINNED_ACTOR_MODEL = (
    "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
)
PINNED_ACTOR_MODEL_8B = "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
PINNED_ACTOR_MODELS: tuple[str, ...] = (PINNED_ACTOR_MODEL, PINNED_ACTOR_MODEL_8B)

_VAPO_WARMUP_TAGS = {
    "scenario": "scenario",
    "memory_scenario": "ms",
    "memory_scenario_shuffle": "ms-shuffle",
}

_VAPO_MEMORY_CONTROL_PREFIXES = tuple(
    f"{stage}-vapo-{arm}-"
    for stage in ("warmup", "colbench")
    for arm in ("3user-memory", "1user-27b-ms", "3user-ms-shuffle")
)
_VAPO_LOSS_AGG_MODES = frozenset(
    {"none", "batch_turn_sqrt", "turn_sqrt", "turn_mean", "user_bal"}
)

# Empirical Base (Qwen3-4B-Instruct-2507) scores on ColBench-Backend (n=1,000 i.i.d. split):
#   qwen3-4b   : strict_pass=0.4070, pass_frac=0.5387
#   qwen35-4b  : strict_pass=0.2880, pass_frac=0.4106
#   qwen38-27b : strict_pass=0.3460, pass_frac=0.4767
#   Seen-3 avg : strict_pass=0.3470, pass_frac=0.475333 -> 0.4753
EMPIRICAL_BASE_PRIORS: dict[tuple[str, str], float] = {
    ("3user", "pass_frac"): 0.4753,
    ("1user", "pass_frac"): 0.4767,
    ("3user", "strict_pass"): 0.3470,
    ("1user", "strict_pass"): 0.3460,
}
EMPIRICAL_PER_USER_PRIORS: dict[tuple[str, str], float] = {
    ("qwen3-4b", "pass_frac"): 0.5387,
    ("qwen35-4b", "pass_frac"): 0.4106,
    ("qwen38-27b", "pass_frac"): 0.4767,
    ("qwen3-4b", "strict_pass"): 0.4070,
    ("qwen35-4b", "strict_pass"): 0.2880,
    ("qwen38-27b", "strict_pass"): 0.3460,
}


def resolve_empirical_critic_bias_init(econfig: ColBenchEnvConfig) -> float:
    """Compute expected initial reward prior from measured per-user Base scores."""
    rmode = econfig.reward_mode
    pool = normalize_user_pool(econfig.user_pool)
    if pool:
        vals = [
            EMPIRICAL_PER_USER_PRIORS.get(
                (u.name, rmode), EMPIRICAL_BASE_PRIORS[("3user", rmode)]
            )
            for u in pool
        ]
        return round(sum(vals) / len(vals), 4)
    return EMPIRICAL_BASE_PRIORS[("1user", rmode)]


_RESERVED_POLICY_KEY_ENVS = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AREAL_PROXY_SESSION_API_KEY",
    }
)


@dataclass
class ColBenchActorConfig(PPOActorConfig):
    """Actor settings carried unchanged to FSDP workers."""

    per_episode_microbatching: bool = False
    user_adv_norm: bool = False
    center_advantages: bool = True
    align_user_adv_mean: bool = False
    gigpo: bool = False


@dataclass
class ColBenchCriticConfig(PPOCriticConfig):
    """Critic settings carried unchanged to FSDP workers."""

    per_episode_microbatching: bool = False


@dataclass
class ColBenchEnvConfig:
    """Environment, dataset, grading, and user-simulator configuration."""

    train_file: str = field(
        default="/root/phai-data/lgx/datasets/colbench/backend_tasks/train.jsonl",
        metadata={"help": "Path to ColBench-Backend train.jsonl (10,000 tasks)."},
    )
    test_file: str = field(
        default="/root/phai-data/lgx/datasets/colbench/backend_tasks/test.jsonl",
        metadata={
            "help": "Path to ColBench-Backend test.jsonl (first 1,000 tasks used)."
        },
    )
    num_train_tasks: int = field(
        default=10000,
        metadata={"help": "Number of tasks to load from train_file."},
    )
    num_eval_tasks: int = field(
        default=1000,
        metadata={
            "help": "Number of prefix tasks to load from test_file (official slice: 1000)."
        },
    )
    reward_mode: str = field(
        default="pass_frac",
        metadata={
            "help": "RL scalar reward: 'pass_frac' (correct/total in [0,1]) or "
            "'strict_pass' (binary 1.0 iff all unit tests pass)."
        },
    )
    require_answer_format: bool = field(
        default=True,
        metadata={
            "help": "When True, require an explicit uppercase "
            "'I WANT TO ANSWER:' tag on the final turn "
            "or receive 0.0 reward (blocks Turn-10 unformatted draft fallback)."
        },
    )
    prompt_format: str = field(
        default="chat",
        metadata={
            "help": "Agent prompt format: 'chat' (multi-turn ChatML prefix-monotonic) "
            "or 'legacy' (single-turn text completion; evaluation only)."
        },
    )
    max_steps: int = field(
        default=10,
        metadata={"help": "Maximum dialogue rounds per ColBench-Backend episode."},
    )
    max_completion_tokens: int = field(
        default=1024,
        metadata={"help": "Maximum generated tokens per assistant turn."},
    )
    context_window_tokens: int = field(
        default=16384,
        metadata={"help": "Maximum total tokens (prompt + completions) per episode."},
    )
    enable_thinking: bool = field(
        default=False,
        metadata={"help": "Whether the policy chat template enables thinking blocks."},
    )
    human_response_char_limit: int = field(
        default=HUMAN_RESPONSE_CHAR_LIMIT,
        metadata={"help": "Character truncation limit on each user simulator reply."},
    )
    unit_test_timeout: float = field(
        default=5.0,
        metadata={
            "help": "Timeout in seconds for isolated Python unit-test subprocess."
        },
    )
    user_llm: str = field(
        default="openai/Qwen/Qwen3.8-27B-FP8",
        metadata={"help": "Default / single-user / online-eval user simulator model."},
    )
    user_llm_base_url: str = field(
        default="http://127.0.0.1:23000/v1",
        metadata={"help": "OpenAI-compatible base URL for the default user simulator."},
    )
    user_llm_api_key_env: str = field(
        default="TAU2_LOCAL_USER_API_KEY",
        metadata={"help": "Env var holding bearer API key for the user simulator."},
    )
    user_llm_args: dict[str, Any] = field(
        default_factory=lambda: {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 256,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
        metadata={"help": "Sampling arguments sent to the default user simulator."},
    )
    user_pool: list[dict[str, Any]] = field(
        default_factory=list,
        metadata={
            "help": "Optional heterogeneous user simulator pool for multi-user RL."
        },
    )
    user_sampling: str = field(
        default="stratified",
        metadata={
            "help": "Multi-user dispatch policy: 'stratified', 'random', or 'group_mixed'."
        },
    )
    user_llm_num_retries: int = field(
        default=4,
        metadata={"help": "HTTP retry count for user simulator calls."},
    )
    user_llm_request_timeout: float = field(
        default=120.0,
        metadata={"help": "Per-attempt HTTP timeout in seconds for user simulator."},
    )

    def __post_init__(self) -> None:
        if not self.train_file or not str(self.train_file).strip():
            raise ValueError("econfig.train_file must be non-empty")
        if not self.test_file or not str(self.test_file).strip():
            raise ValueError("econfig.test_file must be non-empty")
        if "offline_15k" in str(self.train_file):
            raise ValueError(
                "Refusing offline_15k file in train_file (overlaps test.jsonl[:5000]); "
                "use official backend_tasks/train.jsonl."
            )
        if self.num_train_tasks <= 0:
            raise ValueError("econfig.num_train_tasks must be positive")
        if self.num_eval_tasks <= 0:
            raise ValueError("econfig.num_eval_tasks must be positive")
        if self.reward_mode not in VALID_REWARD_MODES:
            raise ValueError(
                f"Unsupported reward_mode={self.reward_mode!r}, expected one of "
                f"{sorted(VALID_REWARD_MODES)}"
            )
        if not isinstance(self.require_answer_format, bool):
            raise ValueError("econfig.require_answer_format must be a bool")
        if self.prompt_format not in VALID_PROMPT_FORMATS:
            raise ValueError(
                f"Unsupported prompt_format={self.prompt_format!r}, expected one of "
                f"{sorted(VALID_PROMPT_FORMATS)}"
            )
        if self.max_steps <= 0:
            raise ValueError("econfig.max_steps must be positive")
        if not 0 < self.max_completion_tokens <= 4096:
            raise ValueError("econfig.max_completion_tokens must be in [1, 4096]")
        if self.context_window_tokens < 4096:
            raise ValueError("econfig.context_window_tokens must be >= 4096")
        if self.max_completion_tokens >= self.context_window_tokens:
            raise ValueError(
                "econfig.max_completion_tokens must be < context_window_tokens"
            )
        if self.human_response_char_limit <= 0:
            raise ValueError("econfig.human_response_char_limit must be positive")
        if not math.isfinite(self.unit_test_timeout) or self.unit_test_timeout <= 0:
            raise ValueError("econfig.unit_test_timeout must be finite and positive")
        if not self.user_llm or not str(self.user_llm).strip():
            raise ValueError("econfig.user_llm must be non-empty")
        if not self.user_llm_base_url or not str(self.user_llm_base_url).strip():
            raise ValueError("econfig.user_llm_base_url must be non-empty")
        if self.user_llm_api_key_env in _RESERVED_POLICY_KEY_ENVS:
            raise ValueError(
                "econfig.user_llm_api_key_env must not alias a reserved policy key"
            )
        if self.user_sampling not in VALID_USER_SAMPLING_MODES:
            raise ValueError(
                f"Unsupported user_sampling={self.user_sampling!r}, expected one of "
                f"{sorted(VALID_USER_SAMPLING_MODES)}"
            )
        if self.user_pool:
            for entry in normalize_user_pool(self.user_pool):
                if entry.user_llm_api_key_env in _RESERVED_POLICY_KEY_ENVS:
                    raise ValueError(
                        f"user_pool[{entry.name}] api key env must not alias a "
                        "reserved policy key"
                    )
        if self.user_llm_num_retries < 0:
            raise ValueError("econfig.user_llm_num_retries must be non-negative")
        if (
            not math.isfinite(self.user_llm_request_timeout)
            or self.user_llm_request_timeout <= 0
        ):
            raise ValueError(
                "econfig.user_llm_request_timeout must be finite and positive"
            )


@dataclass
class ColBenchPPOConfig(PPOConfig):
    """PPO / User-Aware PPO configuration for ColBench-Backend."""

    actor: ColBenchActorConfig = field(default_factory=ColBenchActorConfig)
    critic: ColBenchCriticConfig | None = None
    econfig: ColBenchEnvConfig = field(default_factory=ColBenchEnvConfig)

    algorithm: str = "ppo"
    vapo_actor_lambda1: bool = False
    vapo_actor_sao: bool = False
    vapo_defer_memory: bool = False
    vapo_memory_init: str = "inherit"  # Only changes the warm-start statistics.
    vapo_scenario_only: bool = False
    vapo_warmup_input: str | None = (
        None  # Explicit change of critic inputs between stages.
    )
    vapo_shuffle_warmup_memory: bool = False
    vapo_no_warmup: bool = False
    experiment_mode: str = "formal"
    train_batch_episodes: int = 128
    effective_episodes: int | None = None
    task_limit: int | None = None
    online_eval_enabled: bool = True
    # Dedicated async evaluation SGLang server co-located on GPU 0 (:30090).
    # When set, online evaluation runs 100% asynchronously in a background thread
    # across all 3 Seen Qwen users without pausing GPU 1..3 training!
    async_eval_policy_url: str | None = "http://127.0.0.1:30090"
    async_eval_policy_model: str = "colbench-eval-policy"
    async_eval_concurrency: int = 48
    async_eval_user_pool: list[dict[str, Any]] = field(default_factory=list)
    max_skipped_tasks_per_epoch: int = 0

    # Value-head initialisation on FSDP2 critic; None auto-calibrates from
    # ColBench empirical Base scores per (user_pool, reward_mode):
    #   pass_frac   -> 0.4753 (3-user) / 0.4767 (1-user 27B)
    #   strict_pass -> 0.3470 (3-user) / 0.3460 (1-user 27B)
    critic_head_bias_init: float | None = None
    critic_head_lr: float | None = None

    # Privileged critic prefix switches (actor never sees these prefixes).
    critic_user_memory: bool = False
    critic_memory_include_user_name: bool = True
    critic_user_scenario: bool = False

    # OnlineUserMemory & User-Aware PPO loss aggregation.
    user_memory_enabled: bool = True
    user_loss_agg_mode: str = "none"
    user_memory_window_long: float = 512.0
    user_memory_window_short: float = 192.0
    user_memory_shrink_n0: float = 10.0
    user_memory_ev_eps: float = 1e-4
    user_memory_lambda_p: float = 1.0
    user_memory_weight_delta: float = 0.5
    user_memory_weight_floor: float = 0.20
    user_memory_weight_tau: float = 0.10
    user_memory_eta_warmup_steps: int = 10
    user_memory_eta_in_denom: bool = False
    user_seq_min_tokens: int = 0
    user_turn_min_tokens: int = 64
    user_ema_len_clip_min: float = 0.5
    user_ema_len_clip_max: float = 2.0
    user_memory_init_path: str | None = None
    user_grad_cosine_freq: int = 10

    @property
    def vapo_joint_critic(self) -> bool:
        return (
            self.algorithm == "vapo"
            and self.critic_user_memory
            and self.critic_user_scenario
            and self.econfig.require_answer_format
            and len(self.econfig.user_pool or []) == 3
        )

    @property
    def vapo_scenario_warmup(self) -> bool:
        return (
            self.vapo_defer_memory
            and self.algorithm == "vapo"
            and self.experiment_mode == "formal"
            and self.econfig.require_answer_format
            and len(self.econfig.user_pool or []) == 3
            and 0 < self.num_critic_only_steps == self.total_train_steps
            and self.critic_user_scenario
            and not self.critic_user_memory
        )

    @property
    def vapo_memory_control(self) -> bool:
        return self.trial_name.startswith(_VAPO_MEMORY_CONTROL_PREFIXES)

    @property
    def vapo_control_suffix(self) -> str:
        """Main-only controls using an MS or Scenario checkpoint."""
        if self.vapo_warmup_input in _VAPO_WARMUP_TAGS:
            return f"-from-{_VAPO_WARMUP_TAGS[self.vapo_warmup_input]}"
        if self.actor.align_user_adv_mean:
            return "-align"
        return ""

    @property
    def vapo_loss_agg_tag(self) -> str:
        """Trial-name tag for VAPO Stage-B loss aggregation."""
        if self.user_loss_agg_mode == "none":
            return ""
        if self.user_loss_agg_mode == "batch_turn_sqrt":
            return f"-btsqrt{self.user_turn_min_tokens}"
        if self.user_loss_agg_mode == "turn_sqrt":
            return f"-tsqrt{self.user_turn_min_tokens}"
        if self.user_loss_agg_mode == "turn_mean":
            return f"-tmean{self.user_turn_min_tokens}"
        if self.user_loss_agg_mode == "user_bal":
            return "-ubal"
        return f"-{self.user_loss_agg_mode}"

    def _validate_vapo_memory_pair(self, warmup: Path) -> None:
        assert self.critic is not None
        warmup = warmup.resolve()
        checkpoint = Path(self.critic.path).resolve()
        if (
            not checkpoint.is_relative_to(warmup / "checkpoints")
            or not checkpoint.match("critic/epoch*globalstep29")
            or checkpoint == Path(self.actor.path).resolve()
            or not self.user_memory_init_path
            or Path(self.user_memory_init_path).resolve()
            != warmup / "user_memory_state.json"
        ):
            raise ValueError(
                f"{self.trial_name} requires the globalstep29 critic and matching memory from {warmup}"
            )

    def _validate_vapo_memory_control(self, root: Path) -> None:
        """Validate dedicated memory warmups and their matched continuations."""
        single = not self.econfig.user_pool
        arm = "1user-27b-ms" if single else "3user-memory"
        if self.vapo_shuffle_warmup_memory:
            arm = "3user-ms-shuffle"
            if not (
                self.vapo_joint_critic
                and self.num_critic_only_steps > 0
                and self.critic_memory_include_user_name
                and self.user_memory_enabled
            ):
                raise ValueError(
                    "vapo_shuffle_warmup_memory requires three-user MS warmup with user names"
                )
        is_8b = (
            self.actor.path == PINNED_ACTOR_MODEL_8B
            or "qwen3-8b" in str(self.actor.path).lower()
        )
        model_tag = "-qwen3-8b" if is_8b else ""
        warmup = f"warmup-vapo-{arm}-colbench-s30-fmt{model_tag}"
        is_warmup = self.num_critic_only_steps > 0
        if is_warmup and self.user_loss_agg_mode != "none":
            raise ValueError(
                f"VAPO warmup {warmup} requires user_loss_agg_mode='none', got {self.user_loss_agg_mode!r}"
            )
        if not is_warmup and self.user_loss_agg_mode not in _VAPO_LOSS_AGG_MODES:
            raise ValueError(
                f"VAPO main trial supports user_loss_agg_mode in {sorted(_VAPO_LOSS_AGG_MODES)}, "
                f"got {self.user_loss_agg_mode!r}"
            )
        loss_tag = "" if is_warmup else self.vapo_loss_agg_tag
        trial = (
            warmup
            if is_warmup
            else f"colbench-vapo-{arm}-w30-fmt{model_tag}-nocenter{loss_tag}"
        )
        if (
            self.trial_name != trial
            or root.name != trial
            or self.algorithm != "vapo"
            or self.experiment_mode != "formal"
            or self.seed != (10042 if is_warmup else 42)
            or self.total_train_steps != (30 if is_warmup else 160)
            or self.num_critic_only_steps != (30 if is_warmup else 0)
            or self.critic_updates_before_actor != 0
            or not self.econfig.require_answer_format
            or self.econfig.reward_mode != "pass_frac"
            or (single and self.econfig.user_llm != ColBenchEnvConfig.user_llm)
            or (not single and len(self.econfig.user_pool) != 3)
            or not self.critic_user_memory
            or self.critic_user_scenario != (single or self.vapo_shuffle_warmup_memory)
            or self.actor.center_advantages != is_warmup
            or self.actor.adv_norm is None
            or self.vapo_actor_lambda1
            or self.vapo_actor_sao
            or self.vapo_defer_memory
            or self.vapo_no_warmup
            or self.vapo_scenario_only
            or self.critic is None
        ):
            raise ValueError(
                f"Expected formal VAPO trial {trial} with a 30-step warmup at seed "
                "10042 or 160 main steps at seed 42 without advantage centering"
            )
        if is_warmup:
            if (
                self.critic.path != self.actor.path
                or self.user_memory_init_path is not None
            ):
                raise ValueError(
                    f"VAPO warmup {trial} requires critic.path == actor.path and empty memory"
                )
        else:
            self._validate_vapo_memory_pair(root.parent / warmup)

    def validate_vapo_critic_controls(self) -> None:
        """Reserve critic trials and enforce their initial states."""
        scenario = "colbench-vapo-3user-scenario-w30-fmt"
        cold = "colbench-vapo-3user-ms-w0-fmt"
        root = Path(self.cluster.fileroot)
        base = "colbench-vapo-3user-ms-w30-fmt-nocenter"
        k_trial = f"{base}-k"
        updates = self.critic_updates_before_actor
        init = self.vapo_memory_init
        if init not in ("inherit", "reset", "pooled"):
            raise ValueError("vapo_memory_init must be inherit, reset or pooled")
        source = self.vapo_warmup_input
        align = self.actor.align_user_adv_mean
        if source is not None and source not in _VAPO_WARMUP_TAGS:
            raise ValueError(
                "vapo_warmup_input must be scenario, memory_scenario or memory_scenario_shuffle"
            )
        if not isinstance(align, bool):
            raise ValueError("actor.align_user_adv_mean must be a bool")
        shuffle = self.vapo_shuffle_warmup_memory
        if not isinstance(shuffle, bool):
            raise ValueError("vapo_shuffle_warmup_memory must be a bool")
        modes = (updates != 0, init != "inherit", source is not None, align, shuffle)
        if sum(modes) > 1:
            raise ValueError(
                "vapo_memory_init, critic_updates_before_actor, vapo_warmup_input, "
                "vapo_shuffle_warmup_memory and align_user_adv_mean cannot be combined"
            )
        suffix = self.vapo_control_suffix
        if init != "inherit" or suffix or (self.algorithm == "vapo" and updates):
            scenario_main = source in ("memory_scenario", "memory_scenario_shuffle")
            single_x = source == "memory_scenario" and not self.econfig.user_pool
            users = "1user-27b" if single_x else "3user"
            alternate_seed = (
                (source == "memory_scenario" or align)
                and not single_x
                and self.seed == 43
            )
            if suffix:
                prefix = (
                    f"colbench-vapo-{users}-scenario-w30-fmt"
                    if scenario_main
                    else base.removesuffix("-nocenter")
                )
                trial = (
                    prefix
                    + ("-seed43" if alternate_seed else "")
                    + "-nocenter"
                    + suffix
                )
                option = "align_user_adv_mean" if align else "vapo_warmup_input"
            elif init != "inherit":
                trial, option = f"{base}-{init}", "vapo_memory_init"
            else:
                trial, option = f"{k_trial}{updates}", "critic_updates_before_actor"
            if (
                self.trial_name != trial
                or root.name != trial
                or self.algorithm != "vapo"
                or self.experiment_mode != "formal"
                or (self.seed != 42 and not alternate_seed)
                or self.total_train_steps != 160
                or self.num_critic_only_steps != 0
                or self.econfig.reward_mode != "pass_frac"
                or not self.econfig.require_answer_format
                or (not single_x and len(self.econfig.user_pool or []) != 3)
                or (single_x and self.econfig.user_llm != ColBenchEnvConfig.user_llm)
                or self.actor.center_advantages
                or self.actor.user_adv_norm
                or self.actor.adv_norm is None
                or self.vapo_actor_lambda1
                or self.vapo_actor_sao
                or self.vapo_scenario_only != scenario_main
                or not self.critic_user_scenario
                or self.critic_user_memory == scenario_main
                or self.vapo_no_warmup
                or self.vapo_defer_memory
                or self.critic is None
                or (not updates and not self.user_memory_enabled)
                or (
                    not updates
                    and self.critic_user_memory
                    and not self.critic_memory_include_user_name
                )
            ):
                raise ValueError(
                    f"{option} requires {trial} with 160 formal main steps at "
                    "the matching seed, matching critic inputs and no other ablations"
                )
            warmup_tag = _VAPO_WARMUP_TAGS[source] if source else "ms"
            warmup = root.parent / f"warmup-vapo-{users}-{warmup_tag}-colbench-s30-fmt"
            if scenario_main:
                self._validate_scenario_checkpoint(warmup)
            else:
                self._validate_vapo_memory_pair(warmup)
            return
        reserved = (
            f"{base}-align",
            "colbench-vapo-3user-ms-w30-fmt-seed43-nocenter-align",
            f"{base}-from-scenario",
            f"{scenario}-nocenter-from-ms",
            f"{scenario}-seed43-nocenter-from-ms",
            "colbench-vapo-1user-27b-scenario-w30-fmt-nocenter-from-ms",
        )
        if self.trial_name.startswith(reserved) or root.name.startswith(reserved):
            raise ValueError(
                "Reserved VAPO trial requires matching warmup or alignment option"
            )
        if self.trial_name.startswith(k_trial) or root.name.startswith(k_trial):
            raise ValueError("Reserved VAPO trial requires critic_updates_before_actor")
        init_trials = (f"{base}-reset", f"{base}-pooled")
        if self.trial_name.startswith(init_trials) or root.name.startswith(init_trials):
            raise ValueError("Reserved VAPO trial requires matching vapo_memory_init")
        if (
            shuffle
            or self.vapo_memory_control
            or root.name.startswith(_VAPO_MEMORY_CONTROL_PREFIXES)
        ):
            self._validate_vapo_memory_control(root)
            return
        if not (self.vapo_scenario_only or self.vapo_no_warmup):
            if self.trial_name.startswith((scenario, cold)) or root.name.startswith(
                (scenario, cold)
            ):
                raise ValueError(
                    "Reserved VAPO trial requires vapo_scenario_only or vapo_no_warmup"
                )
            return

        trial = scenario if self.vapo_scenario_only else cold
        if self.seed != 42:
            trial += f"-seed{self.seed}"
        if not self.actor.center_advantages:
            trial += "-nocenter"
        if (
            self.vapo_scenario_only
            and self.vapo_no_warmup
            or self.seed < 0
            or self.trial_name != trial
            or root.name != trial
            or self.algorithm != "vapo"
            or self.experiment_mode != "formal"
            or self.total_train_steps != 160
            or self.num_critic_only_steps != 0
            or not self.econfig.require_answer_format
            or len(self.econfig.user_pool) != 3
            or self.vapo_defer_memory
            or self.vapo_actor_lambda1
            or self.vapo_actor_sao
            or (
                self.actor.center_advantages
                and (
                    not self.vapo_scenario_only
                    or self.seed != 42
                    or self.econfig.reward_mode != "pass_frac"
                )
            )
            or self.actor.adv_norm is None
            or self.critic is None
            or not self.critic_user_scenario
            or self.critic_user_memory != self.vapo_no_warmup
            or self.user_memory_init_path is not None
        ):
            raise ValueError(
                f"Expected formal three-user format-gated VAPO trial {trial} with "
                "160 main steps, no memory initialization and no other ablations"
            )
        if self.vapo_no_warmup:
            if self.critic.path != self.actor.path:
                raise ValueError("vapo_no_warmup requires critic.path == actor.path")
        else:
            self._validate_scenario_checkpoint(
                root.parent / "warmup-vapo-3user-scenario-colbench-s30-fmt"
            )

    def _validate_scenario_checkpoint(self, warmup: Path) -> None:
        assert self.critic is not None
        warmup = warmup.resolve()
        checkpoint = Path(self.critic.path).resolve()
        if (
            not checkpoint.is_relative_to(warmup / "checkpoints")
            or not checkpoint.match("critic/epoch*globalstep29")
            or checkpoint == Path(self.actor.path).resolve()
            or self.user_memory_init_path is not None
        ):
            raise ValueError(
                f"vapo_scenario_only requires the globalstep29 critic from {warmup} without memory"
            )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.algorithm not in ("ppo", "grpo", "gigpo", "vapo"):
            raise ValueError(
                "ColBenchPPOConfig supports algorithm in ('ppo', 'grpo', 'gigpo', 'vapo'), "
                f"got {self.algorithm!r}"
            )
        if self.experiment_mode not in ("formal", "qualification"):
            raise ValueError(
                f"experiment_mode must be 'formal' or 'qualification', got {self.experiment_mode!r}"
            )
        if self.train_batch_episodes <= 0:
            raise ValueError("train_batch_episodes must be positive")
        if self.user_loss_agg_mode not in VALID_USER_LOSS_AGG_MODES:
            raise ValueError(
                f"Unsupported user_loss_agg_mode={self.user_loss_agg_mode!r}, "
                f"expected one of {sorted(VALID_USER_LOSS_AGG_MODES)}"
            )
        if (
            isinstance(self.user_seq_min_tokens, bool)
            or not isinstance(self.user_seq_min_tokens, int)
            or self.user_seq_min_tokens < 0
        ):
            raise ValueError("user_seq_min_tokens must be a non-negative integer")
        if (
            isinstance(self.user_turn_min_tokens, bool)
            or not isinstance(self.user_turn_min_tokens, int)
            or self.user_turn_min_tokens < 0
        ):
            raise ValueError("user_turn_min_tokens must be a non-negative integer")
        if (
            isinstance(self.user_ema_len_clip_min, bool)
            or isinstance(self.user_ema_len_clip_max, bool)
            or not math.isfinite(float(self.user_ema_len_clip_min))
            or not math.isfinite(float(self.user_ema_len_clip_max))
            or float(self.user_ema_len_clip_min) <= 0.0
            or float(self.user_ema_len_clip_min) > 1.0
            or float(self.user_ema_len_clip_max) < 1.0
        ):
            raise ValueError(
                "user_ema_len_clip_min/max must satisfy "
                "0 < user_ema_len_clip_min <= 1.0 <= user_ema_len_clip_max"
            )
        if (
            isinstance(self.user_grad_cosine_freq, bool)
            or not isinstance(self.user_grad_cosine_freq, int)
            or self.user_grad_cosine_freq < 0
        ):
            raise ValueError("user_grad_cosine_freq must be a non-negative integer")
        if not isinstance(self.actor.center_advantages, bool):
            raise ValueError("actor.center_advantages must be a bool")
        if not isinstance(self.actor.user_adv_norm, bool):
            raise ValueError("actor.user_adv_norm must be a bool")
        self.actor.gigpo = self.algorithm == "gigpo"
        if self.algorithm in ("grpo", "gigpo") and self.critic is not None:
            raise ValueError("ColBench GRPO requires critic=None")
        if self.algorithm == "vapo" and self.critic is None:
            raise ValueError("ColBench VAPO requires a learned scalar critic")
        self.validate_vapo_critic_controls()
        if (
            (
                (self.critic_user_memory or self.critic_user_scenario)
                and not self.vapo_joint_critic
                and not self.vapo_scenario_warmup
                and not self.vapo_scenario_only
                and not self.vapo_memory_control
            )
            or (
                self.user_loss_agg_mode != "none"
                and not (
                    (
                        self.vapo_memory_control
                        or (self.vapo_joint_critic and not self.actor.center_advantages)
                    )
                    and self.num_critic_only_steps == 0
                )
            )
            or self.actor.user_adv_norm
            or (self.critic_updates_before_actor > 0 and not self.vapo_joint_critic)
        ):
            if self.algorithm != "ppo" or self.critic is None:
                raise ValueError(
                    "critic_user_memory, critic_user_scenario, user_loss_agg_mode, "
                    "actor.user_adv_norm, and critic_updates_before_actor require "
                    "algorithm='ppo' with a critic, except for approved "
                    "format-gated VAPO critic trials"
                )
        if self.num_critic_only_steps > 0:
            if self.algorithm not in ("ppo", "vapo") or self.critic is None:
                raise ValueError(
                    "critic warmup (num_critic_only_steps > 0) requires "
                    "algorithm in ('ppo', 'vapo') with a critic"
                )
        for name in (
            "user_memory_window_long",
            "user_memory_window_short",
            "user_memory_shrink_n0",
            "user_memory_ev_eps",
            "user_memory_weight_delta",
            "user_memory_weight_tau",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.user_memory_window_short > self.user_memory_window_long:
            raise ValueError(
                "user_memory_window_short cannot exceed user_memory_window_long"
            )
        if (
            isinstance(self.user_memory_weight_floor, bool)
            or not math.isfinite(self.user_memory_weight_floor)
            or not 0.0 <= self.user_memory_weight_floor < 1.0
        ):
            raise ValueError("user_memory_weight_floor must be finite and in [0, 1)")
        if (
            isinstance(self.async_eval_concurrency, bool)
            or not isinstance(self.async_eval_concurrency, int)
            or self.async_eval_concurrency <= 0
        ):
            raise ValueError("async_eval_concurrency must be a positive integer")
        if self.async_eval_user_pool:
            normalize_user_pool(self.async_eval_user_pool)
        if self.critic_head_bias_init is None:
            self.critic_head_bias_init = resolve_empirical_critic_bias_init(
                self.econfig
            )
        if (
            isinstance(self.critic_head_bias_init, bool)
            or not math.isfinite(self.critic_head_bias_init)
            or not 0.0 < self.critic_head_bias_init < 1.0
        ):
            raise ValueError("critic_head_bias_init must be finite and in (0, 1)")
