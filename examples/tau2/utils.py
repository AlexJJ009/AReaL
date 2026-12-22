"""Utilities for Tau2 benchmark training with AReaL."""

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import tau2.utils.llm_utils
import yaml
from litellm import completion_cost
from litellm.main import ModelResponse
from loguru import logger
from pydantic import BaseModel
from tau2.data_model.message import Message
from tau2.data_model.simulation import RewardInfo
from tau2.data_model.tasks import Task

from areal.api.cli_args import PPOActorConfig, PPOCriticConfig
from areal.trainer.async_eval import AsyncEvalPPOConfig
from areal.trainer.rollout_batch import FiniteEpochBatcher  # noqa: F401

_POLICY_SESSION_KEY_ENV_NAMES = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AREAL_PROXY_SESSION_API_KEY",
    }
)


def trajectory_record_dir(root: str | Path, source_id: str) -> Path:
    """Per-episode directory holding one JSON record per attempt."""

    return Path(root) / source_id.replace("/", "_")


@dataclass
class Tau2EnvConfig:
    """Environment configuration for Tau2 benchmark."""

    domain: str = field(
        default="airline",
        metadata={
            "help": "The tau2 domain name, e.g., 'retail', 'airline', 'telecom'."
        },
    )
    max_steps: int = field(
        default=100, metadata={"help": "Maximum number of steps per episode."}
    )
    add_thinking_tool: bool = field(
        default=False, metadata={"help": "Whether to add a thinking tool."}
    )
    enable_thinking: bool = field(
        default=False,
        metadata={"help": "Whether the policy chat template enables thinking."},
    )
    context_window_tokens: int = field(
        default=32768,
        metadata={"help": "Total rendered prompt plus completion token budget."},
    )
    max_completion_tokens: int = field(
        default=4096,
        metadata={"help": "Maximum tokens for one assistant response."},
    )
    solo_mode: bool = field(
        default=False, metadata={"help": "Whether to use solo mode."}
    )
    user_llm_base_url: str | None = field(
        default=None,
        metadata={"help": "The base URL of the user LLM."},
    )
    user_llm: str | None = field(
        default=None,
        metadata={"help": "The user LLM to use, default to the gpt-4.1 model."},
    )
    user_llm_api_key_env: str = field(
        default="DEEPSEEK_API_KEY",
        metadata={"help": "Environment variable containing the user LLM API key."},
    )
    user_llm_args: dict | None = field(
        default=None, metadata={"help": "The arguments for the user LLM."}
    )
    user_llm_num_retries: int = field(
        default=8,
        metadata={"help": "Maximum retries for one user-simulator request."},
    )
    user_pool: list[dict] = field(
        default_factory=list,
        metadata={
            "help": "Optional heterogeneous user simulator pool for multi-user RL. "
            "Each entry defines name, user_llm, user_llm_base_url, "
            "user_llm_api_key_env, and optional user_llm_args."
        },
    )
    user_sampling: str = field(
        default="stratified",
        metadata={
            "help": "Multi-user dispatch policy: 'stratified' (1/K interleaved "
            "with cross-epoch rotation) or 'random'."
        },
    )
    nl_judge_llm: str | None = field(
        default=None,
        metadata={"help": "NL-assertion judge model; unset reuses the user LLM."},
    )
    nl_judge_llm_base_url: str | None = field(
        default=None, metadata={"help": "Base URL of the independent NL judge."}
    )
    nl_judge_llm_api_key_env: str = field(
        default="DEEPSEEK_API_KEY",
        metadata={"help": "Environment variable containing the NL judge API key."},
    )
    nl_judge_llm_args: dict | None = field(
        default=None,
        metadata={"help": "NL judge arguments; temperature defaults to zero."},
    )
    nl_judge_llm_num_retries: int = field(
        default=8, metadata={"help": "Maximum retries for one NL judge request."}
    )
    user_llm_request_timeout: float = field(
        default=120.0, metadata={"help": "Timeout in seconds for one user API attempt."}
    )
    nl_judge_llm_request_timeout: float = field(
        default=120.0,
        metadata={"help": "Timeout in seconds for one judge API attempt."},
    )
    api_retry_budget_seconds: float = field(
        default=600.0,
        metadata={"help": "Total request retry budget, including backoff."},
    )
    quota_breaker_threshold: int = field(
        default=3,
        metadata={"help": "Quota errors in the window before stopping the run."},
    )
    quota_breaker_window_seconds: float = field(
        default=300.0, metadata={"help": "Sliding quota-error window in seconds."}
    )
    _quota_breaker_state_path: str | None = field(
        default=None,
        metadata={"help": "Internal shared state path, unique per run invocation."},
    )
    benchmark_variant: str = field(
        default="official",
        metadata={
            "help": "'official' (tau2-bench b7ea907) or 'fixed' (upstream fixes, "
            "see examples/tau2/benchmark_variant.py). TAU2_DATA_DIR must match."
        },
    )
    turn_discount: float = field(
        default=1.0, metadata={"help": "Discount factor for turn-based learning."}
    )
    invalid_format_penalty: float = field(
        default=0.1, metadata={"help": "Penalty for invalid format in completions."}
    )

    def __post_init__(self) -> None:
        if self.domain not in ("airline", "retail", "telecom", "mixed"):
            raise ValueError(f"Unsupported τ² domain: {self.domain}")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.context_window_tokens != 32768:
            raise ValueError("The τ² SAO experiment requires a 32768-token context")
        if not 0 < self.max_completion_tokens <= 4096:
            raise ValueError("max_completion_tokens must be in [1, 4096]")
        if self.user_llm_api_key_env in _POLICY_SESSION_KEY_ENV_NAMES:
            raise ValueError(
                "user_llm_api_key_env must not alias a policy proxy session key"
            )
        if self.user_sampling not in ("stratified", "random", "group_mixed"):
            raise ValueError(f"Unsupported user_sampling: {self.user_sampling}")
        if self.user_pool:
            from examples.tau2.user_memory import normalize_user_pool

            for entry in normalize_user_pool(self.user_pool):
                if entry.user_llm_api_key_env in _POLICY_SESSION_KEY_ENV_NAMES:
                    raise ValueError(
                        "user_pool entry user_llm_api_key_env must not alias a "
                        "policy proxy session key"
                    )
        if self.benchmark_variant not in ("official", "fixed"):
            raise ValueError(f"Unknown benchmark_variant: {self.benchmark_variant}")
        if self.user_llm_num_retries < 0:
            raise ValueError("user_llm_num_retries must be non-negative")
        if self.nl_judge_llm_api_key_env in _POLICY_SESSION_KEY_ENV_NAMES:
            raise ValueError(
                "nl_judge_llm_api_key_env must not alias a policy proxy session key"
            )
        if self.nl_judge_llm_num_retries < 0:
            raise ValueError("nl_judge_llm_num_retries must be non-negative")
        if self.quota_breaker_threshold < 1:
            raise ValueError("quota_breaker_threshold must be positive")
        for name in (
            "user_llm_request_timeout",
            "nl_judge_llm_request_timeout",
            "api_retry_budget_seconds",
            "quota_breaker_window_seconds",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def nl_judge_metadata(econfig: Tau2EnvConfig) -> dict:
    """Effective judge route for manifests and episodes, without credentials."""

    configured = bool(econfig.nl_judge_llm)
    model = econfig.nl_judge_llm if configured else econfig.user_llm
    base_url = (
        econfig.nl_judge_llm_base_url if configured else econfig.user_llm_base_url
    )
    return {
        "model": model if not model or "/" in model else f"openai/{model}",
        "base_url_host": urlsplit(base_url or "").hostname,
        "source": "configured" if configured else "user_fallback",
    }


@dataclass
class Tau2ActorConfig(PPOActorConfig):
    """Actor settings carried unchanged to FSDP workers."""

    # FSDP only: keep each episode in its own microbatch under the token cap.
    per_episode_microbatching: bool = False
    user_adv_norm: bool = False
    center_advantages: bool = True
    gigpo: bool = False


@dataclass
class Tau2CriticConfig(PPOCriticConfig):
    """Critic settings carried unchanged to FSDP workers."""

    # FSDP only: applies to values, loss evaluation and gradient computation.
    per_episode_microbatching: bool = False


def validate_user_td_settings(
    *,
    train_user_boundary_values: bool,
    user_td_beta: float | None,
    user_boundary_detector: str | None,
    user_td_beta_flagged: float,
    algorithm: str,
) -> None:
    """Shared example/workflow validation without constructing trainer configs."""
    if not isinstance(train_user_boundary_values, bool):
        raise ValueError("train_user_boundary_values must be a bool (user_td)")
    beta = 1.0 if user_td_beta is None else user_td_beta
    for name, value in (
        ("user_td_beta", beta),
        ("user_td_beta_flagged", user_td_beta_flagged),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be finite and in [0, 1]")
    if user_boundary_detector is not None:
        if user_boundary_detector != "u1":
            raise ValueError("user_boundary_detector currently supports only 'u1'")
        if not train_user_boundary_values:
            raise ValueError(
                "user_boundary_detector requires train_user_boundary_values"
            )
        if user_td_beta is not None:
            raise ValueError(
                "user_td_beta and user_boundary_detector are mutually exclusive"
            )
    if beta < 1 and not train_user_boundary_values:
        raise ValueError("user_td_beta < 1 requires train_user_boundary_values")
    if (train_user_boundary_values or beta != 1) and algorithm not in (
        "ppo",
        "sao",
    ):
        raise ValueError(
            "user_td settings require ppo or sao; critic-only is unsupported"
        )


@dataclass
class Tau2PPOConfig(AsyncEvalPPOConfig):
    """PPO configuration with Tau2-specific settings."""

    actor: Tau2ActorConfig = field(default_factory=Tau2ActorConfig)
    critic: Tau2CriticConfig | None = None
    econfig: Tau2EnvConfig = field(default_factory=Tau2EnvConfig)
    # OmegaConf structured configs cannot materialize ``Literal`` annotations
    # in the AReaL version used by the launcher, so validate the enum here.
    algorithm: str = "grpo"
    domains: list[str] = field(default_factory=lambda: ["airline"])
    # Optional evaluation domain override; empty inherits ``domains``.
    eval_domains: list[str] = field(default_factory=list)
    train_batch_episodes: int | None = None
    effective_episodes: int | None = None
    domain_effective_episodes: dict[str, int] = field(default_factory=dict)
    dynamic_group_filter: bool = False
    episode_timeout_seconds: float = 600.0
    # Evaluation wall clock, applied as `tau2 run --timeout`: a TIMEOUT episode is
    # scored 0 and counted.
    eval_episode_timeout_seconds: float = 1800.0
    # Enable prefix caching only on the dedicated checkpoint evaluation server.
    eval_enable_radix_cache: bool = False
    # Save checkpoints for later evaluation without allocating an online eval GPU.
    offline_eval_only: bool = False
    experiment_mode: str = "qualification"
    critic_dev_fraction: float = 0.2
    critic_tasks_per_domain: int | None = None
    critic_rollouts_per_task: int = 1
    # Critic fitting only: a task pack (examples/tau2/task_pack.py) whose tasks
    # are trained before the official train split in every epoch.
    critic_task_pack: str | None = None
    # SAO pack wrapper only: combine these tasks with the official train split.
    train_task_pack: str | None = None
    # PPO-matched policy recipes: packs plus official fixed Airline/Retail train.
    train_task_packs: list[str] = field(default_factory=list)
    samples_per_task_per_epoch: int = 1
    # ADR-0012 backbone critic initialisation (matched policies and critic-head): bias
    # init (the expected success rate) and head learning rate (None: critic lr).
    critic_head_bias_init: float | None = None
    # Train exact post-agent values and optionally attenuate user-transition TD.
    train_user_boundary_values: bool = False
    # None preserves effective legacy beta=1 while detecting an explicitly
    # supplied legacy beta (including 1) together with the detector mode.
    user_td_beta: float | None = None
    # u1 detects confirmation+STOP only on failed episodes; None keeps legacy behavior.
    user_boundary_detector: str | None = None
    # In [0, 1], used only at flagged user boundaries; all others use beta=1.
    user_td_beta_flagged: float = 0.0
    # PPO only: prepend the simulator scenario to critic inputs, never actor inputs.
    critic_user_scenario: bool = False
    # PPO only: prepend online per-user memory statistics to critic inputs only.
    # Independent from critic_user_scenario so both can be ablated in a 2x2 grid.
    critic_user_memory: bool = False
    critic_memory_include_user_name: bool = True
    # Online User Memory & User-Aware PPO loss aggregation (Methods 1 / 2 / 3).
    user_memory_enabled: bool = False
    user_loss_agg_mode: str = "none"
    user_memory_window_long: float = 200.0
    user_memory_window_short: float = 32.0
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
    user_grad_cosine_freq: int = 0
    # Past-epoch terminal R-U variance weights PPO policy advantages only.
    user_reliability_weight: bool = False
    user_reliability_shrink_k: float = 2.0
    user_reliability_warmup_epochs: int = 2
    critic_head_lr: float | None = None
    # Episode attempts after the first, as `tau2 run --max-retries` (default 3).
    infra_retries: int = 3
    # A group that lost members after retries trains on the survivors when at
    # least this many remain (None: half the group, rounded up); a smaller group
    # is replayed once at the end of the epoch.
    min_usable_group_size: int | None = None
    # Inputs whose end-of-epoch replay is rejected again are skipped; more than
    # this many in one epoch aborts training.
    max_skipped_tasks_per_epoch: int = 2
    task_limit: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_user_td_split()
        if self.algorithm not in ("grpo", "gigpo", "sao", "critic", "ppo", "vapo"):
            raise ValueError(f"Unsupported τ² algorithm: {self.algorithm}")
        self.actor.gigpo = self.algorithm == "gigpo"
        if self.algorithm in ("grpo", "gigpo") and self.critic is not None:
            raise ValueError(f"{self.algorithm} requires critic=None")
        if self.algorithm == "vapo" and self.critic is None:
            raise ValueError("VAPO requires a learned scalar critic")
        if (
            isinstance(self.samples_per_task_per_epoch, bool)
            or not isinstance(self.samples_per_task_per_epoch, int)
            or self.samples_per_task_per_epoch < 1
        ):
            raise ValueError("samples_per_task_per_epoch must be a positive integer")
        if self.episode_timeout_seconds <= 0:
            raise ValueError("episode_timeout_seconds must be positive")
        if self.eval_episode_timeout_seconds <= 0:
            raise ValueError("eval_episode_timeout_seconds must be positive")
        if self.experiment_mode not in ("qualification", "tune", "formal"):
            raise ValueError("experiment_mode must be qualification, tune or formal")
        if self.infra_retries < 0 or self.critic_rollouts_per_task < 1:
            raise ValueError("infra_retries must be non-negative and rollouts positive")
        if self.max_skipped_tasks_per_epoch < 0:
            raise ValueError("max_skipped_tasks_per_epoch must be non-negative")
        if self.min_usable_group_size is not None and not (
            1 <= self.min_usable_group_size <= self.gconfig.n_samples
        ):
            raise ValueError("min_usable_group_size must be in [1, gconfig.n_samples]")

    def validate_user_td_split(self) -> None:
        """Validate opt-in user-boundary settings, including structured loading."""
        if not isinstance(self.user_reliability_weight, bool):
            raise ValueError("user_reliability_weight must be a bool")
        if self.user_reliability_weight:
            if (
                self.algorithm != "ppo"
                or self.critic is None
                or not self.train_user_boundary_values
            ):
                raise ValueError(
                    "user_reliability_weight requires PPO, a critic and train_user_boundary_values"
                )
            if (
                not math.isfinite(self.user_reliability_shrink_k)
                or self.user_reliability_shrink_k < 0
            ):
                raise ValueError(
                    "user_reliability_shrink_k must be finite and non-negative"
                )
            if (
                isinstance(self.user_reliability_warmup_epochs, bool)
                or not isinstance(self.user_reliability_warmup_epochs, int)
                or self.user_reliability_warmup_epochs < 0
            ):
                raise ValueError(
                    "user_reliability_warmup_epochs must be a non-negative integer"
                )
        if not isinstance(self.critic_user_scenario, bool):
            raise ValueError("critic_user_scenario must be a bool")
        if self.critic_user_scenario:
            if self.algorithm not in ("ppo", "vapo") or self.critic is None:
                raise ValueError(
                    "critic_user_scenario requires PPO or VAPO with a critic"
                )
            if self.user_boundary_detector is not None:
                raise ValueError(
                    "critic_user_scenario and user_boundary_detector are mutually exclusive"
                )
        from examples.tau2.user_memory import VALID_USER_LOSS_AGG_MODES

        if not isinstance(self.critic_user_memory, bool):
            raise ValueError("critic_user_memory must be a bool")
        if not isinstance(self.critic_memory_include_user_name, bool):
            raise ValueError("critic_memory_include_user_name must be a bool")
        if not isinstance(self.user_memory_enabled, bool):
            raise ValueError("user_memory_enabled must be a bool")
        if not isinstance(self.user_memory_eta_in_denom, bool):
            raise ValueError("user_memory_eta_in_denom must be a bool")
        if self.user_loss_agg_mode not in VALID_USER_LOSS_AGG_MODES:
            raise ValueError(
                f"Unsupported user_loss_agg_mode={self.user_loss_agg_mode!r}, "
                f"expected one of {sorted(VALID_USER_LOSS_AGG_MODES)}"
            )
        if not isinstance(self.actor.user_adv_norm, bool):
            raise ValueError("actor.user_adv_norm must be a bool")
        if not isinstance(self.actor.center_advantages, bool):
            raise ValueError("actor.center_advantages must be a bool")
        if self.actor.user_adv_norm and (
            self.algorithm != "ppo" or self.critic is None
        ):
            raise ValueError("actor.user_adv_norm requires PPO with a critic")
        if (self.critic_user_memory or self.user_loss_agg_mode != "none") and (
            self.algorithm not in ("ppo", "vapo") or self.critic is None
        ):
            raise ValueError(
                "critic_user_memory and user_loss_agg_mode require PPO or VAPO with a critic"
            )
        if self.user_loss_agg_mode != "none" and self.user_reliability_weight:
            raise ValueError(
                "user_loss_agg_mode and user_reliability_weight are mutually exclusive"
            )
        for name in (
            "user_memory_window_long",
            "user_memory_window_short",
            "user_memory_ev_eps",
            "user_memory_weight_delta",
            "user_memory_weight_tau",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "user_memory_shrink_n0",
            "user_memory_lambda_p",
            "user_memory_weight_floor",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.user_loss_agg_mode in ("user_high_sr", "user_dro"):
            n_pool = len(self.econfig.user_pool) if self.econfig.user_pool else 0
            if n_pool > 1 and self.user_memory_weight_floor * n_pool >= 1.0:
                raise ValueError(
                    f"user_memory_weight_floor={self.user_memory_weight_floor} * "
                    f"len(user_pool)={n_pool} must be < 1.0"
                )
        if (
            isinstance(self.user_memory_eta_warmup_steps, bool)
            or not isinstance(self.user_memory_eta_warmup_steps, int)
            or self.user_memory_eta_warmup_steps < 0
        ):
            raise ValueError(
                "user_memory_eta_warmup_steps must be a non-negative integer"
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
        if (
            self.user_memory_init_path is not None
            and not str(self.user_memory_init_path).strip()
        ):
            raise ValueError("user_memory_init_path must be a non-empty path or None")
        validate_user_td_settings(
            train_user_boundary_values=self.train_user_boundary_values,
            user_td_beta=self.user_td_beta,
            user_boundary_detector=self.user_boundary_detector,
            user_td_beta_flagged=self.user_td_beta_flagged,
            algorithm=self.algorithm,
        )

    def resolve_min_usable_group_size(self) -> int:
        if self.min_usable_group_size is not None:
            return self.min_usable_group_size
        return math.ceil(self.gconfig.n_samples / 2)


# Configure loguru logger for tau2-bench package
# This runs at import time, so workers will also have this configuration
logger.remove()
# Log to stderr by default, will be captured by the worker's log system
logger.add(sys.stderr, level="INFO", format="{time} {level} {message}")


def _get_response_cost_silent(response: ModelResponse) -> float:
    """Get cost from response, silently returning 0.0 for unmapped models.

    This is a patched version of tau2.utils.llm_utils.get_response_cost that
    suppresses the error log when LiteLLM doesn't have pricing info for a model
    (e.g., self-hosted models like 'openai/self-hosted-Qwen2.5-72B').

    The original function logs an error via logger.error(e) which is noisy.
    This version silently returns 0.0 for unmapped models.
    """
    # Parse fine-tuned model names (reuse tau2's helper)
    response.model = tau2.utils.llm_utils._parse_ft_model_name(response.model)
    try:
        cost = completion_cost(completion_response=response)
    except Exception:
        # Silently return 0.0 for unmapped models (e.g., self-hosted models)
        return 0.0
    return cost


# Patch tau2.utils.llm_utils.get_response_cost with our silent version
tau2.utils.llm_utils.get_response_cost = _get_response_cost_silent


class Tau2RunInfo(BaseModel):
    """Information about a Tau2 simulation run."""

    reward: float
    agent_time: list[float]
    user_time: list[float]
    messages: list[Message]
    task: Task
    reward_info: RewardInfo | None = None
    error: str | None = None
    error_type: str | None = None
    terminated: bool = True
    truncated: bool = False
    stop_reason: str | None = None

    def __str__(self):
        s = f"[REWARD]: {self.reward}\n\n"
        s += "[TASK]\n"
        s += yaml.dump(self.task.model_dump()) + "\n"
        if self.reward_info:
            s += "[REWARD_INFO]\n"
            s += yaml.dump(self.reward_info.model_dump()) + "\n"
        s += f"[TURNS COUNT]: {len(self.messages)}\n"
        s += "[MESSAGES]\n"
        for message in self.messages:
            turn_idx = message.turn_idx
            role = message.role
            content = message.content or ""
            usage = getattr(message, "usage", {})
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                content += "\n[TOOL_CALLS]\n"
                content += yaml.dump(
                    [tool_call.model_dump() for tool_call in tool_calls]
                )
            s += f"[{turn_idx}][{role}]: {content}\n"
            if usage:
                s += f"[{turn_idx}][{role}][USAGE]: {yaml.dump(usage)}\n"
        if len(self.agent_time):
            s += f"[AGENT_TIME]: total {sum(self.agent_time)}, avg {sum(self.agent_time) / len(self.agent_time)}\n"
        if len(self.user_time):
            s += f"[USER_TIME]: total {sum(self.user_time)}, avg {sum(self.user_time) / len(self.user_time)}\n"
        if self.error:
            s += f"[ERROR]: {self.error}\n"
        return s
