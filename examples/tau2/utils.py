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
from areal.selfcheck.schema import PROMPT_VERSIONS, V5_VERSIONS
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
    # Past-epoch terminal R-U variance weights PPO policy advantages only.
    user_reliability_weight: bool = False
    user_reliability_shrink_k: float = 2.0
    user_reliability_warmup_epochs: int = 2
    # Post-task self-check. After an episode ends and its reward is fixed, an
    # external scorer model (an OpenAI-compatible endpoint, like the user
    # simulator) reports user-side events as JSON; a lookup turns them into
    # Q_i and omega_i = stopgrad(Q_i) scales only that trajectory's policy
    # surrogate loss. The scorer request never passes through the policy proxy
    # session, so its tokens never enter the actor loss, the GAE or the token
    # count.
    selfcheck: bool = False
    # "full" re-serialises the transcript with [#n] ids so events can be
    # located; "lite" sends the episode's own system+tools+turns with the
    # instruction appended, so the scorer sees no ids.
    selfcheck_variant: str = "full"
    # "trajectory" applies one omega_i to the whole episode. "turn" applies
    # omega_it over message ranges and needs variant="full".
    selfcheck_weighting: str = "trajectory"
    # The model reads English; the Chinese templates exist for review only.
    selfcheck_language: str = "en"
    # Completion cap. The scorer is a thinking model: at 4096, 46% of replies
    # were invalid, and an invalid reply falls back to Q=1.0. Every 27B
    # measurement used 16384.
    selfcheck_max_tokens: int = 16384
    # One of areal.selfcheck.schema.PROMPT_VERSIONS; 4.3 shows the scorer the
    # user simulator's script and needs every task to carry a user_scenario.
    selfcheck_prompt_version: str = "4.3"
    # Scorer endpoint; both required when selfcheck is on. The model name is
    # not pinned: the returned name is logged instead.
    selfcheck_model: str | None = None
    selfcheck_base_url: str | None = None
    # Name of the environment variable holding the scorer key, never the key.
    selfcheck_api_key_env: str = "SELFCHECK_API_KEY"
    # Decoding, as in the offline v4.3 runs: greedy first attempt under the
    # grammar-compilable JSON schema, then resample while the reply does not
    # parse. Retries need a temperature above 0: at 0 the server reproduces
    # the same reply, so a retry would be a replay.
    selfcheck_temperature: float = 0.0
    selfcheck_json_schema: bool = True
    selfcheck_max_attempts: int = 3
    selfcheck_retry_temperature: float = 0.7
    # Seconds for one scorer request, and for the whole retry loop; the latter
    # bounds how long one episode can hold a rollout slot after it ends.
    selfcheck_request_timeout: float = 600.0
    selfcheck_deadline_seconds: float = 600.0
    # Concurrent scorer requests per rollout process.
    selfcheck_concurrency: int = 32
    # Skip episodes with reward 1. Off by default: every episode is scored so
    # the records can judge the prompt; the reward gate still keeps omega=1
    # for R>=1, so scoring them does not change the training signal.
    selfcheck_skip_success: bool = False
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
        self.validate_selfcheck()
        if self.algorithm not in ("grpo", "sao", "critic", "ppo"):
            raise ValueError(f"Unsupported τ² algorithm: {self.algorithm}")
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

    def validate_selfcheck(self) -> None:
        """Validate the post-task self-check switches."""
        if not isinstance(self.selfcheck, bool):
            raise ValueError("selfcheck must be a bool")
        if self.selfcheck_variant not in ("full", "lite"):
            raise ValueError("selfcheck_variant must be 'full' or 'lite'")
        if self.selfcheck_weighting not in ("trajectory", "turn"):
            raise ValueError("selfcheck_weighting must be 'trajectory' or 'turn'")
        if self.selfcheck_language not in ("en", "zh"):
            raise ValueError("selfcheck_language must be 'en' or 'zh'")
        for name in (
            "selfcheck_max_tokens",
            "selfcheck_max_attempts",
            "selfcheck_concurrency",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("selfcheck_json_schema", "selfcheck_skip_success"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if self.selfcheck_prompt_version not in PROMPT_VERSIONS:
            raise ValueError(
                f"selfcheck_prompt_version must be one of {PROMPT_VERSIONS}"
            )
        # 5.0 exists in areal.selfcheck but the scorer still parses and scores
        # the 4.x record shape, so selecting it here would fail at parse time
        # mid-run.  Refuse at config time until the scorer is wired for it.
        if self.selfcheck_prompt_version in V5_VERSIONS:
            raise ValueError(
                f"selfcheck_prompt_version {self.selfcheck_prompt_version} is not "
                "wired into the tau2 scorer yet"
            )
        for name in ("selfcheck_temperature", "selfcheck_retry_temperature"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.selfcheck_max_attempts > 1 and self.selfcheck_retry_temperature <= 0:
            raise ValueError(
                "selfcheck_retry_temperature must exceed 0 when "
                "selfcheck_max_attempts > 1: at 0 a retry replays the same reply"
            )
        for name in ("selfcheck_request_timeout", "selfcheck_deadline_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            not isinstance(self.selfcheck_api_key_env, str)
            or not self.selfcheck_api_key_env
        ):
            raise ValueError("selfcheck_api_key_env must be a non-empty string")
        if self.selfcheck_api_key_env in _POLICY_SESSION_KEY_ENV_NAMES:
            raise ValueError(
                "selfcheck_api_key_env must not alias a policy proxy session key"
            )
        if self.selfcheck_weighting == "turn" and self.selfcheck_variant != "full":
            # omega_it needs the [#n] ids to map an event onto a token range.
            raise ValueError(
                "selfcheck_weighting='turn' requires selfcheck_variant='full'"
            )
        if not self.selfcheck:
            return
        # Only Tau2PPOTrainer attaches omega; under any other algorithm the
        # switch would train an unweighted baseline while the config says not.
        if self.algorithm != "ppo":
            raise ValueError("selfcheck requires algorithm='ppo'")
        # Solo mode has no user, so there is no user-side event to report.
        if self.econfig.solo_mode:
            raise ValueError("selfcheck requires econfig.solo_mode=False")
        if not isinstance(self.selfcheck_model, str) or not self.selfcheck_model:
            raise ValueError("selfcheck requires selfcheck_model")
        if not isinstance(self.selfcheck_base_url, str):
            raise ValueError("selfcheck requires selfcheck_base_url")
        parts = urlsplit(self.selfcheck_base_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("selfcheck_base_url must be an http(s) URL with a host")
        # omega_i scales one trajectory's surrogate loss. Batch-level whitening
        # recentres the batch across clean and polluted trajectories, which is
        # the comparison this version is meant to make; it stays off here.
        adv_norm = self.actor.adv_norm
        if adv_norm is not None and "batch" in (
            adv_norm.mean_level,
            adv_norm.std_level,
        ):
            raise ValueError(
                "selfcheck requires batch-level advantage whitening to be off: "
                "set actor.adv_norm=null, or mean_level/std_level to 'group' or null"
            )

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
            if self.algorithm != "ppo" or self.critic is None:
                raise ValueError("critic_user_scenario requires PPO with a critic")
            if self.user_boundary_detector is not None:
                raise ValueError(
                    "critic_user_scenario and user_boundary_detector are mutually exclusive"
                )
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
