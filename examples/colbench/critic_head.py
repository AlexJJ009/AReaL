# SPDX-License-Identifier: Apache-2.0
"""Self-contained value-head bias initialization for the ColBench FSDP2 critic.

Mirrors ``examples/tau2/critic_head.py`` without importing ``tau2`` or ``litellm``
dependencies, setting ``VALUE_HEAD_BIAS_FLAG`` on the model config so saved HF
critic checkpoints reload seamlessly in downstream runs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

from examples.colbench.config import ColBenchCriticConfig

from areal.api.cli_args import PPOCriticConfig
from areal.engine import FSDPPPOCritic
from areal.models.transformers.token_critic import (
    VALUE_HEAD_BIAS_FLAG,
    value_head_has_bias,
)
from areal.utils import logging
from areal.utils.environ import is_single_controller

if TYPE_CHECKING:
    from areal.api.alloc_mode import ModelAllocation
    from areal.trainer.ppo.critic import PPOCriticController, PPOCriticControllerV2
    from areal.trainer.rl_trainer import PPOTrainer

logger = logging.getLogger("ColBenchTrain")


@dataclass
class ColBenchHeadCriticConfig(ColBenchCriticConfig):
    """Critic config carrying value-head bias initialization to FSDP workers."""

    head_bias_init: float = 0.475
    head_lr: float | None = None

    @classmethod
    def from_critic(
        cls,
        critic: PPOCriticConfig,
        *,
        head_bias_init: float,
        head_lr: float | None,
    ) -> ColBenchHeadCriticConfig:
        values = {f.name: getattr(critic, f.name) for f in fields(critic) if f.init}
        return cls(**values, head_bias_init=head_bias_init, head_lr=head_lr)


def init_value_head(model: torch.nn.Module, bias_init: float) -> None:
    """Zero value-head weights and set bias so initial predictions equal ``bias_init``."""
    score = model.score
    if score.bias is None:
        raise ValueError(f"value head has no bias; set {VALUE_HEAD_BIAS_FLAG}")
    with torch.no_grad():
        score.weight.zero_()
        score.bias.fill_(bias_init)


def _is_head_parameter(name: str) -> bool:
    return name.split(".")[-2:-1] == ["score"]


class ColBenchHeadFSDPPPOCritic(FSDPPPOCritic):
    """FSDP2 token critic with expected-reward bias initialization."""

    def _create_llm_actor_or_critic(self):
        if self._scalar_value_artifact or value_head_has_bias(self.model_config):
            return super()._create_llm_actor_or_critic()
        setattr(self.model_config, VALUE_HEAD_BIAS_FLAG, True)
        model = super()._create_llm_actor_or_critic()
        init_value_head(model, self.config.head_bias_init)
        return model

    def _optimizer_param_groups(self) -> list:
        if self.config.head_lr is None:
            return super()._optimizer_param_groups()
        if self.config.fsdp.per_layer_optim_step:
            raise ValueError("head_lr needs one optimizer over all parameter groups")
        head, body = [], []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                (head if _is_head_parameter(name) else body).append(param)
        if not head:
            raise ValueError("no trainable value-head parameters found")
        logger.info(
            "ColBench critic optimizer param groups: body=%d@%g, head=%d@%g",
            len(body),
            self.config.optimizer.lr,
            len(head),
            self.config.head_lr,
        )
        return [
            {"params": body},
            {"params": head, "lr": self.config.head_lr, "weight_decay": 0.0},
        ]


def create_head_critic(
    trainer: PPOTrainer,
    critic_config: PPOCriticConfig,
    alloc: ModelAllocation,
) -> ColBenchHeadFSDPPPOCritic | PPOCriticController | PPOCriticControllerV2:
    """Create the FSDP2 critic with value-head bias initialization."""
    if alloc.backend != "fsdp":
        raise ValueError(
            f"ColBench critic head requires fsdp backend, got {alloc.backend}"
        )
    bias_init = trainer.config.critic_head_bias_init
    if bias_init is None:
        raise ValueError("ColBench backbone critic requires critic_head_bias_init")
    cfg = ColBenchHeadCriticConfig.from_critic(
        critic_config,
        head_bias_init=float(bias_init),
        head_lr=trainer.config.critic_head_lr,
    )
    if is_single_controller():
        critic = ColBenchHeadFSDPPPOCritic.as_controller(cfg, trainer.scheduler)
    else:
        critic = ColBenchHeadFSDPPPOCritic(config=cfg)
    critic.create_process_group(parallel_strategy=alloc.parallel)
    return critic
