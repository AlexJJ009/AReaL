"""M4: real optimizers and critic snapshots through the production orchestrator."""

import copy

import pytest
import torch

from tests.test_sao_adaptive_lambda import LAMBDA_PATH
from tests.test_sao_dual_lambda import TinyTrainEngine, make_actor
from tests.test_sao_skip_observation import tool_rollout

from areal.api.cli_args import PPOConfig, PPOCriticConfig
from areal.api.io_struct import FinetuneSpec
from areal.trainer.ppo.critic import PPOCritic
from areal.trainer.ppo.update import (
    critic_optimizer_spec,
    require_single_update,
    summarize_updates,
    update_critic_before_actor,
)
from areal.utils import stats_tracker


class TrainRole:
    """Local facade over actual actor/critic components and tiny models."""

    def __init__(self, events, *, critic=False):
        self.events = events
        self.name = "critic" if critic else "actor"
        if critic:
            self.engine = TinyTrainEngine(critic=True)
            self.component = PPOCritic(
                PPOCriticConfig(ppo_n_minibatches=1, eps_clip=1000), self.engine
            )
        else:
            self.component = make_actor(LAMBDA_PATH)
            self.engine = self.component.engine
        self.optimizer_steps = 0
        self.engine.optimizer.register_step_post_hook(self._stepped)
        self.scheduler = torch.optim.lr_scheduler.ConstantLR(
            self.engine.optimizer, factor=1.0, total_iters=100
        )
        self.advantages = []
        self.predictions = []
        self.old_values = []

    def _stepped(self, optimizer, args, kwargs):
        self.optimizer_steps += 1
        self.events.append(f"{self.name}.optimizer.{self.optimizer_steps}")

    def ppo_update(self, data, **kwargs):
        self.old_values.append([row["values"].clone() for row in data])
        if self.name == "actor":
            self.advantages.append([row["advantages"].clone() for row in data])
        return self.component.ppo_update(data, **kwargs)

    def step_lr_scheduler(self):
        self.events.append(f"{self.name}.scheduler")
        self.scheduler.step()

    def compute_values(self, data):
        self.events.append(f"critic.forward.{self.optimizer_steps}")
        values = self.component.compute_values(data)
        self.predictions.append([v.clone() for v in values])
        return values

    def compute_advantages(self, data):
        self.events.append("actor.advantages")
        return self.component.compute_advantages(data)


def setup_batch(*, critic_lam=1.0):
    stats_tracker.export_all()
    events = []
    actor, critic = TrainRole(events), TrainRole(events, critic=True)
    actor.component.config.critic_gae_lambda = critic_lam
    raw = [tool_rollout(truncated=True)]
    for row, value in zip(raw, critic.compute_values(raw)):
        row["values"] = value
    fixed = actor.compute_advantages(copy.deepcopy(raw))
    return actor, critic, raw, fixed, events


@pytest.mark.parametrize("updates", [1, 2, 3])
def test_actor_uses_last_pre_update_snapshot_and_critic_refreshes_targets(updates):
    """Use lambda < 1 to make changes to active critic targets measurable."""
    actor, critic, raw, initial, events = setup_batch(critic_lam=0.5)
    result = update_critic_before_actor(actor, critic, raw, initial, updates)
    expected_events = []
    for index in range(updates):
        expected_events.extend(
            [
                f"critic.forward.{index}",
                "actor.advantages",
                f"critic.optimizer.{index + 1}",
                "critic.scheduler",
            ]
        )
    assert events == [*expected_events, "actor.optimizer.1", "actor.scheduler"]
    stats = stats_tracker.export_all()
    assert stats["sao_updates/actor_value_update_index"] == updates - 1
    assert stats["sao_updates/critic_successful"] == updates
    assert stats["sao_updates/actor_successful"] == 1
    assert len(result["critic"]) == critic.optimizer_steps == updates
    assert result["actor"]["effective"] == actor.optimizer_steps == 1
    for index, (values,) in enumerate(critic.predictions):
        snapshot = copy.deepcopy(raw)
        snapshot[0]["values"] = values
        expected = actor.component.compute_advantages(snapshot)[0]
        torch.testing.assert_close(critic.old_values[index][0], values, rtol=0, atol=0)
        torch.testing.assert_close(
            critic.engine.consumed[index], expected["returns"], rtol=0, atol=0
        )
        if index:
            active = expected["loss_mask"].bool()
            assert not torch.equal(
                expected["returns"][active], initial[0]["returns"][active]
            )
    torch.testing.assert_close(actor.old_values[0][0], values, rtol=0, atol=0)
    torch.testing.assert_close(
        actor.advantages[0][0], expected["advantages"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        actor.engine.consumed[0], expected["returns"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        raw[0]["values"], critic.predictions[0][0], rtol=0, atol=0
    )
    torch.testing.assert_close(
        initial[0]["returns"], critic.engine.consumed[0], rtol=0, atol=0
    )


@pytest.mark.parametrize("padding", [0, 3])
def test_implicit_boundaries_preserve_ppo_bootstrap_and_critic_prefix(padding):
    events = []
    actor, critic = TrainRole(events), TrainRole(events, critic=True)
    row = tool_rollout(padding=padding)
    for key in ("terminated", "truncated", "episode_ids", "token_rewards"):
        del row[key]
    row["rewards"].fill_(1.0)
    row["critic_prefix_input_ids"] = torch.tensor([[11, 12]])
    row["critic_prefix_lengths"] = torch.tensor([2])
    row["user_id"] = torch.tensor([1])
    row["prox_logp"] = torch.full_like(row["logprobs"], -2.75)
    row["versions"] = torch.zeros_like(row["input_ids"])
    actor.component.config.recompute_logprob = True
    actor.component.config.use_decoupled_loss = True
    actor.component.mask_no_eos_with_zero = False
    raw = [row]
    row["values"] = critic.compute_values(raw)[0]
    initial = actor.compute_advantages(copy.deepcopy(raw))
    extra_batches = []
    update_critic_before_actor(
        actor, critic, raw, initial, 2, extra_batches=extra_batches
    )
    final = extra_batches[-1][0]
    for key in (
        "loss_mask",
        "prox_logp",
        "logprobs",
        "versions",
        "critic_prefix_input_ids",
    ):
        torch.testing.assert_close(final[key], initial[0][key], rtol=0, atol=0)
    for (values,), consumed in zip(
        critic.predictions, critic.engine.consumed, strict=True
    ):
        expected = actor.component.compute_advantages(
            [dict(copy.deepcopy(row), values=values)]
        )[0]
        active = expected["loss_mask"].bool()
        bootstrap = 0 if padding else values[0, -1]
        torch.testing.assert_close(
            consumed[:, 2:][active], torch.ones(4) + bootstrap, rtol=1e-6, atol=1e-7
        )
    torch.testing.assert_close(
        actor.advantages[0][0], expected["advantages"], rtol=0, atol=0
    )


@pytest.mark.parametrize("missing", ["terminated", "truncated"])
def test_partial_episode_metadata_fails_before_any_update(missing):
    actor, critic, raw, initial, _ = setup_batch()
    del raw[0][missing]
    with pytest.raises(ValueError, match="terminated.*truncated"):
        update_critic_before_actor(actor, critic, raw, initial, 2)
    assert actor.optimizer_steps == critic.optimizer_steps == 0


def test_skipped_critic_update_blocks_actor_and_refresh(monkeypatch):
    actor, critic, raw, fixed, events = setup_batch()

    def skipped(*args, **kwargs):
        return {"attempted": 1.0, "successful": 0.0, "skipped": 1.0, "effective": 0.0}

    monkeypatch.setattr(critic, "ppo_update", skipped)
    with pytest.raises(RuntimeError, match="critic did not complete"):
        update_critic_before_actor(actor, critic, raw, fixed, 2)
    assert critic.optimizer_steps == 0 and actor.optimizer_steps == 0
    assert events == ["critic.forward.0", "actor.advantages"]


def test_minibatches_cannot_masquerade_as_one_critic_update():
    actor, critic, raw, fixed, events = setup_batch()
    critic.component.config.ppo_n_minibatches = 2
    # Two real minibatch optimizer steps must be rejected as a logical update.
    with pytest.raises(RuntimeError, match="critic did not complete"):
        update_critic_before_actor(actor, critic, raw * 2, fixed * 2, 2)
    assert critic.optimizer_steps == 2 and actor.optimizer_steps == 0


@pytest.mark.parametrize("updates", [-1, True, 1.5])
def test_invalid_critic_update_config_rejected(updates):
    with pytest.raises(ValueError, match="critic_updates_before_actor"):
        PPOConfig(critic_updates_before_actor=updates)


def test_critic_update_config_enforces_one_complete_batch_step():
    actor = make_actor(LAMBDA_PATH).config
    critic = PPOCriticConfig(ppo_n_minibatches=1, backend="fsdp:d1", is_critic=True)
    config = PPOConfig(actor=actor, critic=critic, critic_updates_before_actor=2)
    assert config.critic_updates_before_actor == 2
    critic.ppo_n_minibatches = 2
    with pytest.raises(ValueError, match="ppo_n_minibatches=1"):
        PPOConfig(actor=actor, critic=critic, critic_updates_before_actor=2)


def test_unsupported_backend_rejected_before_training():
    actor = make_actor(LAMBDA_PATH).config
    actor.backend = "megatron:d1"
    with pytest.raises(ValueError, match="FSDP only"):
        PPOConfig(
            actor=actor,
            critic=PPOCriticConfig(
                ppo_n_minibatches=1, backend="fsdp:d1", is_critic=True
            ),
            critic_updates_before_actor=2,
        )


def test_zero_gradient_is_visible_and_nonfinite_cannot_claim_success():
    report = summarize_updates(
        [{"update_successful": 1.0, "grad_norm": 0.0, "lr": 1e-6}]
    )
    require_single_update(report, "actor")
    assert report["successful"] == 1 and report["effective"] == 0
    nonfinite = summarize_updates(
        [{"update_successful": 1.0, "grad_norm": float("nan"), "lr": 1e-6}]
    )
    with pytest.raises(RuntimeError, match="did not complete"):
        require_single_update(nonfinite, "critic")


def test_critic_scheduler_covers_same_training_batches_with_two_updates():
    from transformers import get_linear_schedule_with_warmup

    spec = FinetuneSpec(total_train_epochs=3, dataset_size=5, train_batch_size=2)
    critic_spec = critic_optimizer_spec(spec, 2)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 0, critic_spec.total_train_steps
    )
    # Half of the six actor batches = six critic steps, so half the LR remains.
    for _ in range(6):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] == 0.5
    assert critic_optimizer_spec(spec, 0).total_train_steps == spec.total_train_steps
