# SPDX-License-Identifier: Apache-2.0

"""Tests for omega_i on the training side.

Covers the three pieces that stand between a self-check score and a gradient:
the weight tensor, its expansion onto the training groups, and the config
guards (including the one that keeps batch-level advantage whitening off).
"""

import pytest
import torch

from examples.tau2.selfcheck_weights import attach_selfcheck_weights

from areal.trainer.ppo.omega import (
    apply_omega_to_advantages,
    compute_omega_weights,
)

# -- the weight tensor ----------------------------------------------------


def test_omega_weights_are_detached_and_clamped():
    scores = torch.tensor([1.0, 0.8, 0.5, 0.25], requires_grad=True)
    omega = compute_omega_weights(scores)
    assert not omega.requires_grad
    torch.testing.assert_close(
        omega, torch.tensor([1.0, 0.8, 0.5, 0.25]), rtol=0, atol=0
    )


def test_omega_one_recovers_the_baseline_advantages():
    advantages = torch.randn(4, 7)
    out = apply_omega_to_advantages(advantages, torch.ones(4))
    torch.testing.assert_close(out, advantages, rtol=0, atol=0)


def test_token_aligned_omega_scales_each_row():
    advantages = torch.ones(2, 3)
    omega = torch.tensor([[1.0, 1.0, 1.0], [0.25, 0.25, 0.25]])
    out = apply_omega_to_advantages(advantages, omega)
    torch.testing.assert_close(out, omega, rtol=0, atol=0)


def test_broadcast_and_token_aligned_forms_agree():
    advantages = torch.randn(3, 5)
    per_traj = torch.tensor([1.0, 0.5, 0.25])
    torch.testing.assert_close(
        apply_omega_to_advantages(advantages, per_traj),
        apply_omega_to_advantages(
            advantages, per_traj.unsqueeze(1).expand_as(advantages)
        ),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "omega",
    [
        torch.ones(3),  # batch mismatch against advantages of 2 rows
        torch.ones(2, 4),  # seq mismatch
        torch.ones(2, 3, 1),  # wrong rank
    ],
)
def test_mismatched_omega_shapes_are_rejected(omega):
    with pytest.raises(ValueError):
        apply_omega_to_advantages(torch.randn(2, 3), omega)


def test_omega_scales_the_gradient_by_exactly_omega():
    """omega_i multiplies the trajectory's loss, hence its gradient."""
    logits = torch.zeros(2, 3, requires_grad=True)
    advantages = torch.ones(2, 3)
    omega = torch.tensor([1.0, 0.25])

    weighted = apply_omega_to_advantages(advantages, omega)
    (logits * weighted).sum().backward()
    assert logits.grad is not None
    torch.testing.assert_close(
        logits.grad[1] / logits.grad[0], torch.full((3,), 0.25), rtol=0, atol=0
    )


# -- expansion onto training groups ---------------------------------------


def _group(n: int, seq: int, q: list[float] | None, rewards: list[float] | None = None):
    # Failed episodes by default, so the reward gate leaves omega = Q.
    group = {
        "input_ids": torch.zeros(n, seq, dtype=torch.long),
        "original_rewards": torch.tensor(rewards or [0.0] * n),
    }
    if q is not None:
        group["selfcheck_q"] = torch.tensor(q, dtype=torch.float32)
    return group


def test_attach_expands_q_over_tokens_and_reports_tiers():
    groups = [_group(2, 4, [1.0, 0.25]), _group(1, 4, [0.5])]
    stats = attach_selfcheck_weights(groups)

    assert groups[0]["selfcheck_weight"].shape == (2, 4)
    torch.testing.assert_close(
        groups[0]["selfcheck_weight"][1], torch.full((4,), 0.25), rtol=0, atol=0
    )
    assert stats["selfcheck/episodes"] == 3
    assert stats["selfcheck/missing"] == 0
    assert stats["selfcheck/omega_min"] == 0.25
    assert stats["selfcheck/downweighted_fraction"] == pytest.approx(2 / 3)
    # Every tier is logged, including the one nobody hit.
    assert stats["selfcheck/tier_0.8"] == 0
    assert stats["selfcheck/tier_1.0"] == 1
    assert stats["selfcheck/off_table"] == 0


def test_attach_treats_a_missing_column_as_unweighted_and_counts_it():
    groups = [_group(2, 3, None)]
    stats = attach_selfcheck_weights(groups)
    torch.testing.assert_close(
        groups[0]["selfcheck_weight"], torch.ones(2, 3), rtol=0, atol=0
    )
    assert stats["selfcheck/missing"] == 2
    assert stats["selfcheck/omega_mean"] == 1.0


def test_attach_rejects_an_out_of_range_q():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        attach_selfcheck_weights([_group(1, 3, [1.5])])


def test_attach_rejects_a_column_that_does_not_match_the_group():
    with pytest.raises(ValueError, match="entries for"):
        attach_selfcheck_weights([_group(2, 3, [1.0])])


def test_attach_writes_an_independent_tensor_per_group():
    groups = [_group(1, 3, [0.5])]
    attach_selfcheck_weights(groups)
    weight = groups[0]["selfcheck_weight"]
    # .expand() returns a view; a view would alias all rows on mutation.
    weight[0, 0] = 0.0
    torch.testing.assert_close(weight, torch.tensor([[0.0, 0.5, 0.5]]), rtol=0, atol=0)


# -- batch plumbing -------------------------------------------------------


def test_selfcheck_weight_is_stripped_before_the_model_forward():
    """It is loss metadata; a stray tensor would reach the model's forward."""
    from areal.utils.data import (
        NON_MODEL_FORWARD_METADATA_KEYS,
        drop_non_model_forward_metadata,
    )

    assert "selfcheck_weight" in NON_MODEL_FORWARD_METADATA_KEYS
    inputs = {"input_ids": torch.zeros(1, 2), "selfcheck_weight": torch.ones(1, 2)}
    drop_non_model_forward_metadata(inputs)
    assert "selfcheck_weight" not in inputs
    assert "input_ids" in inputs


def test_padding_sequences_get_zero_omega():
    """A padded row must contribute no gradient, like every other loss weight."""
    import inspect

    from areal.trainer import rollout_batch

    source = inspect.getsource(rollout_batch)
    # The zero-fill list is a literal tuple inside the padding builder; assert
    # the key is in it rather than reconstructing a whole physical batch.
    zero_filled = source.split('dummy["is_padding"]')[1].split("physical.append")[0]
    assert '"selfcheck_weight"' in zero_filled
    assert '"user_reliability_weight"' in zero_filled


# --- reward gate -----------------------------------------------------------
# omega_i = 1.0 when R_i = 1, stopgrad(Q_i) when R_i = 0. The gate exists because
# the 2026-11-20 run downweighted reward-1.0 trajectories at 27% against a 31%
# base rate, i.e. almost independently of whether the task actually failed.


def test_compute_omega_weights_spares_successful_trajectories():
    """Test that a successful trajectory keeps omega=1 despite a low Q."""
    # Arrange
    scores = torch.tensor([0.25, 0.25, 0.5, 1.0])
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    # Act
    omega = compute_omega_weights(scores, rewards=rewards)
    # Assert
    torch.testing.assert_close(
        omega, torch.tensor([1.0, 0.25, 1.0, 1.0]), rtol=0, atol=0
    )


def test_compute_omega_weights_without_rewards_is_ungated():
    """Test that omitting rewards reproduces the weighting the pre-experiments used."""
    # Arrange
    scores = torch.tensor([0.25, 0.5, 1.0])
    # Act
    omega = compute_omega_weights(scores)
    # Assert
    torch.testing.assert_close(omega, scores, rtol=0, atol=0)


def test_compute_omega_weights_tolerates_float_rounding_in_the_reward():
    """Test that a reward that is 1.0 to within rounding counts as success."""
    # Arrange
    scores = torch.tensor([0.25])
    rewards = torch.tensor([1.0 - 1e-9])
    # Act
    omega = compute_omega_weights(scores, rewards=rewards)
    # Assert
    assert omega.item() == 1.0


def test_compute_omega_weights_rejects_mismatched_rewards():
    """Test that a reward tensor of the wrong length is refused, not broadcast."""
    # Arrange
    scores = torch.tensor([0.25, 0.5])
    rewards = torch.tensor([1.0])
    # Act / Assert
    with pytest.raises(ValueError, match="rewards must match scores"):
        compute_omega_weights(scores, rewards=rewards)


def test_attach_selfcheck_weights_gates_on_reward_and_reports_the_count():
    """Test that a successful episode is spared and counted under reward_gated."""
    # Arrange
    groups = [
        {
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "selfcheck_q": torch.tensor([0.25, 0.25]),
            "original_rewards": torch.tensor([1.0, 0.0]),
        }
    ]
    # Act
    stats = attach_selfcheck_weights(groups)
    # Assert
    weights = groups[0]["selfcheck_weight"]
    assert weights.shape == (2, 4)
    torch.testing.assert_close(weights[:, 0], torch.tensor([1.0, 0.25]), rtol=0, atol=0)
    assert stats["selfcheck/reward_gated"] == 1.0
    assert stats["selfcheck/downweighted_fraction"] == 0.5


def test_attach_selfcheck_weights_with_reward_key_none_is_ungated():
    """Test that the gate is switched off only by an explicit reward_key=None."""
    # Arrange
    groups = [_group(1, 4, [0.25], rewards=[1.0])]
    # Act
    stats = attach_selfcheck_weights(groups, reward_key=None)
    # Assert
    assert groups[0]["selfcheck_weight"][0, 0].item() == 0.25
    assert stats["selfcheck/reward_gated"] == 0.0


def test_attach_selfcheck_weights_without_a_reward_column_raises():
    """Test that a missing reward column fails instead of silently ungating."""
    # Arrange
    group = _group(1, 4, [0.25])
    del group["original_rewards"]
    # Act / Assert
    with pytest.raises(ValueError, match="no original_rewards column"):
        attach_selfcheck_weights([group])


def test_attach_selfcheck_weights_gates_on_original_not_normalised_rewards():
    """I9: the gate reads the raw reward, not the group-normalised one."""

    # Arrange: a success whose normalised reward is 0.3.
    def groups():
        group = _group(1, 4, [0.25], rewards=[1.0])
        group["rewards"] = torch.tensor([0.3])
        return [group]

    on_original = groups()
    on_normalised = groups()
    # Act
    attach_selfcheck_weights(on_original)
    attach_selfcheck_weights(on_normalised, reward_key="rewards")
    # Assert
    assert on_original[0]["selfcheck_weight"][0, 0].item() == 1.0
    # Control: gating on the normalised column misreads the success as failure.
    assert on_normalised[0]["selfcheck_weight"][0, 0].item() == 0.25


# --- require_column (training) ---------------------------------------------


def test_attach_with_require_column_refuses_a_group_without_q():
    """I4 control: self-check on but unscored groups must not train as baseline."""
    # Arrange
    groups = [_group(1, 3, [0.5]), _group(2, 3, None)]
    # Act / Assert
    with pytest.raises(ValueError, match="group 1 has no selfcheck_q"):
        attach_selfcheck_weights(groups, require_column=True)


def test_attach_with_require_column_accepts_scored_groups():
    """Test that require_column changes nothing when every group is scored."""
    # Arrange
    strict, lenient = [_group(2, 3, [1.0, 0.25])], [_group(2, 3, [1.0, 0.25])]
    # Act
    strict_stats = attach_selfcheck_weights(strict, require_column=True)
    lenient_stats = attach_selfcheck_weights(lenient)
    # Assert
    torch.testing.assert_close(
        strict[0]["selfcheck_weight"], lenient[0]["selfcheck_weight"], rtol=0, atol=0
    )
    assert strict_stats == lenient_stats


# --- outcome statistics ----------------------------------------------------


def test_attach_reports_scorer_outcomes_and_latency_of_requests():
    """Test that status fractions count episodes and elapsed skips no-request ones."""
    from examples.tau2.selfcheck_scorer import SELFCHECK_STATUS

    # Arrange: ok, invalid, request_error, skipped_success, two more ok.
    codes = ["ok", "invalid", "request_error", "skipped_success", "ok", "ok"]
    group = _group(6, 3, [1.0] * 6)
    group["selfcheck_status"] = torch.tensor(
        [SELFCHECK_STATUS[c] for c in codes], dtype=torch.int8
    )
    # The skipped episode's 0.0 must not drag the median down.
    group["selfcheck_elapsed_s"] = torch.tensor([10.0, 30.0, 50.0, 0.0, 20.0, 40.0])
    # Act
    stats = attach_selfcheck_weights([group])
    # Assert
    assert stats["selfcheck/invalid"] == pytest.approx(1 / 6)
    assert stats["selfcheck/request_error"] == pytest.approx(1 / 6)
    assert stats["selfcheck/skipped_success"] == pytest.approx(1 / 6)
    assert stats["selfcheck/deadline"] == 0.0
    assert stats["selfcheck/no_script"] == 0.0
    assert stats["selfcheck/elapsed_p50"] == 30.0
    assert stats["selfcheck/elapsed_max"] == 50.0


def test_attach_logs_outcome_keys_as_zero_without_status_columns():
    """Test that the outcome curves exist even when no episode reported one."""
    # Act
    stats = attach_selfcheck_weights([_group(1, 3, [1.0])])
    # Assert
    for name in (
        "invalid",
        "request_error",
        "skipped_success",
        "elapsed_p50",
        "elapsed_max",
    ):
        assert stats[f"selfcheck/{name}"] == 0.0


# --- actor: omega never reaches the critic (I5) and follows the roll --------


def _actor_and_batch():
    from tests.test_user_td_split import actor, batch

    return actor(1.0), batch


def test_selfcheck_weight_changes_advantages_but_not_returns():
    """I5: two omegas on the same data give identical returns, different advantages."""
    # Arrange
    policy, batch = _actor_and_batch()
    low, high = batch(), batch()
    low["selfcheck_weight"] = torch.full_like(low["values"], 0.25)
    high["selfcheck_weight"] = torch.full_like(high["values"], 0.8)
    # Act
    low_out = policy._compute_advantages(low)
    high_out = policy._compute_advantages(high)
    # Assert
    torch.testing.assert_close(low_out["returns"], high_out["returns"], rtol=0, atol=0)
    assert not torch.equal(low_out["advantages"], high_out["advantages"])
    torch.testing.assert_close(
        low_out["advantages"] * 0.8, high_out["advantages"] * 0.25, rtol=1e-6, atol=0
    )


def test_selfcheck_weight_of_ones_matches_the_unweighted_actor():
    """I5 control: omega = 1 everywhere reproduces the no-selfcheck advantages."""
    # Arrange
    policy, batch = _actor_and_batch()
    weighted = batch()
    weighted["selfcheck_weight"] = torch.ones_like(weighted["values"])
    # Act
    plain = policy._compute_advantages(batch())
    result = policy._compute_advantages(weighted)
    # Assert
    for key in ("advantages", "returns", "loss_mask"):
        torch.testing.assert_close(result[key], plain[key], rtol=0, atol=0)


def test_selfcheck_weight_is_rolled_like_the_loss_mask():
    """A weight on input token t scales the advantage at rolled position t-1.

    ``loss_mask`` and ``turn_ids`` are rolled by -1 to the next-token convention;
    omega is input-aligned, so it must be rolled too. Constant rows pass under
    any convention, so only token 1 (the first action token of ``batch()``)
    carries a weight below one.
    """
    # Arrange
    policy, batch = _actor_and_batch()
    weighted = batch()
    omega = torch.ones_like(weighted["values"])
    omega[0, 1] = 0.25
    weighted["selfcheck_weight"] = omega
    # Act
    plain = policy._compute_advantages(batch())
    result = policy._compute_advantages(weighted)
    # Assert
    expected = plain["advantages"].clone()
    expected[0, 0] *= 0.25
    assert plain["advantages"][0, 0] != 0
    torch.testing.assert_close(result["advantages"], expected, rtol=0, atol=0)


# --- trainer: the switch decides whether omega is attached (I4) --------------


def _batch_trainer(monkeypatch, tmp_path, *, selfcheck):
    from types import SimpleNamespace

    from examples.tau2.api_reliability import Tau2ApiStatsMixin
    from examples.tau2.evaluation import Tau2PPOTrainer

    # The API-failure counters need a full econfig; only the batch stats matter.
    monkeypatch.setattr(Tau2ApiStatsMixin, "_additional_stats", lambda self: {})

    trainer = object.__new__(Tau2PPOTrainer)
    trainer.config = SimpleNamespace(
        selfcheck=selfcheck,
        user_reliability_weight=False,
        resolve_min_usable_group_size=lambda: 1,
        max_skipped_tasks_per_epoch=0,
        experiment_name="selfcheck",
        trial_name="test",
        cluster=SimpleNamespace(fileroot=str(tmp_path)),
    )
    trainer.rollout = SimpleNamespace()
    trainer.actor = SimpleNamespace(parallel_strategy=SimpleNamespace(dp_size=2))
    return trainer


def _prepare(groups):
    from unittest.mock import Mock

    prepare = Mock(return_value=groups)
    prepare.epoch = 0
    return prepare


def _rollout_group():
    from tests.test_user_td_split import batch

    group = batch()
    group["original_rewards"] = group["rewards"].clone()
    return group


def test_trainer_with_selfcheck_off_never_attaches_omega(monkeypatch, tmp_path):
    """I4 (trainer): self-check off adds no selfcheck_* key to the batch."""
    pytest.importorskip("tau2")
    import examples.tau2.selfcheck_weights as weights

    # Arrange
    def forbidden(*args, **kwargs):
        pytest.fail("attach_selfcheck_weights ran with the self-check off")

    monkeypatch.setattr(weights, "attach_selfcheck_weights", forbidden)
    trainer = _batch_trainer(monkeypatch, tmp_path, selfcheck=False)
    # Act
    physical = trainer._prepare_training_batch(_prepare([_rollout_group()]))
    stats = trainer._additional_stats()
    # Assert
    assert len(physical) == 2  # one real group plus DP padding
    for group in physical:
        assert not [key for key in group if key.startswith("selfcheck")]
    assert not [key for key in stats if key.startswith("selfcheck")]


def test_trainer_with_selfcheck_on_attaches_omega_and_reports_it(monkeypatch, tmp_path):
    """I4 contrast: self-check on attaches omega, zeroes padding, logs stats."""
    pytest.importorskip("tau2")
    # Arrange
    group = _rollout_group()
    group["selfcheck_q"] = torch.tensor([0.5])
    group["original_rewards"] = torch.tensor([0.0])
    trainer = _batch_trainer(monkeypatch, tmp_path, selfcheck=True)
    # Act
    physical = trainer._prepare_training_batch(_prepare([group]))
    stats = trainer._additional_stats()
    # Assert
    torch.testing.assert_close(
        physical[0]["selfcheck_weight"],
        torch.full_like(group["values"], 0.5),
        rtol=0,
        atol=0,
    )
    assert not physical[1]["selfcheck_weight"].count_nonzero()
    assert stats["selfcheck/episodes"] == 1.0
    assert stats["selfcheck/omega_min"] == 0.5


def test_trainer_with_selfcheck_on_refuses_unscored_groups(monkeypatch, tmp_path):
    """I4 control: self-check on with no selfcheck_q column fails the step."""
    pytest.importorskip("tau2")
    trainer = _batch_trainer(monkeypatch, tmp_path, selfcheck=True)
    with pytest.raises(ValueError, match="no selfcheck_q column"):
        trainer._prepare_training_batch(_prepare([_rollout_group()]))


def test_compute_omega_weights_gates_token_aligned_scores_per_row():
    """Turn-level [B, T] scores: the reward gate lifts the whole successful row."""
    # Arrange
    scores = torch.tensor([[1.0, 0.25, 0.5], [0.8, 0.25, 1.0]])
    rewards = torch.tensor([0.0, 1.0])
    # Act
    omega = compute_omega_weights(scores, rewards=rewards)
    # Assert
    expected = torch.tensor([[1.0, 0.25, 0.5], [1.0, 1.0, 1.0]])
    torch.testing.assert_close(omega, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="rewards must match scores"):
        compute_omega_weights(scores, rewards=torch.tensor([0.0, 1.0, 0.0]))
    with pytest.raises(ValueError, match="batch_size"):
        compute_omega_weights(torch.ones(2, 3, 1))
