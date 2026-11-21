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


def _group(n: int, seq: int, q: list[float] | None):
    group = {"input_ids": torch.zeros(n, seq, dtype=torch.long)}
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
            "rewards": torch.tensor([1.0, 0.0]),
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


def test_attach_selfcheck_weights_without_a_reward_column_stays_ungated():
    """Test that a group predating the reward column is weighted by Q alone."""
    # Arrange
    groups = [
        {
            "input_ids": torch.zeros(1, 4, dtype=torch.long),
            "selfcheck_q": torch.tensor([0.25]),
        }
    ]
    # Act
    stats = attach_selfcheck_weights(groups)
    # Assert
    assert groups[0]["selfcheck_weight"][0, 0].item() == 0.25
    assert stats["selfcheck/reward_gated"] == 0.0
