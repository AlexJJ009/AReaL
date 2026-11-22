# SPDX-License-Identifier: Apache-2.0

"""Per-trajectory loss weighting by the self-check score.

.. math::

    \\omega_i = \\begin{cases}
      1.0, & R_i = 1 \\\\
      \\operatorname{stopgrad}(Q_i), & R_i = 0
    \\end{cases}
    \\qquad Q_i \\in \\{1, 0.8, 0.5, 0.25\\}

The reward gate only removes an unverifiable external penalty from a trajectory
that already failed; a successful trajectory keeps its full gradient whatever
the self-check said. It exists because the self-check misattributes: on the
2026-11-20 run, 27% of the trajectories the 27B scorer downweighted had
``reward == 1``, against a 31% base rate, so downweighting was close to
independent of task outcome, and 22-25% of the ``confirmed`` + ``disrupted``
events -- events that assert the task *was* disrupted -- sat on trajectories the
benchmark scored as a full success. Gating on :math:`R_i` costs nothing at
rollout time and bounds the damage to the half of the batch where a false
downweight cannot suppress a correct behaviour.

and the weighted actor loss keeps every token term of the baseline, moving
``omega_i`` outside the inner sum while the denominator still counts the
baseline's effective agent tokens:

.. math::

    \\mathcal L^{\\text{self-weight}}
      = -\\frac1N \\sum_i \\omega_i \\sum_t m_{it}\\,\\xi_{it}\\,
        \\min\\bigl(\\rho_{it}\\widetilde A_{it},\\,
        \\operatorname{clip}(\\rho_{it})\\widetilde A_{it}\\bigr)

Because ``omega_i >= 0``, multiplying the per-token advantage by ``omega_i``
before the PPO loss is equivalent to multiplying that trajectory's loss, and
therefore its gradient, by ``omega_i``.  The PPO clip acts on the probability
ratio and is unaffected.

Setting every ``omega_i = 1`` recovers the baseline exactly.

Two things deliberately absent:

* **No gradient-norm clipping.**  An earlier draft carried an
  ``alpha / ||g_i||`` term inside the min.  It is dropped: the weight comes
  from the self-check score alone.
* **Nothing touches the critic.**  The caller must apply these weights after
  the critic targets have been computed and detached, so ``returns`` never
  depend on ``omega``.
"""

import torch

from areal.utils import logging

logger = logging.getLogger("OmegaAggregator")

__all__ = ["compute_omega_weights", "apply_omega_to_advantages"]


def compute_omega_weights(
    scores: torch.Tensor,
    rewards: torch.Tensor | None = None,
    coeff: float = 1.0,
    success_threshold: float = 1.0 - 1e-6,
) -> torch.Tensor:
    """Compute ``omega_i``, reward-gated and detached.

    ``omega_i = coeff`` where the trajectory succeeded, and
    ``coeff * clamp(Q_i, 0, 1)`` where it did not.

    Args:
        scores: Quality scores ``Q_i``, shape ``[batch_size]``, or
            token-aligned turn-level scores ``Q_it``, shape ``[batch_size,
            seq_len]``.
        rewards: Trajectory rewards ``R_i``, shape ``[batch_size]``. A
            trajectory with ``R_i >= success_threshold`` keeps ``omega_i =
            coeff`` regardless of its score; for 2-D scores the gate covers
            the whole row. ``None`` disables the gate and
            restores the ungated weighting, which is what the pre-experiments
            measured; pass the rewards for training.
        coeff: Scalar multiplied into every weight.
        success_threshold: What counts as success. The default matches tau2's
            own ``is_successful`` tolerance rather than testing ``== 1.0``, so a
            float that is one to within rounding is not treated as a failure.

    Returns:
        Float32 weights shaped like *scores* on its device, detached from the
        graph.

    Raises:
        ValueError: On shape or dtype violations, or non-finite scores/rewards.
    """
    if scores.ndim not in (1, 2):
        raise ValueError(
            "scores must be [batch_size] or [batch_size, seq_len], got shape "
            f"{tuple(scores.shape)}"
        )
    if not torch.is_floating_point(scores):
        raise ValueError(f"scores must be floating-point, got dtype {scores.dtype}")
    if not torch.isfinite(scores).all():
        raise ValueError("scores must be finite")

    # Q_i is produced by a lookup over the four admissible tiers, so a value
    # outside [0, 1] means the scoring pipeline is broken rather than that the
    # trajectory deserves clamping; warn loudly instead of silently fixing it.
    if (scores < 0).any() or (scores > 1).any():
        logger.warning(
            "Q_i outside [0, 1] detected and clamped; check the scoring pipeline"
        )

    weights = coeff * scores.float().clamp(min=0.0, max=1.0)

    if rewards is not None:
        if rewards.shape != scores.shape[:1]:
            raise ValueError(
                f"rewards must match scores {tuple(scores.shape[:1])}, got "
                f"{tuple(rewards.shape)}"
            )
        if not torch.isfinite(rewards).all():
            raise ValueError("rewards must be finite")
        succeeded = rewards.float() >= success_threshold
        if scores.ndim == 2:
            succeeded = succeeded.unsqueeze(1)
        weights = torch.where(
            succeeded, torch.full_like(weights, float(coeff)), weights
        )

    return weights.detach()


def apply_omega_to_advantages(
    advantages: torch.Tensor,
    omega_weights: torch.Tensor,
) -> torch.Tensor:
    """Scale token-level advantages by the self-check weights.

    Args:
        advantages: Shape ``[batch_size, seq_len]``.
        omega_weights: Either ``[batch_size]`` -- one ``omega_i`` per
            trajectory, broadcast over tokens -- or ``[batch_size, seq_len]``,
            already token-aligned.  The training batch carries the token-aligned
            form, because that is also the shape ``omega_it`` will use.

    Returns:
        ``omega * A``, same shape and device as *advantages*.
    """
    if advantages.ndim != 2:
        raise ValueError(
            f"advantages must be 2-D [batch_size, seq_len], got "
            f"{tuple(advantages.shape)}"
        )
    if omega_weights.ndim == 1:
        if omega_weights.shape[0] != advantages.shape[0]:
            raise ValueError(
                f"omega_weights batch dimension ({omega_weights.shape[0]}) does "
                f"not match advantages ({advantages.shape[0]})"
            )
        return advantages * omega_weights.unsqueeze(-1)
    if omega_weights.ndim == 2:
        if omega_weights.shape != advantages.shape:
            raise ValueError(
                f"token-aligned omega_weights must match advantages "
                f"{tuple(advantages.shape)}, got {tuple(omega_weights.shape)}"
            )
        return advantages * omega_weights
    raise ValueError(
        f"omega_weights must be 1-D [batch_size] or 2-D [batch_size, seq_len], "
        f"got {tuple(omega_weights.shape)}"
    )
