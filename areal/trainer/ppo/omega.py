# SPDX-License-Identifier: Apache-2.0

"""Per-trajectory loss weighting by the self-check score.

.. math::

    \\omega_i = \\operatorname{stopgrad}(Q_i),\\qquad Q_i \\in \\{1, 0.8, 0.5, 0.25\\}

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
    coeff: float = 1.0,
) -> torch.Tensor:
    """Compute ``omega_i = coeff * clamp(Q_i, 0, 1)``, detached.

    Args:
        scores: Quality scores ``Q_i``, shape ``[batch_size]``.
        coeff: Scalar multiplied into every weight.

    Returns:
        Float32 weights of shape ``[batch_size]`` on the device of *scores*,
        detached from the graph.

    Raises:
        ValueError: On shape or dtype violations, or non-finite scores.
    """
    if scores.ndim != 1:
        raise ValueError(
            f"scores must be a 1-D tensor [batch_size], got shape {tuple(scores.shape)}"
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

    return (coeff * scores.float().clamp(min=0.0, max=1.0)).detach()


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
