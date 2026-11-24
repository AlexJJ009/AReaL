# SPDX-License-Identifier: Apache-2.0

"""Deterministic lookup from self-check events to the trajectory weight omega_i.

The model never emits a score.  It reports user-side *events*; this module turns
them into the discrete quality score :math:`Q_i` and the training weight
:math:`\\omega_i = \\operatorname{stopgrad}(Q_i)`.

Single-event lookup :math:`q(e)` (only ``certainty == "confirmed"`` events are
looked up; ``suspected`` events are recorded but do not participate, which is
equivalent to ``1.0``):

===============  ==================================  ======
verifiability    effect                              q(e)
===============  ==================================  ======
verifiable       any                                 1.00
non_verifiable   disrupted                            0.25
non_verifiable   repaired / unclear                   0.50
non_verifiable   contained                            0.80
unclear          disrupted                            0.50
unclear          repaired / unclear                   0.80
unclear          contained                            1.00
===============  ==================================  ======

``verifiable`` keeps the full learning signal on purpose: the agent could have
verified or asked, so a failure there is the agent's to learn from, whether it
recovered or trusted the user blindly.

Trajectory aggregation takes the lowest applicable tier:

.. math::

    Q_i = \\min\\Bigl(\\{1.0\\} \\cup
        \\bigl\\{q(e) \\mid e \\in \\text{events}_i,\\;
        e.\\text{certainty} = \\text{confirmed}\\bigr\\}\\Bigr)

The lookup reads only ``verifiability`` and ``effect``, and never a message id,
so the ``4.0`` (full) and ``4.0-lite`` outputs yield the same ``q(e)``.

Prompt version ``5.0`` does not use this table or :data:`Q_CANDIDATES` at all:
its record carries one boolean, and :func:`compute_omega_v5` maps it to
``omega_i in {0.0, 1.0}``.
"""

from __future__ import annotations

from areal.selfcheck.schema import (
    CERTAINTY_VALUES,
    EFFECT_VALUES,
    VERIFIABILITY_VALUES,
    SelfCheckEvent,
    SelfCheckResult,
    SelfCheckResultV5,
)

__all__ = [
    "Q_CANDIDATES",
    "INVALID_FALLBACK_Q",
    "event_weight",
    "trajectory_q",
    "result_q",
    "compute_omega_v5",
]

# The four admissible tiers.  Any lookup result outside this set is a bug.
Q_CANDIDATES: tuple[float, ...] = (1.0, 0.8, 0.5, 0.25)

# A record that fails parsing or validation is counted in the invalid rate and
# falls back to a neutral weight; we never silently drop training data.
INVALID_FALLBACK_Q: float = 1.0

# (verifiability, effect) -> q(e).  Written out in full rather than with
# fallthrough rules so that an unhandled combination raises instead of
# defaulting to something plausible.
_Q_TABLE: dict[tuple[str, str], float] = {
    ("verifiable", "contained"): 1.0,
    ("verifiable", "repaired"): 1.0,
    ("verifiable", "disrupted"): 1.0,
    ("verifiable", "unclear"): 1.0,
    ("non_verifiable", "disrupted"): 0.25,
    ("non_verifiable", "repaired"): 0.5,
    ("non_verifiable", "unclear"): 0.5,
    ("non_verifiable", "contained"): 0.8,
    ("unclear", "disrupted"): 0.5,
    ("unclear", "repaired"): 0.8,
    ("unclear", "unclear"): 0.8,
    ("unclear", "contained"): 1.0,
}

# The table must be total over the declared enums; a missing cell would turn
# into a silent KeyError at scoring time on real data.
assert set(_Q_TABLE) == {(v, e) for v in VERIFIABILITY_VALUES for e in EFFECT_VALUES}, (
    "q(e) lookup table does not cover every (verifiability, effect) pair"
)
assert set(_Q_TABLE.values()) <= set(Q_CANDIDATES)


def event_weight(event: SelfCheckEvent) -> float:
    """Return ``q(e)`` for one event.

    ``suspected`` events return ``1.0``: they are recorded for analysis but do
    not downweight the trajectory.
    """
    if event.certainty not in CERTAINTY_VALUES:
        raise ValueError(f"unknown certainty {event.certainty!r}")
    if event.certainty != "confirmed":
        return 1.0
    try:
        return _Q_TABLE[(event.verifiability, event.effect)]
    except KeyError as exc:  # pragma: no cover - guarded by the assert above
        raise ValueError(
            f"no q(e) for verifiability={event.verifiability!r} effect={event.effect!r}"
        ) from exc


def trajectory_q(events: list[SelfCheckEvent]) -> float:
    """Aggregate ``Q_i`` over one trajectory's events (``1.0`` when empty)."""
    return min([1.0, *(event_weight(e) for e in events)])


def result_q(result: SelfCheckResult) -> float:
    """``Q_i`` for a parsed result, applying the invalid-record fallback.

    An ``invalid`` record (bad JSON, schema violation, out-of-range id, or a
    tool call instead of JSON) scores :data:`INVALID_FALLBACK_Q` and is counted
    separately in the invalid rate by the caller.
    """
    if not result.ok:
        return INVALID_FALLBACK_Q
    return trajectory_q(result.events)


def compute_omega_v5(result: SelfCheckResultV5) -> float:
    """``omega_i`` for a ``5.0`` record: ``0.0`` on a user error, else ``1.0``.

    5.0 has no tiers.  The judge answers one question, so the weight is the
    answer: a trajectory whose user departed from the script carries no learning
    signal for the policy and is removed from the update entirely, while a
    trajectory with a compliant user keeps its full weight.

    An invalid record falls back to :data:`INVALID_FALLBACK_Q` for the same
    reason as in :func:`result_q`: a parse failure is a measurement of the judge,
    not evidence about the user, and must not silently drop training data.
    """
    if not result.ok:
        return INVALID_FALLBACK_Q
    return 0.0 if result.user_error else 1.0
