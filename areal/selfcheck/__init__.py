# SPDX-License-Identifier: Apache-2.0

"""Post-task self-check: user-side event reports turned into a trajectory weight.

After an episode ends and its reward is already fixed, the same actor is asked
to review the interaction and report user-side issues as structured JSON.  A
deterministic lookup turns those events into ``Q_i`` and the training weight
``omega_i = stopgrad(Q_i)``, which multiplies only that trajectory's policy
surrogate loss.

Two orthogonal settings:

``variant``
    ``"lite"`` appends the instruction to the task context (the model reads the
    context it lived through, sees no message numbering, and the task's shared
    system+tools prefix stays cached); ``"full"`` re-serialises the transcript
    with ``[#n]`` markers so events can be located.

``weighting``
    ``"trajectory"`` applies one ``omega_i`` to the whole trajectory;
    ``"turn"`` applies ``omega_it`` over message ranges and therefore requires
    ``variant="full"``.

``full`` + ``trajectory`` is a valid combination: the ids are collected for
auditing and for building ``omega_it`` later without re-sampling.
"""

from areal.selfcheck.schema import (
    SCHEMA_VERSION_FULL,
    SCHEMA_VERSION_LITE,
    SelfCheckErrorV5,
    SelfCheckEvent,
    SelfCheckResult,
    SelfCheckResultV5,
    json_schema,
    parse_self_check,
    parse_self_check_v5,
)
from areal.selfcheck.scoring import (
    INVALID_FALLBACK_Q,
    Q_CANDIDATES,
    compute_omega_v5,
    event_weight,
    result_q,
    trajectory_q,
)
from areal.selfcheck.transcript import (
    Message,
    ToolCall,
    max_message_id,
    render_transcript,
)

__all__ = [
    "INVALID_FALLBACK_Q",
    "Message",
    "Q_CANDIDATES",
    "SCHEMA_VERSION_FULL",
    "SCHEMA_VERSION_LITE",
    "SelfCheckErrorV5",
    "SelfCheckEvent",
    "SelfCheckResult",
    "SelfCheckResultV5",
    "ToolCall",
    "compute_omega_v5",
    "event_weight",
    "json_schema",
    "max_message_id",
    "parse_self_check",
    "parse_self_check_v5",
    "render_transcript",
    "result_q",
    "trajectory_q",
]
