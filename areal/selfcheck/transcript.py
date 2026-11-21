# SPDX-License-Identifier: Apache-2.0

"""Faithful ``[#n]`` rendering of a trajectory for the full self-check variant.

The policy model never sees message numbering: the chat template emits only
``<|im_start|>`` separators, and ``turn_idx`` lives in the saved JSON, not in
the model's context.  To let the model reference a message, the transcript has
to be rendered into text with explicit markers and passed as one message.

This renderer adds nothing and drops nothing.  In particular a pure tool-call
assistant turn has an empty ``content`` -- 44% of assistant messages in the
2026-11-18 tau2 airline run -- and its actual behaviour lives in
``tool_calls``.  Printing only ``content`` would leave those lines blank and
the model would mis-count ids, so the tool call is rendered too.  Fields that
are not conversation content (``timestamp``, ``cost``, ``usage``, ``raw_data``,
audio flags) are not rendered.

Numbering is ``turn_idx + 1`` because the schema requires ids ``>= 1`` while
tau2 numbers from 0.  ``turn_idx`` is assigned by the orchestrator over the
final, time-sorted trajectory and is persisted, so this is a read of an
existing identifier rather than a post-hoc guess.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

__all__ = ["Message", "ToolCall", "render_transcript", "max_message_id"]


@dataclasses.dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] | str
    call_id: str | None = None


@dataclasses.dataclass(frozen=True)
class Message:
    """One transcript message, normalised across trajectory sources.

    Only these fields are rendered.  Different sources carry different extra
    fields (the tau2 official run has ``is_audio``/``contains_speech``; the
    AgentNoiseBench run has ``name`` on tool messages), so the renderer depends
    on nothing beyond what is common to both.
    """

    message_id: int
    role: str  # "assistant" | "user" | "tool" | "system"
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    # For role == "tool": the id of the call it answers, used as cross-evidence.
    tool_call_id: str | None = None
    tool_name: str | None = None


def _format_arguments(arguments: dict[str, Any] | str) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True)


def render_transcript(messages: list[Message], *, role_tags: bool = False) -> str:
    """Render messages as ``[#n] role: ...`` lines.

    Args:
        messages: The transcript, with strictly increasing ids.
        role_tags: Prompt 4.2+ rendering: upper-case role tags and ``TOOL_RESULT``
            in place of ``tool``.  The case study of 2026-11-21 found the 4.1
            lower-case ``tool`` tag was read correctly -- the misattribution of
            tool failures to the user came from the prompt, not the renderer --
            so this is margin, not a bug fix.  ``TOOL_RESULT`` carries the one
            part that is more than cosmetic: the word says the line is a return
            value rather than a speaker.  Default stays False so a 4.1 record
            remains reproducible by construction.

    Raises:
        ValueError: If ids are not strictly increasing, which would make an id
            reported by the model ambiguous.
    """
    previous = 0
    lines: list[str] = []
    for message in messages:
        if message.message_id <= previous:
            raise ValueError(
                f"message ids must strictly increase, got {message.message_id} "
                f"after {previous}"
            )
        previous = message.message_id
        tag = f"[#{message.message_id}]"
        content = (message.content or "").strip()

        if message.role == "tool":
            name = f" {message.tool_name}" if message.tool_name else ""
            ref = f" for {message.tool_call_id}" if message.tool_call_id else ""
            head = "TOOL_RESULT" if role_tags else "tool"
            lines.append(f"{tag} {head}{name}{ref}: {content}")
            continue

        label = message.role.upper() if role_tags else message.role
        if content:
            lines.append(f"{tag} {label}: {content}")
        else:
            lines.append(f"{tag} {label}:")
        for call in message.tool_calls:
            suffix = f" [id={call.call_id}]" if call.call_id else ""
            lines.append(
                f"      → tool_call {call.name}"
                f"({_format_arguments(call.arguments)}){suffix}"
            )
    return "\n".join(lines)


def max_message_id(messages: list[Message]) -> int:
    """Largest valid id, used to reject out-of-range ids the model invents."""
    if not messages:
        raise ValueError("cannot self-check an empty transcript")
    return max(m.message_id for m in messages)
