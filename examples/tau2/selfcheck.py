# SPDX-License-Identifier: Apache-2.0

"""Adapt saved tau2-family trajectories to the self-check input formats.

Three on-disk shapes carry the same tau2 ``Message`` objects:

* official tau2 runs -- ``results.json`` with a ``simulations`` list;
* AgentNoiseBench runs -- same shape, plus ``noise_injections`` on each
  simulation (empty in the 2026-11-18 run: the noise is baked into the user
  scenario, so the label is per-episode, not per-message);
* AReaL rollouts -- one ``<attempt>.json`` per attempt with a ``messages`` key.

Field sets differ between sources (the official run carries the voice flags
``is_audio``/``contains_speech``/``is_final_chunk``; the AgentNoiseBench run
carries ``name`` on tool messages), so normalisation reads only what is common
to all of them: ``role``, ``content``, ``tool_calls``, ``turn_idx``, and the
tool message's ``id``.

Message numbering is ``turn_idx + 1``.  ``turn_idx`` is assigned by the tau2
orchestrator over the final, time-sorted trajectory and is persisted on every
message type, so this reads an existing identifier instead of re-deriving one.
Seed/history messages can carry ``turn_idx = None``; if any message is missing
it, the whole trajectory falls back to positional numbering so that ids stay
consistent within a transcript.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from areal.selfcheck.transcript import Message, ToolCall

__all__ = [
    "NormalizedTrajectory",
    "normalize_messages",
    "policy_turn_by_message_id",
    "to_openai_messages",
    "load_simulations",
    "load_areal_attempt",
    "format_user_script",
]

# Keys of a tau2 task that prompt 4.3 is allowed to show the judge.
#
# Only `user_scenario`: the instructions the user simulator itself received.
# Two neighbouring fields are deliberately withheld, because showing them would
# hand the judge the answer instead of the user's intent:
#
# `description.purpose` states the point of the test ("Testing that agent
# refuses to proceed with a cancellation that is not allowed"), and
# `evaluation_criteria` carries the gold actions and nl_assertions. AutoForge's
# masking judge (arXiv 2512.22857, Appendix A.1) receives the user's intent and
# the conversation and no gold actions; including either field here would make
# our numbers incomparable to that design and unreachable at training time.
_SCRIPT_SECTIONS: tuple[tuple[str, str], ...] = (
    ("reason_for_call", "Why the user is calling"),
    ("known_info", "What the user knows"),
    ("unknown_info", "What the user does not know"),
    ("task_instructions", "How the user was told to behave"),
)


@dataclasses.dataclass(frozen=True)
class NormalizedTrajectory:
    """One trajectory ready for self-check, with provenance."""

    source_id: str
    messages: list[Message]
    raw_messages: list[dict[str, Any]]
    reward: float | None
    termination_reason: str | None
    # True when turn_idx was missing and positional numbering was used.
    positional_ids: bool
    # Free-form provenance (file, domain, noise condition, trial, task id).
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


def _tool_calls(raw: dict[str, Any]) -> tuple[ToolCall, ...]:
    calls = raw.get("tool_calls") or ()
    out = []
    for call in calls:
        out.append(
            ToolCall(
                name=call.get("name", ""),
                arguments=call.get("arguments", {}),
                call_id=call.get("id") or None,
            )
        )
    return tuple(out)


def _message_ids(raw_messages: list[dict[str, Any]]) -> tuple[list[int], bool]:
    """The transcript id of each raw message, in input order, and whether the
    ids are positional.  The single numbering rule for every self-check input.
    """
    if not raw_messages:
        raise ValueError("trajectory has no messages")

    turn_indices = [m.get("turn_idx") for m in raw_messages]
    present = [idx for idx in turn_indices if isinstance(idx, int)]
    # turn_idx is an enumerate() over the sorted trajectory, so it must be a
    # complete 0-based run.  A missing value (seed/history messages) or a gap
    # means the list was filtered or merged upstream and ids would silently
    # point at the wrong message, so number positionally instead.
    positional = len(present) != len(turn_indices) or sorted(present) != list(
        range(len(turn_indices))
    )
    if positional:
        return list(range(1, len(raw_messages) + 1)), True
    return [int(raw["turn_idx"]) + 1 for raw in raw_messages], False


def policy_turn_by_message_id(raw_messages: list[dict[str, Any]]) -> dict[int, int]:
    """Map the transcript id of each policy completion to its turn index k.

    A policy completion is an assistant message with ``raw_data``, the rule of
    ``classify_user_boundaries`` and ``agent.policy_turns``: the orchestrator's
    fixed greeting has none.  The k-th completion in trajectory order is the
    exported ``turn_ids == k``.  Ids follow :func:`normalize_messages`, so they
    are the ``[#n]`` numbers the judge saw.  Other messages are absent.
    """
    ids, _ = _message_ids(raw_messages)
    out: dict[int, int] = {}
    for message_id, raw in zip(ids, raw_messages):
        if raw.get("role") == "assistant" and raw.get("raw_data") is not None:
            out[message_id] = len(out)
    return out


def normalize_messages(
    raw_messages: list[dict[str, Any]],
) -> tuple[list[Message], bool]:
    """Convert tau2 message dicts to :class:`Message`, numbering from 1.

    Returns:
        ``(messages, positional_ids)``.  ``positional_ids`` is True when
        ``turn_idx`` was absent on at least one message and positional
        numbering was used for the whole transcript.
    """
    ids, positional = _message_ids(raw_messages)
    messages: list[Message] = []
    for idx, raw in zip(ids, raw_messages):
        role = raw.get("role", "")
        messages.append(
            Message(
                message_id=idx,
                role=role,
                content=raw.get("content"),
                tool_calls=_tool_calls(raw) if role != "tool" else (),
                tool_call_id=raw.get("id") if role == "tool" else None,
                tool_name=raw.get("name") if role == "tool" else None,
            )
        )
    messages.sort(key=lambda m: m.message_id)
    return messages, positional


def to_openai_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rebuild the OpenAI-format message list the policy actually received.

    Used by the lite variant, where the self-check instruction is appended to
    the real conversation so the shared system+tools prefix stays cached.
    The system message and tool schemas are not stored in the trajectory and
    must be supplied by the caller from the domain registry.
    """
    out: list[dict[str, Any]] = []
    for raw in raw_messages:
        role = raw.get("role")
        content = raw.get("content") or ""
        if role == "tool":
            out.append(
                {
                    "role": "tool",
                    "content": content,
                    "tool_call_id": raw.get("id"),
                }
            )
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": content}
            calls = raw.get("tool_calls") or []
            if calls:
                entry["tool_calls"] = [
                    {
                        "id": call.get("id"),
                        "type": "function",
                        "function": {
                            "name": call.get("name", ""),
                            "arguments": json.dumps(
                                call.get("arguments", {}), ensure_ascii=False
                            ),
                        },
                    }
                    for call in calls
                ]
            out.append(entry)
        elif role == "system":
            out.append({"role": "system", "content": content})
        else:
            out.append({"role": "user", "content": content})
    return out


def format_user_script(user_scenario: dict[str, Any] | None) -> str | None:
    """Render a tau2 ``user_scenario`` as the script block of prompt 4.3.

    tau2's ``UserScenario.instructions`` is either the structured sections or a
    plain string; a plain string renders as one ``Instructions:`` block.

    Returns None when the scenario is absent or carries no instruction with
    content, so the caller can skip or fail rather than send an empty script.
    A persona alone is not a script: it says who the user is, not what they
    were told to do, which is what the judge compares the transcript against.
    """
    if not isinstance(user_scenario, dict):
        return None
    sections: list[str] = []
    instructions = user_scenario.get("instructions")
    if isinstance(instructions, dict):
        for key, label in _SCRIPT_SECTIONS:
            value = instructions.get(key)
            if isinstance(value, str) and value.strip():
                sections.append(f"{label}: {value.strip()}")
    elif isinstance(instructions, str) and instructions.strip():
        sections.append(f"Instructions: {instructions.strip()}")
    if not sections:
        return None
    persona = user_scenario.get("persona")
    if isinstance(persona, str) and persona.strip():
        sections.insert(0, f"Persona: {persona.strip()}")
    return "\n".join(sections)


def _simulation_to_trajectory(
    sim: dict[str, Any],
    *,
    path: Path,
    extra: dict[str, Any],
    scenarios: dict[str, Any] | None = None,
) -> NormalizedTrajectory:
    raw_messages = sim.get("messages") or []
    messages, positional = normalize_messages(raw_messages)
    reward_info = sim.get("reward_info") or {}
    task_id = sim.get("task_id")
    trial = sim.get("trial")
    return NormalizedTrajectory(
        source_id=f"{path.stem}:{task_id}:trial{trial}",
        messages=messages,
        raw_messages=raw_messages,
        reward=reward_info.get("reward"),
        termination_reason=sim.get("termination_reason"),
        positional_ids=positional,
        meta={
            "file": str(path),
            "task_id": task_id,
            "trial": trial,
            "simulation_id": sim.get("id"),
            "seed": sim.get("seed"),
            "noise_injections": sim.get("noise_injections"),
            # None when the file has no `tasks` list or no task with this id;
            # prompt 4.3 then has nothing to compare against and must not run.
            "user_scenario": (scenarios or {}).get(str(task_id)),
            **extra,
        },
    )


def load_simulations(
    path: str | Path, *, extra: dict[str, Any] | None = None
) -> list[NormalizedTrajectory]:
    """Load every simulation from a tau2 or AgentNoiseBench results file.

    Trajectories with no messages are skipped rather than raising, because a
    run that crashed before the first turn is not a self-check failure; the
    caller reports the skipped count.
    """
    path = Path(path)
    payload = json.loads(path.read_text())
    simulations = payload.get("simulations")
    if not isinstance(simulations, list):
        raise ValueError(f"{path} has no 'simulations' list")

    # `tasks` holds the un-noised scenario: on the 2026-11-21 AgentNoiseBench
    # runs it is byte-identical across all 12 conditions of a domain, because the
    # user noise is applied to the user simulator's system prompt
    # (`info.user_info.global_simulation_guidelines`) and never written back to
    # the task. Attaching it therefore leaks no condition label.
    scenarios = {
        str(task["id"]): task.get("user_scenario")
        for task in (payload.get("tasks") or [])
        if isinstance(task, dict) and task.get("id") is not None
    }

    out: list[NormalizedTrajectory] = []
    for sim in simulations:
        if not sim.get("messages"):
            continue
        out.append(
            _simulation_to_trajectory(
                sim, path=path, extra=extra or {}, scenarios=scenarios
            )
        )
    return out


def load_areal_attempt(path: str | Path) -> NormalizedTrajectory | None:
    """Load one AReaL per-attempt trajectory record, or None if it has none."""
    path = Path(path)
    record = json.loads(path.read_text())
    raw_messages = record.get("messages") or []
    if not raw_messages:
        return None
    messages, positional = normalize_messages(raw_messages)
    reward_info = record.get("reward_info") or {}
    return NormalizedTrajectory(
        source_id=f"{path.parent.name}:{path.stem}",
        messages=messages,
        raw_messages=raw_messages,
        reward=reward_info.get("reward"),
        termination_reason=record.get("stop_reason"),
        positional_ids=positional,
        meta={
            "file": str(path),
            "status": record.get("status"),
            "official_score": record.get("official_score"),
            "policy_turns": record.get("policy_turns"),
        },
    )
