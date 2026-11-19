# SPDX-License-Identifier: Apache-2.0

"""Adapter tests against the field sets actually present in saved runs.

The two fixtures below mirror real records from
``eval-runs/20261118-qwen3-4b-bench-eval``: the official tau2 run carries the
voice flags and no ``name`` on tool messages, the AgentNoiseBench run carries
``name`` on tool messages and no voice flags.  The adapter must read both.
"""

import json

import pytest

from examples.tau2.selfcheck import (
    load_simulations,
    normalize_messages,
    to_openai_messages,
)

from areal.selfcheck import max_message_id, render_transcript

# Shapes copied from the real files (values truncated).
TAU2_MESSAGES = [
    {
        "role": "assistant",
        "content": "Hi! How can I help you today?",
        "is_audio": False,
        "turn_idx": 0,
        "timestamp": "2026-11-18T12:27:04.476707",
        "cost": 0.0,
        "is_final_chunk": True,
        "contains_speech": True,
    },
    {
        "role": "user",
        "content": "Hi, I'm Anya Garcia, my user ID is anya_garcia_5901.",
        "is_audio": False,
        "turn_idx": 1,
        "usage": {"completion_tokens": 79},
        "raw_data": {"id": "d64299e6"},
        "contains_speech": True,
    },
    {
        "role": "assistant",
        "content": None,
        "turn_idx": 2,
        "tool_calls": [
            {
                "id": "call_32c9",
                "name": "get_reservation_details",
                "arguments": {"reservation_id": "JMO1MG"},
                "requestor": "assistant",
            }
        ],
    },
    {
        "role": "tool",
        "content": '{"reservation_id": "JMO1MG", "cabin": "economy"}',
        "error": False,
        "id": "call_32c9",
        "requestor": "assistant",
        "turn_idx": 3,
    },
]

NOISEBENCH_MESSAGES = [
    {"role": "assistant", "content": "Hi!", "turn_idx": 0, "cost": 0.0},
    {"role": "user", "content": "Cancel XEHM4B please.", "turn_idx": 1},
    {
        "role": "assistant",
        "content": None,
        "turn_idx": 2,
        "tool_calls": [
            {"id": "call_88e4", "name": "cancel_reservation", "arguments": {}}
        ],
    },
    {
        "role": "tool",
        "content": '{"status": "cancelled"}',
        "error": False,
        "id": "call_88e4",
        # AgentNoiseBench adds `name`; the official run does not.
        "name": "cancel_reservation",
        "requestor": "assistant",
        "turn_idx": 3,
    },
]


def test_normalize_numbers_from_turn_idx_plus_one():
    messages, positional = normalize_messages(TAU2_MESSAGES)
    assert not positional
    assert [m.message_id for m in messages] == [1, 2, 3, 4]
    assert max_message_id(messages) == 4


def test_normalize_reads_both_field_sets():
    for raw in (TAU2_MESSAGES, NOISEBENCH_MESSAGES):
        messages, _ = normalize_messages(raw)
        tool = messages[-1]
        assert tool.role == "tool"
        assert tool.tool_call_id == raw[-1]["id"]
        call = messages[2].tool_calls[0]
        assert call.name == raw[2]["tool_calls"][0]["name"]


def test_normalize_falls_back_to_positional_when_turn_idx_missing():
    raw = [dict(m) for m in TAU2_MESSAGES]
    raw[1].pop("turn_idx")
    messages, positional = normalize_messages(raw)
    assert positional
    assert [m.message_id for m in messages] == [1, 2, 3, 4]


def test_normalize_falls_back_when_turn_idx_is_not_a_clean_run():
    # A filtered or merged list would make turn_idx point at the wrong
    # message; positional numbering keeps the transcript self-consistent.
    raw = [dict(m) for m in TAU2_MESSAGES]
    raw[2]["turn_idx"] = 9
    messages, positional = normalize_messages(raw)
    assert positional
    assert [m.message_id for m in messages] == [1, 2, 3, 4]


def test_normalize_rejects_empty():
    with pytest.raises(ValueError):
        normalize_messages([])


def test_rendered_transcript_keeps_the_tool_call_of_an_empty_turn():
    messages, _ = normalize_messages(TAU2_MESSAGES)
    text = render_transcript(messages)
    assert "[#3] assistant:" in text
    assert "tool_call get_reservation_details" in text
    assert "[#4] tool for call_32c9:" in text
    # Non-content fields never reach the model.
    for noise in ("timestamp", "contains_speech", "raw_data", "usage", "cost"):
        assert noise not in text


def test_to_openai_messages_round_trips_tool_calls():
    msgs = to_openai_messages(TAU2_MESSAGES)
    assert [m["role"] for m in msgs] == ["assistant", "user", "assistant", "tool"]
    call = msgs[2]["tool_calls"][0]
    assert call["function"]["name"] == "get_reservation_details"
    assert json.loads(call["function"]["arguments"]) == {"reservation_id": "JMO1MG"}
    assert msgs[3]["tool_call_id"] == "call_32c9"


def test_load_simulations_skips_empty_and_keeps_provenance(tmp_path):
    payload = {
        "simulations": [
            {
                "id": "s0",
                "task_id": "7",
                "trial": 0,
                "seed": 626729,
                "termination_reason": "user_stop",
                "reward_info": {"reward": 0.0},
                "messages": TAU2_MESSAGES,
            },
            {"id": "s1", "task_id": "8", "trial": 0, "messages": []},
        ]
    }
    path = tmp_path / "airline_official_t4.json"
    path.write_text(json.dumps(payload))

    trajectories = load_simulations(path, extra={"condition": "clean"})
    assert len(trajectories) == 1
    traj = trajectories[0]
    assert traj.source_id == "airline_official_t4:7:trial0"
    assert traj.reward == 0.0
    assert traj.termination_reason == "user_stop"
    assert traj.meta["condition"] == "clean"
    assert traj.meta["seed"] == 626729
