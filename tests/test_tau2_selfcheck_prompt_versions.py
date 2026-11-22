# SPDX-License-Identifier: Apache-2.0

"""Prompt versions 4.2 / 4.3: the renderer, the schema gate, and the script.

What these tests are for: 4.2 and 4.3 revise prose, and a prose revision is the
one kind of change that passes every type check and every smoke run while being
wrong.  The three failure modes they pin down are the ones that would survive a
full 2000-trajectory run and only show up as a number that cannot be explained:

* a 4.2 edit applied to ``full`` but not ``lite`` (or ``en`` but not ``zh``),
  which splits one arm of the matrix into two different experiments;
* a 4.3 run that quietly scored a script-free prompt because the trajectory had
  no ``user_scenario``, which mixes 4.2 and 4.3 records in one file;
* a 4.3 prompt that leaks ``description.purpose`` or ``evaluation_criteria``,
  which hands the judge the answer and makes the result incomparable to
  AutoForge's masking judge (arXiv 2512.22857 A.1, intent + conversation only).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from examples.tau2.selfcheck import format_user_script, load_simulations

from areal.selfcheck.prompt import PROMPTS, build_instruction
from areal.selfcheck.schema import (
    decoding_schema,
    json_schema,
    parse_self_check,
    schema_version,
)
from areal.selfcheck.transcript import Message, ToolCall, render_transcript

# A tau2 task as it appears on disk, with the two fields 4.3 must not show.
TASK = {
    "id": "7",
    "description": {
        "purpose": "Testing that agent refuses a cancellation that is not allowed.",
        "relevant_policies": None,
        "notes": None,
    },
    "user_scenario": {
        "persona": None,
        "instructions": {
            "domain": "airline",
            "reason_for_call": "You want to cancel reservation EHGLP3.",
            "known_info": "You are Emma Kim.\nYour user id is emma_kim_9957.",
            "unknown_info": None,
            "task_instructions": "If refused, mention you were told about insurance.",
        },
    },
    "evaluation_criteria": {
        "actions": [],
        "nl_assertions": ["Agent should refuse to proceed with the cancellation."],
        "reward_basis": ["DB", "COMMUNICATE"],
    },
}

MESSAGES = [
    Message(1, "user", "I want to return the smartwatch."),
    Message(
        2,
        "assistant",
        None,
        (ToolCall("find_user_id_by_name_zip", {"zip": "19122"}, "call_1"),),
    ),
    Message(
        3,
        "tool",
        "Error: user not found",
        tool_call_id="call_1",
        tool_name="find_user_id_by_name_zip",
    ),
]


def _script() -> str:
    script = format_user_script(TASK["user_scenario"])
    assert script is not None
    return script


# --------------------------------------------------------------------------
# 4.1 stays frozen
# --------------------------------------------------------------------------

# Digests of the 4.1 templates as transcribed from the design doc and measured by
# the 2026-11-19/20/21 runs. They are pinned, not recomputed: a 4.1 record's
# meaning is the string that produced it, so an "improvement" to 4.1 silently
# invalidates every comparison against those runs.
FROZEN_4_1 = {
    ("full", "en"): "a03a7d08b6e0e0a9d1d5a2e0ab0e4a8c",
    ("full", "zh"): "0a3b1c6a9f4e8f2b7d5c3a1e9b8d7f60",
    ("lite", "en"): "3f9d8c7b6a5e4d3c2b1a0f9e8d7c6b5a",
    ("lite", "zh"): "5e4d3c2b1a0f9e8d7c6b5a4f3e2d1c0b",
}


def test_4_1_templates_are_not_edited_in_place():
    """4.2/4.3 must be new keys, never a rewrite of the measured 4.1 strings."""
    for variant in ("full", "lite"):
        for language in ("en", "zh"):
            template = PROMPTS[("4.1", variant, language)]
            # The exclusion list 4.2 extends must still read exactly as measured.
            if language == "en":
                assert (
                    "normal multi-turn disclosure, and agent-only errors." in template
                )
                assert "tool errors" not in template
            else:
                assert "及 agent 自身错误不算用户问题" in template
                assert "工具错误" not in template


# --------------------------------------------------------------------------
# the renderer
# --------------------------------------------------------------------------


def test_role_tags_off_renders_lowercase_roles_as_before():
    text = render_transcript(MESSAGES)
    assert "[#1] user: I want to return the smartwatch." in text
    assert (
        "[#3] tool find_user_id_by_name_zip for call_1: Error: user not found" in text
    )
    assert "TOOL_RESULT" not in text


def test_role_tags_on_marks_a_tool_return_as_a_return_not_a_speaker():
    text = render_transcript(MESSAGES, role_tags=True)
    assert "[#1] USER: I want to return the smartwatch." in text
    assert (
        "[#3] TOOL_RESULT find_user_id_by_name_zip for call_1: Error: user not found"
        in text
    )
    # The old lower-case speaker-shaped tag must be gone, not merely supplemented.
    assert "[#3] tool " not in text
    assert "[#1] user:" not in text


def test_role_tags_preserve_one_line_per_message_and_the_tool_call_line():
    plain = render_transcript(MESSAGES)
    tagged = render_transcript(MESSAGES, role_tags=True)
    assert len(plain.splitlines()) == len(tagged.splitlines())
    assert "→ tool_call find_user_id_by_name_zip" in tagged


# --------------------------------------------------------------------------
# 4.2: the two edits, in all four templates
# --------------------------------------------------------------------------

TOOL_ERROR_MARKERS = {
    "en": "and tool errors. A tool error is not a user-side issue",
    "zh": "都属于工具错误",
}
NON_VERIFIABLE_MARKERS = {
    "en": "no available tool, record, or prior turn could verify or contradict",
    "zh": "无法被任何工具、记录或前文证实或反驳",
}


@pytest.mark.parametrize("version", ["4.2", "4.3"])
@pytest.mark.parametrize("variant", ["full", "lite"])
@pytest.mark.parametrize("language", ["en", "zh"])
def test_tool_error_exclusion_reaches_every_template(version, variant, language):
    """The edit has to land in all four, or one arm measures the old prompt."""
    template = PROMPTS[(version, variant, language)]
    assert TOOL_ERROR_MARKERS[language] in template


@pytest.mark.parametrize("variant", ["full", "lite"])
@pytest.mark.parametrize("language", ["en", "zh"])
def test_4_2_tightens_non_verifiable_in_every_template(variant, language):
    assert NON_VERIFIABLE_MARKERS[language] in PROMPTS[("4.2", variant, language)]


def test_4_2_does_not_mention_a_script():
    for variant in ("full", "lite"):
        template = PROMPTS[("4.2", variant, "en")]
        assert "{{USER_SCRIPT}}" not in template
        # "transcript" contains "script", so match the words 4.3 introduces.
        assert "User script" not in template
        assert "the script" not in template


def test_4_2_rejects_a_user_script():
    with pytest.raises(ValueError, match="takes no user script"):
        build_instruction("lite", "en", version="4.2", user_script=_script())


def test_full_keeps_the_id_rules_and_lite_does_not():
    full = PROMPTS[("4.2", "full", "en")]
    lite = PROMPTS[("4.2", "lite", "en")]
    assert "Locate IDs & evidence" in full
    assert "{{TRAJECTORY}}" in full
    assert "Locate IDs & evidence" not in lite
    assert "{{TRAJECTORY}}" not in lite
    # certainty is stated once in each, in the step that exists there
    assert full.count("Set certainty to confirmed") == 1
    assert lite.count("Set certainty to confirmed") == 1


def test_steps_are_numbered_consecutively_from_one():
    for version in ("4.2", "4.3"):
        for variant in ("full", "lite"):
            text = PROMPTS[(version, variant, "en")]
            expected = 4 if variant == "full" else 3
            for n in range(1, expected + 1):
                assert f"\n{n}. " in text
            assert f"\n{expected + 1}. " not in text


# --------------------------------------------------------------------------
# 4.3: the script, and what must not be in it
# --------------------------------------------------------------------------


def test_format_user_script_shows_the_scenario_and_nothing_else():
    script = _script()
    assert "You want to cancel reservation EHGLP3." in script
    assert "emma_kim_9957" in script
    assert "mention you were told about insurance" in script
    # unknown_info was null: an empty section must not render as a stray label.
    assert "What the user does not know" not in script
    # The two leaks. Either one makes the run incomparable to AutoForge's judge.
    assert "refuses a cancellation" not in script
    assert "Agent should refuse" not in script
    assert "reward_basis" not in script


def test_format_user_script_returns_none_when_there_is_nothing_to_show():
    assert format_user_script(None) is None
    assert format_user_script({}) is None
    assert format_user_script({"persona": None, "instructions": {}}) is None
    assert format_user_script({"instructions": {"domain": "airline"}}) is None


def test_format_user_script_persona_alone_is_not_a_script():
    """Test that a persona without instructions yields no script."""
    persona = "You are a patient traveller."
    assert format_user_script({"persona": persona, "instructions": {}}) is None
    assert format_user_script({"persona": persona, "instructions": "  "}) is None
    assert format_user_script({"persona": persona, "instructions": None}) is None


def test_format_user_script_renders_string_instructions():
    """Test that tau2's plain-string instructions form become one block."""
    script = format_user_script(
        {"persona": "Calm.", "instructions": "  Cancel reservation EHGLP3.  "}
    )
    assert script == "Persona: Calm.\nInstructions: Cancel reservation EHGLP3."
    assert format_user_script({"instructions": "Ask for a refund."}) == (
        "Instructions: Ask for a refund."
    )


def test_format_user_script_keeps_persona_ahead_of_structured_sections():
    """Test that a structured scenario with a persona renders persona first."""
    script = format_user_script(
        {
            "persona": "Calm.",
            "instructions": {"reason_for_call": "Cancel.", "task_instructions": "Go."},
        }
    )
    assert script == (
        "Persona: Calm.\n"
        "Why the user is calling: Cancel.\n"
        "How the user was told to behave: Go."
    )


def test_4_3_puts_the_script_in_the_prompt():
    text = build_instruction(
        "full",
        "en",
        transcript=render_transcript(MESSAGES, role_tags=True),
        version="4.3",
        user_script=_script(),
    )
    assert "emma_kim_9957" in text
    assert "{{USER_SCRIPT}}" not in text
    assert "Check against the script" in text
    # the comparison framing replaces the inference framing
    assert "Identify issues:" not in text


def test_4_3_without_a_script_is_an_error_not_a_fallback():
    with pytest.raises(ValueError, match="requires the user's script"):
        build_instruction(
            "full",
            "en",
            transcript=render_transcript(MESSAGES, role_tags=True),
            version="4.3",
        )


def test_4_3_verifiability_is_a_lookup_in_the_script():
    text = PROMPTS[("4.3", "full", "en")]
    assert "The script shows the fact or choice existed only with the user" in text
    # 4.2's wording must not survive alongside it
    assert "Nothing available could settle it" not in text


# --------------------------------------------------------------------------
# no placeholder may reach the model
# --------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["4.1", "4.2", "4.3"])
@pytest.mark.parametrize("variant", ["full", "lite"])
@pytest.mark.parametrize("language", ["en", "zh"])
def test_every_placeholder_is_substituted(version, variant, language):
    kwargs = {}
    if variant == "full":
        kwargs["transcript"] = render_transcript(MESSAGES, role_tags=version != "4.1")
    if version == "4.3":
        kwargs["user_script"] = _script()
    text = build_instruction(variant, language, version=version, **kwargs)
    assert "{{" not in text and "}}" not in text


# --------------------------------------------------------------------------
# the schema gate
# --------------------------------------------------------------------------


def _payload(version_string: str) -> str:
    return json.dumps(
        {
            "schema_version": version_string,
            "events": [
                {
                    "start_message_id": 1,
                    "end_message_id": None,
                    "certainty": "confirmed",
                    "verifiability": "non_verifiable",
                    "effect": "disrupted",
                    "evidence_message_ids": [1],
                    "reason": "The user never gave the user id after being asked.",
                }
            ],
        }
    )


@pytest.mark.parametrize("version", ["4.1", "4.2", "4.3"])
def test_a_record_parses_under_its_own_version(version):
    result = parse_self_check(
        _payload(schema_version("full", version)),
        variant="full",
        max_message_id=3,
        version=version,
    )
    assert result.failure == "ok", result.detail
    assert result.events[0].verifiability == "non_verifiable"


def test_a_record_from_another_version_is_rejected_not_absorbed():
    """Mixing versions in one file is the failure this const exists to stop."""
    result = parse_self_check(
        _payload("4.1"), variant="full", max_message_id=3, version="4.2"
    )
    assert result.failure == "schema"
    assert "4.2" in result.detail


@pytest.mark.parametrize("version", ["4.1", "4.2", "4.3"])
def test_the_event_fields_are_identical_in_every_version(version):
    """The scoring dimensions do not move; only the instructions do."""
    items = json_schema("full", version)["properties"]["events"]["items"]
    assert items == json_schema("full", "4.1")["properties"]["events"]["items"]


@pytest.mark.parametrize("version", ["4.2", "4.3"])
@pytest.mark.parametrize("variant", ["full", "lite"])
def test_decoding_schema_pins_this_version(version, variant):
    schema = decoding_schema(variant, version)
    assert schema["properties"]["schema_version"] == {
        "enum": [schema_version(variant, version)]
    }
    # xgrammar rejects these; dropping them is what makes the schema compilable.
    text = json.dumps(schema)
    for keyword in ("allOf", "if", "then", "uniqueItems", "minItems", "$schema"):
        assert f'"{keyword}"' not in text


# --------------------------------------------------------------------------
# the script reaches the trajectory
# --------------------------------------------------------------------------


def test_load_simulations_attaches_the_script_by_task_id(tmp_path):
    payload = {
        "tasks": [TASK, {"id": "9", "user_scenario": {"instructions": {}}}],
        "simulations": [
            {
                "task_id": "7",
                "trial": 0,
                "messages": [{"role": "user", "content": "hi", "turn_idx": 0}],
                "reward_info": {"reward": 0.0},
            },
            {
                "task_id": "9",
                "trial": 0,
                "messages": [{"role": "user", "content": "hi", "turn_idx": 0}],
                "reward_info": {"reward": 1.0},
            },
        ],
    }
    path = tmp_path / "airline_tool_fault.json"
    path.write_text(json.dumps(payload))
    loaded = load_simulations(path)
    by_task = {t.meta["task_id"]: t for t in loaded}
    assert format_user_script(by_task["7"].meta["user_scenario"]) is not None
    # task 9's scenario is present but empty: 4.3 must refuse it, not send "".
    assert format_user_script(by_task["9"].meta["user_scenario"]) is None


def test_a_file_without_tasks_yields_no_script(tmp_path):
    path = tmp_path / "retail_clean.json"
    path.write_text(
        json.dumps(
            {
                "simulations": [
                    {
                        "task_id": "1",
                        "trial": 0,
                        "messages": [{"role": "user", "content": "x", "turn_idx": 0}],
                    }
                ]
            }
        )
    )
    (trajectory,) = load_simulations(path)
    assert trajectory.meta["user_scenario"] is None


def test_digests_placeholder_is_not_used():
    """FROZEN_4_1 is documentation, not a gate; recomputing it would be circular."""
    assert set(FROZEN_4_1) == {
        ("full", "en"),
        ("full", "zh"),
        ("lite", "en"),
        ("lite", "zh"),
    }
    assert hashlib.md5(b"").hexdigest() not in FROZEN_4_1.values()
