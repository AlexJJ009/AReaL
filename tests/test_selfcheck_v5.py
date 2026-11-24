# SPDX-License-Identifier: Apache-2.0

"""Prompt version 5.0: the record schema, its parser, and omega.

5.0 replaces the 4.x triplet with one boolean, so the things worth pinning down
are the ones that would still produce a plausible number from a wrong record:

* the 4.x path answering for a 5.0 record (or the reverse), which would read
  fields that are not there or silently score the wrong contract;
* an id that is not a user turn, which breaks the turn-level weight the four
  error types exist to support;
* a verdict that disagrees with its own error list, where omega would be
  decided by whichever half the parser happened to trust.
"""

from __future__ import annotations

import json

import pytest

from areal.selfcheck import (
    INVALID_FALLBACK_Q,
    Message,
    compute_omega_v5,
    json_schema,
    parse_self_check,
    parse_self_check_v5,
    render_transcript,
)
from areal.selfcheck.prompt import (
    PROMPTS,
    ROLE_TAG_VERSIONS,
    SCRIPT_VERSIONS,
    build_instruction,
)
from areal.selfcheck.schema import (
    ERROR_TYPE_VALUES,
    PROMPT_VERSIONS,
    V5_VERSIONS,
    SelfCheckErrorV5,
    SelfCheckResultV5,
    decoding_schema,
    schema_version,
)

MAX_ID = 6
# [#2] and [#4] are the user turns of the transcript below.
USER_IDS = frozenset({2, 4})


def _record(**overrides) -> str:
    payload = {
        "schema_version": "5.0",
        "user_error": True,
        "errors": [
            {
                "type": "incorrect_info",
                "start_message_id": 2,
                "end_message_id": 4,
                "reason": "The user said the reservation was booked with miles.",
            }
        ],
    }
    payload.update(overrides)
    return json.dumps(payload)


def _parse(output: str, **kwargs) -> SelfCheckResultV5:
    kwargs.setdefault("max_message_id", MAX_ID)
    return parse_self_check_v5(output, **kwargs)


# ------------------------------------------------------------------ schema --


def test_version_5_is_registered_as_a_prompt_version():
    assert "5.0" in PROMPT_VERSIONS
    assert V5_VERSIONS == frozenset({"5.0"})
    assert schema_version("full", "5.0") == "5.0"


def test_version_5_has_no_lite_variant():
    with pytest.raises(ValueError):
        schema_version("lite", "5.0")
    with pytest.raises(ValueError):
        json_schema("lite", "5.0")


def test_v5_schema_shape_differs_from_4x():
    schema = json_schema("full", "5.0")
    assert schema["required"] == ["schema_version", "user_error", "errors"]
    assert schema["properties"]["schema_version"]["const"] == "5.0"
    assert schema["properties"]["user_error"] == {"type": "boolean"}
    item = schema["properties"]["errors"]["items"]
    assert set(item["required"]) == {
        "type",
        "start_message_id",
        "end_message_id",
        "reason",
    }
    assert item["properties"]["type"]["enum"] == list(ERROR_TYPE_VALUES)
    # The 4.x dimensions are gone, not merely unused.
    flat = json.dumps(schema)
    for dropped in ("certainty", "verifiability", "effect", "evidence_message_ids"):
        assert dropped not in flat


def test_error_type_values_are_the_four_documented_mistakes():
    assert ERROR_TYPE_VALUES == (
        "incorrect_info",
        "out_of_scope",
        "failed_to_answer",
        "premature_stop",
    )


def test_v5_decoding_schema_pins_the_version_and_drops_unsupported_keywords():
    schema = decoding_schema("full", "5.0")
    assert schema["properties"]["schema_version"] == {"enum": ["5.0"]}
    flat = json.dumps(schema)
    for keyword in ("minimum", "minLength", "$schema"):
        assert keyword not in flat
    # Shape survives: the enum and the boolean are what constrained decoding buys.
    item = schema["properties"]["errors"]["items"]
    assert item["properties"]["type"]["enum"] == list(ERROR_TYPE_VALUES)
    assert item["additionalProperties"] is False


def test_4x_schema_is_unchanged_by_the_v5_addition():
    for version in ("4.1", "4.2", "4.3"):
        for variant in ("full", "lite"):
            schema = json_schema(variant, version)  # type: ignore[arg-type]
            assert schema["required"] == ["schema_version", "events"]
            assert "user_error" not in schema["properties"]


# ------------------------------------------------------------------ prompt --


def test_v5_prompt_is_full_english_only():
    assert ("5.0", "full", "en") in PROMPTS
    for variant in ("full", "lite"):
        for language in ("en", "zh"):
            if (variant, language) != ("full", "en"):
                assert ("5.0", variant, language) not in PROMPTS


def test_v5_prompt_requires_a_script_and_role_tags():
    assert "5.0" in SCRIPT_VERSIONS
    assert "5.0" in ROLE_TAG_VERSIONS


def test_build_instruction_v5_fills_every_placeholder():
    text = build_instruction(
        "full",
        "en",
        transcript="[#1] USER: hello",
        version="5.0",
        user_script="You are Emma Kim.",
    )
    assert "{{" not in text
    assert "You are Emma Kim." in text
    assert "[#1] USER: hello" in text
    assert '"user_error"' in text
    assert "failed_to_answer" in text
    # The 4.x judgement must not leak into the 5.0 instruction.
    for dropped in ("verifiability", "certainty", "contained", "disrupted"):
        assert dropped not in text


def test_build_instruction_v5_without_a_script_is_an_error():
    with pytest.raises(ValueError):
        build_instruction("full", "en", transcript="[#1] USER: hello", version="5.0")


def test_build_instruction_v5_rejects_lite():
    with pytest.raises(ValueError):
        build_instruction("lite", "en", version="5.0", user_script="s")


# ------------------------------------------------------------------ parsing --


def test_parse_valid_record():
    result = _parse(_record(), user_message_ids=USER_IDS)
    assert result.ok
    assert result.failure == "ok"
    assert result.user_error is True
    assert result.errors == [
        SelfCheckErrorV5(
            type="incorrect_info",
            start_message_id=2,
            end_message_id=4,
            reason="The user said the reservation was booked with miles.",
        )
    ]


def test_parse_clean_record():
    result = _parse(_record(user_error=False, errors=[]))
    assert result.ok
    assert result.user_error is False
    assert result.errors == []


@pytest.mark.parametrize("error_type", ERROR_TYPE_VALUES)
def test_parse_accepts_every_error_type(error_type):
    record = _record(
        errors=[
            {
                "type": error_type,
                "start_message_id": 4,
                "end_message_id": 4,
                "reason": "r",
            }
        ]
    )
    result = _parse(record, user_message_ids=USER_IDS)
    assert result.ok
    assert result.errors[0].type == error_type


def test_parse_strips_a_code_fence_and_reports_it():
    result = _parse(f"```json\n{_record()}\n```", user_message_ids=USER_IDS)
    assert result.ok
    assert "code fence" in result.detail


@pytest.mark.parametrize(
    "output,failure",
    [
        ("", "empty_output"),
        ("   \n ", "empty_output"),
        ("<tool_call>{}</tool_call>", "tool_call"),
        ("not json at all", "not_json"),
        ("[1, 2]", "schema"),
    ],
)
def test_parse_classifies_unusable_output(output, failure):
    result = _parse(output)
    assert result.failure == failure
    assert not result.ok
    assert result.raw_output == output
    # A failed record carries no verdict of its own.
    assert result.user_error is False
    assert result.errors == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": "4.3"},
        {"schema_version": "5.0-lite"},
        {"user_error": "true"},
        {"user_error": 1},
        {"errors": {}},
    ],
)
def test_parse_rejects_a_wrong_contract(overrides):
    assert _parse(_record(**overrides)).failure == "schema"


def test_parse_rejects_extra_and_missing_top_level_keys():
    payload = json.loads(_record())
    payload["confidence"] = 0.9
    assert _parse(json.dumps(payload)).failure == "schema"

    payload = json.loads(_record())
    del payload["user_error"]
    assert _parse(json.dumps(payload)).failure == "schema"


@pytest.mark.parametrize(
    "error,failure",
    [
        (
            {"type": "rude", "start_message_id": 2, "end_message_id": 2, "reason": "r"},
            "schema",
        ),
        (
            {
                "type": "incorrect_info",
                "start_message_id": 2,
                "end_message_id": 2,
                "reason": "  ",
            },
            "schema",
        ),
        ({"type": "incorrect_info", "start_message_id": 2, "reason": "r"}, "schema"),
        (
            {
                "type": "incorrect_info",
                "start_message_id": 2,
                "end_message_id": 2,
                "reason": "r",
                "effect": "disrupted",
            },
            "schema",
        ),
        # 5.0 has no null end_message_id: an error always spans real user turns.
        (
            {
                "type": "incorrect_info",
                "start_message_id": 2,
                "end_message_id": None,
                "reason": "r",
            },
            "message_id",
        ),
        (
            {
                "type": "incorrect_info",
                "start_message_id": 0,
                "end_message_id": 2,
                "reason": "r",
            },
            "message_id",
        ),
        (
            {
                "type": "incorrect_info",
                "start_message_id": 2,
                "end_message_id": MAX_ID + 1,
                "reason": "r",
            },
            "message_id",
        ),
        (
            {
                "type": "incorrect_info",
                "start_message_id": 4,
                "end_message_id": 2,
                "reason": "r",
            },
            "message_id",
        ),
        (
            {
                "type": "incorrect_info",
                "start_message_id": True,
                "end_message_id": 2,
                "reason": "r",
            },
            "message_id",
        ),
    ],
)
def test_parse_rejects_a_malformed_error(error, failure):
    assert _parse(_record(errors=[error])).failure == failure


def test_parse_rejects_an_id_that_is_not_a_user_turn():
    # [#3] is in range but is an assistant message.
    record = _record(
        errors=[
            {
                "type": "failed_to_answer",
                "start_message_id": 3,
                "end_message_id": 4,
                "reason": "r",
            }
        ]
    )
    assert _parse(record, user_message_ids=USER_IDS).failure == "message_id"
    # Without the id set the rule is not checked, so the record still parses.
    assert _parse(record).ok


def test_parse_rejects_a_verdict_that_contradicts_its_errors():
    assert _parse(_record(user_error=True, errors=[])).failure == "schema"
    assert _parse(_record(user_error=False)).failure == "schema"


def test_parse_rejects_a_non_v5_version_argument():
    with pytest.raises(ValueError):
        _parse(_record(), version="4.3")


def test_4x_parser_refuses_a_v5_version():
    with pytest.raises(ValueError):
        parse_self_check(_record(), "full", max_message_id=MAX_ID, version="5.0")


def test_4x_record_does_not_parse_as_v5():
    four_x = json.dumps(
        {
            "schema_version": "4.3",
            "events": [
                {
                    "start_message_id": 2,
                    "end_message_id": 4,
                    "certainty": "confirmed",
                    "verifiability": "non_verifiable",
                    "effect": "disrupted",
                    "evidence_message_ids": [2, 4],
                    "reason": "r",
                }
            ],
        }
    )
    assert _parse(four_x).failure == "schema"


# ------------------------------------------------------------------ scoring --


def test_omega_is_zero_on_a_user_error_and_one_without():
    assert compute_omega_v5(_parse(_record(), user_message_ids=USER_IDS)) == 0.0
    assert compute_omega_v5(_parse(_record(user_error=False, errors=[]))) == 1.0


def test_omega_ignores_how_many_errors_were_reported():
    many = _record(
        errors=[
            {
                "type": "incorrect_info",
                "start_message_id": 2,
                "end_message_id": 2,
                "reason": "a",
            },
            {
                "type": "premature_stop",
                "start_message_id": 4,
                "end_message_id": 4,
                "reason": "b",
            },
        ]
    )
    result = _parse(many, user_message_ids=USER_IDS)
    assert result.ok and len(result.errors) == 2
    assert compute_omega_v5(result) == 0.0


@pytest.mark.parametrize("output", ["", "<tool_call>x</tool_call>", "{oops"])
def test_omega_falls_back_to_neutral_on_an_invalid_record(output):
    result = _parse(output)
    assert not result.ok
    assert compute_omega_v5(result) == INVALID_FALLBACK_Q == 1.0


def test_omega_is_not_decided_by_a_default_on_an_unset_result():
    # A result built by hand (no parse) still answers from `user_error` alone.
    assert compute_omega_v5(SelfCheckResultV5(failure="ok")) == 1.0
    assert compute_omega_v5(SelfCheckResultV5(failure="ok", user_error=True)) == 0.0


# --------------------------------------------------------------- transcript --


def test_user_ids_in_the_fixture_match_a_role_tagged_rendering():
    """The fixture's USER_IDS claim must hold against the renderer 5.0 uses."""
    messages = [
        Message(message_id=1, role="system", content="You are an airline agent."),
        Message(message_id=2, role="user", content="I booked EHGLP3 with miles."),
        Message(message_id=3, role="assistant", content="Let me check."),
        Message(message_id=4, role="user", content="It was cash, actually."),
        Message(message_id=5, role="tool", content="{}", tool_name="get_reservation"),
        Message(message_id=6, role="assistant", content="It was paid with cash."),
    ]
    text = render_transcript(messages, role_tags=True)
    rendered = {
        int(line.split("]")[0][2:])
        for line in text.splitlines()
        if line.startswith("[#") and "] USER:" in line
    }
    assert rendered == USER_IDS
    assert max(m.message_id for m in messages) == MAX_ID
