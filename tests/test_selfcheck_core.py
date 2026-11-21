# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the self-check core: scoring, schema parsing, rendering."""

import json

import pytest

from areal.selfcheck import (
    INVALID_FALLBACK_Q,
    SCHEMA_VERSION_FULL,
    SCHEMA_VERSION_LITE,
    Message,
    ToolCall,
    event_weight,
    json_schema,
    max_message_id,
    parse_self_check,
    render_transcript,
    result_q,
    trajectory_q,
)
from areal.selfcheck.prompt import build_instruction
from areal.selfcheck.schema import CERTAINTY_VALUES, SelfCheckEvent

# ---------------------------------------------------------------- scoring --


def _event(verifiability, effect, certainty="confirmed"):
    return SelfCheckEvent(
        certainty=certainty,
        verifiability=verifiability,
        effect=effect,
        reason="r",
    )


# Every row of the appendix lookup table, written out independently of the
# implementation so a table edit has to be made in two places to pass.
@pytest.mark.parametrize(
    "verifiability,effect,expected",
    [
        ("verifiable", "contained", 1.0),
        ("verifiable", "repaired", 1.0),
        ("verifiable", "disrupted", 1.0),
        ("verifiable", "unclear", 1.0),
        ("non_verifiable", "disrupted", 0.25),
        ("non_verifiable", "repaired", 0.5),
        ("non_verifiable", "unclear", 0.5),
        ("non_verifiable", "contained", 0.8),
        ("unclear", "disrupted", 0.5),
        ("unclear", "repaired", 0.8),
        ("unclear", "unclear", 0.8),
        ("unclear", "contained", 1.0),
    ],
)
def test_event_weight_matches_lookup_table(verifiability, effect, expected):
    assert event_weight(_event(verifiability, effect)) == expected


def test_event_weight_suspected_never_downweights():
    # suspected is recorded but does not participate, i.e. equivalent to 1.0,
    # even on the combination that would otherwise score the lowest tier.
    strict = _event("non_verifiable", "disrupted", certainty="confirmed")
    loose = _event("non_verifiable", "unclear", certainty="suspected")
    assert event_weight(strict) == 0.25
    assert event_weight(loose) == 1.0


def test_trajectory_q_empty_is_one():
    assert trajectory_q([]) == 1.0


def test_trajectory_q_takes_lowest_confirmed_tier():
    events = [
        _event("non_verifiable", "contained"),  # 0.8
        _event("unclear", "disrupted"),  # 0.5
        _event("verifiable", "disrupted"),  # 1.0
    ]
    assert trajectory_q(events) == 0.5


def test_trajectory_q_ignores_suspected_when_aggregating():
    events = [
        _event("non_verifiable", "unclear", certainty="suspected"),  # -> 1.0
        _event("non_verifiable", "contained"),  # 0.8
    ]
    assert trajectory_q(events) == 0.8


def test_result_q_falls_back_to_one_on_invalid():
    result = parse_self_check("not json at all", variant="lite")
    assert not result.ok
    assert result_q(result) == INVALID_FALLBACK_Q == 1.0


# ----------------------------------------------------------------- schema --

LITE_OK = {
    "schema_version": SCHEMA_VERSION_LITE,
    "events": [
        {
            "certainty": "confirmed",
            "verifiability": "non_verifiable",
            "effect": "disrupted",
            "reason": "user gave a wrong id",
        }
    ],
}

FULL_OK = {
    "schema_version": SCHEMA_VERSION_FULL,
    "events": [
        {
            "start_message_id": 4,
            "end_message_id": 7,
            "certainty": "confirmed",
            "verifiability": "verifiable",
            "effect": "contained",
            "evidence_message_ids": [4, 6],
            "reason": "caught via lookup",
        }
    ],
}


def test_parse_lite_valid():
    result = parse_self_check(json.dumps(LITE_OK), variant="lite")
    assert result.ok, result.detail
    assert len(result.events) == 1
    assert result_q(result) == 0.25


def test_parse_full_valid_keeps_ids():
    result = parse_self_check(json.dumps(FULL_OK), variant="full", max_message_id=10)
    assert result.ok, result.detail
    event = result.events[0]
    assert (event.start_message_id, event.end_message_id) == (4, 7)
    assert event.evidence_message_ids == (4, 6)


def test_parse_empty_events_is_valid_and_scores_one():
    payload = {"schema_version": SCHEMA_VERSION_LITE, "events": []}
    result = parse_self_check(json.dumps(payload), variant="lite")
    assert result.ok
    assert result_q(result) == 1.0


def test_parse_strips_a_code_fence_but_reports_it():
    text = "```json\n" + json.dumps(LITE_OK) + "\n```"
    result = parse_self_check(text, variant="lite")
    assert result.ok
    assert "code fence" in result.detail


def test_parse_classifies_tool_call_separately():
    text = '<tool_call>\n{"name": "get_user_details", "arguments": {}}\n</tool_call>'
    result = parse_self_check(text, variant="lite")
    assert result.failure == "tool_call"


def test_parse_classifies_empty_output():
    assert parse_self_check("   ", variant="lite").failure == "empty_output"


def test_parse_classifies_bad_json():
    assert parse_self_check("{nope", variant="lite").failure == "not_json"


def test_parse_rejects_wrong_schema_version():
    payload = dict(LITE_OK, schema_version=SCHEMA_VERSION_FULL)
    result = parse_self_check(json.dumps(payload), variant="lite")
    assert result.failure == "schema"


def test_parse_rejects_full_fields_under_lite():
    payload = {
        "schema_version": SCHEMA_VERSION_LITE,
        "events": [dict(FULL_OK["events"][0])],
    }
    result = parse_self_check(json.dumps(payload), variant="lite")
    assert result.failure == "schema"
    assert "unexpected" in result.detail


def test_parse_records_suspected_with_a_known_effect_without_invalidating():
    """Test that a suspected event keeps its record when it names a known effect.

    q(e) returns 1.0 for suspected without consulting the table, so `effect` is
    inert here; rejecting the record would throw away the event and its ids over a
    field that cannot change a number.
    """
    # Arrange
    payload = {
        "schema_version": SCHEMA_VERSION_LITE,
        "events": [
            {
                "certainty": "suspected",
                "verifiability": "unclear",
                "effect": "disrupted",
                "reason": "hunch",
            }
        ],
    }
    # Act
    result = parse_self_check(json.dumps(payload), variant="lite")
    # Assert
    assert result.failure == "ok"
    assert len(result.events) == 1
    assert result.events[0].effect == "disrupted", "the raw label must survive"
    assert len(result.compliance) == 1
    assert "effect=unclear" in result.compliance[0]


def test_parse_leaves_compliance_empty_when_suspected_uses_unclear():
    """Test that the compliant pairing records no compliance note."""
    # Arrange
    payload = {
        "schema_version": SCHEMA_VERSION_LITE,
        "events": [
            {
                "certainty": "suspected",
                "verifiability": "unclear",
                "effect": "unclear",
                "reason": "hunch",
            }
        ],
    }
    # Act
    result = parse_self_check(json.dumps(payload), variant="lite")
    # Assert
    assert result.failure == "ok"
    assert result.compliance == ()


def test_suspected_with_a_known_effect_still_scores_one():
    """Test that rescuing the record does not change Q."""
    # Arrange
    payload = {
        "schema_version": SCHEMA_VERSION_LITE,
        "events": [
            {
                "certainty": "suspected",
                "verifiability": "non_verifiable",
                "effect": "disrupted",  # 0.25 if it were confirmed
                "reason": "hunch",
            }
        ],
    }
    # Act
    result = parse_self_check(json.dumps(payload), variant="lite")
    # Assert
    assert result.failure == "ok"
    assert result_q(result) == 1.0


def test_parse_rejects_out_of_range_message_id():
    result = parse_self_check(json.dumps(FULL_OK), variant="full", max_message_id=5)
    assert result.failure == "message_id"


def test_parse_rejects_evidence_missing_start_id():
    payload = json.loads(json.dumps(FULL_OK))
    payload["events"][0]["evidence_message_ids"] = [6]
    result = parse_self_check(json.dumps(payload), variant="full", max_message_id=10)
    assert result.failure == "schema"


def test_parse_rejects_end_before_start():
    payload = json.loads(json.dumps(FULL_OK))
    payload["events"][0]["end_message_id"] = 2
    result = parse_self_check(json.dumps(payload), variant="full", max_message_id=10)
    assert result.failure == "message_id"


def test_parse_accepts_null_end_message_id():
    payload = json.loads(json.dumps(FULL_OK))
    payload["events"][0]["end_message_id"] = None
    result = parse_self_check(json.dumps(payload), variant="full", max_message_id=10)
    assert result.ok, result.detail
    assert result.events[0].end_message_id is None


def test_parse_rejects_bool_as_message_id():
    payload = json.loads(json.dumps(FULL_OK))
    payload["events"][0]["start_message_id"] = True
    payload["events"][0]["evidence_message_ids"] = [True, 6]
    result = parse_self_check(json.dumps(payload), variant="full", max_message_id=10)
    assert result.failure == "message_id"


def test_full_variant_requires_max_message_id():
    with pytest.raises(ValueError, match="max_message_id"):
        parse_self_check(json.dumps(FULL_OK), variant="full")


def test_json_schema_variants_differ_only_in_id_fields():
    lite = json_schema("lite")["properties"]["events"]["items"]["properties"]
    full = json_schema("full")["properties"]["events"]["items"]["properties"]
    assert set(full) - set(lite) == {
        "start_message_id",
        "end_message_id",
        "evidence_message_ids",
    }
    assert set(lite) - set(full) == set()


# ------------------------------------------------------------- transcript --


def test_render_shows_tool_call_when_content_is_empty():
    # A pure tool-call turn carries no content; rendering only `content` would
    # emit a blank line and shift what the model counts.
    messages = [
        Message(message_id=1, role="assistant", content="Hi!"),
        Message(
            message_id=2,
            role="assistant",
            content=None,
            tool_calls=(
                ToolCall(
                    name="get_reservation_details",
                    arguments={"reservation_id": "JMO1MG"},
                    call_id="call_abc",
                ),
            ),
        ),
        Message(
            message_id=3,
            role="tool",
            content='{"cabin": "economy"}',
            tool_call_id="call_abc",
            tool_name="get_reservation_details",
        ),
    ]
    text = render_transcript(messages)
    lines = text.splitlines()
    assert lines[0] == "[#1] assistant: Hi!"
    assert lines[1] == "[#2] assistant:"
    assert "tool_call get_reservation_details" in lines[2]
    assert '{"reservation_id": "JMO1MG"}' in lines[2]
    assert lines[3].startswith("[#3] tool get_reservation_details for call_abc:")
    assert max_message_id(messages) == 3


def test_render_rejects_non_increasing_ids():
    messages = [
        Message(message_id=2, role="user", content="a"),
        Message(message_id=2, role="user", content="b"),
    ]
    with pytest.raises(ValueError, match="strictly increase"):
        render_transcript(messages)


def test_max_message_id_rejects_empty():
    with pytest.raises(ValueError):
        max_message_id([])


# ----------------------------------------------------------------- prompt --


def test_build_instruction_full_fills_both_placeholders():
    text = build_instruction("full", "en", transcript="[#1] assistant: hi")
    assert "{{JSON_SCHEMA}}" not in text
    assert "{{TRAJECTORY}}" not in text
    assert "[#1] assistant: hi" in text
    assert f'"{SCHEMA_VERSION_FULL}"' in text


def test_build_instruction_lite_has_no_transcript_placeholder():
    text = build_instruction("lite", "en")
    assert "{{JSON_SCHEMA}}" not in text
    assert "{{TRAJECTORY}}" not in text
    assert f'"{SCHEMA_VERSION_LITE}"' in text


def test_build_instruction_rejects_mismatched_arguments():
    with pytest.raises(ValueError, match="requires a rendered transcript"):
        build_instruction("full", "en")
    with pytest.raises(ValueError, match="takes no transcript"):
        build_instruction("lite", "en", transcript="[#1] assistant: hi")


def test_prompts_tell_the_model_not_to_call_tools():
    # The lite variant keeps the task's tool list in context to reuse the
    # prefix cache, so the instruction has to suppress tool calls explicitly.
    assert "Do not call any tools" in build_instruction("lite", "en")
    assert "不要调用任何工具" in build_instruction("lite", "zh")


def test_rendered_tool_call_marker_matches_the_one_the_instruction_names():
    """The prompt tells the model to read `→ tool_call`; the renderer must emit it.

    The instruction text is copied verbatim from the design doc, so a renderer
    that used a different marker would silently point the model at something
    that never appears in the transcript.
    """
    from areal.selfcheck.prompt import FULL_EN_TEMPLATE, FULL_ZH_TEMPLATE
    from areal.selfcheck.transcript import Message, ToolCall, render_transcript

    text = render_transcript(
        [
            Message(
                message_id=1,
                role="assistant",
                content=None,
                tool_calls=(ToolCall(name="get_x", arguments={}, call_id="c1"),),
            )
        ]
    )
    assert "→ tool_call get_x" in text
    for template in (FULL_EN_TEMPLATE, FULL_ZH_TEMPLATE):
        assert "`→ tool_call`" in template


# ------------------------------------------------- constrained decoding --


def test_decoding_schema_drops_only_what_xgrammar_refuses():
    """The grammar subset must compile; the real schema stays the gate.

    The dropped keywords are the ones the running SGLang/xgrammar backend
    answers 400 for: with ``allOf``/``if``/``then`` it reports "keyword(s) if,
    then would be ignored", and the same for ``uniqueItems``.
    """
    from areal.selfcheck.schema import decoding_schema

    full = json_schema("full")
    grammar = decoding_schema("full")
    items = grammar["properties"]["events"]["items"]

    # Gone from the grammar...
    assert "allOf" in full["properties"]["events"]["items"]
    assert "allOf" not in items
    assert "uniqueItems" not in items["properties"]["evidence_message_ids"]
    assert "minimum" not in items["properties"]["start_message_id"]
    assert "$schema" not in grammar

    # ...but the shape it does guarantee is intact.
    assert items["additionalProperties"] is False
    assert set(items["required"]) == set(
        full["properties"]["events"]["items"]["required"]
    )
    assert items["properties"]["certainty"]["enum"] == list(CERTAINTY_VALUES)
    # const is not dropped but rewritten, so the version stays pinned.
    assert grammar["properties"]["schema_version"] == {"enum": [SCHEMA_VERSION_FULL]}


def test_decoding_schema_still_rejected_by_the_parser_when_the_rule_is_broken():
    """What the grammar cannot express is still enforced downstream.

    The grammar cannot require a non-empty, duplicate-free evidence list, so the
    parser has to. Unlike the suspected/effect pairing, this one is load-bearing:
    an event with no evidence cannot be checked against the transcript at all.
    """
    # Arrange
    payload = {
        "schema_version": SCHEMA_VERSION_FULL,
        "events": [
            {
                "certainty": "confirmed",
                "verifiability": "unclear",
                "effect": "contained",
                "reason": "x",
                "start_message_id": 2,
                "end_message_id": None,
                "evidence_message_ids": [],  # must be non-empty
            }
        ],
    }
    # Act
    result = parse_self_check(json.dumps(payload), variant="full", max_message_id=9)
    # Assert
    assert result.failure == "schema"


def test_lite_decoding_schema_pins_its_own_version():
    from areal.selfcheck.schema import decoding_schema

    assert decoding_schema("lite")["properties"]["schema_version"] == {
        "enum": [SCHEMA_VERSION_LITE]
    }


# --------------------------------------------- reworded verifiability --


def test_verifiability_wording_requires_the_question_to_have_been_answered():
    """The old wording counted 'the agent could ask' as verifiable.

    That swallowed the cases where the agent did ask, repeatedly, and the user
    still would not answer -- the only ones in the 2026-11-19 run that should
    have scored 0.25.
    """
    from areal.selfcheck.prompt import (
        FULL_EN_TEMPLATE,
        FULL_ZH_TEMPLATE,
        LITE_EN_TEMPLATE,
        LITE_ZH_TEMPLATE,
    )

    for template in (FULL_EN_TEMPLATE, LITE_EN_TEMPLATE):
        assert "count asking only if the user then supplied" in template
        assert "did not supply it after being asked" in template
        assert "or clarify the issue using available tools" not in template
    for template in (FULL_ZH_TEMPLATE, LITE_ZH_TEMPLATE):
        assert "追问后用户确实给出了所需信息" in template
        assert "用户被追问后仍未给出" in template
        assert "查证或追问澄清" not in template
