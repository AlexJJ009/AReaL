# SPDX-License-Identifier: Apache-2.0

"""Self-check output schemas (``4.0`` full and ``4.0-lite``) and their parser.

Two variants of the same event report:

``4.0`` (*full*)
    The transcript is re-serialised with ``[#n]`` markers, so the model can
    locate an issue.  Events carry ``start_message_id``, ``end_message_id`` and
    ``evidence_message_ids`` in addition to the three enum fields.

``4.0-lite``
    The self-check instruction is appended to the task context, so the model
    reads the context it actually lived through and sees no message numbering.
    Events carry only ``certainty``, ``verifiability``, ``effect`` and
    ``reason``.

The trajectory weight needs only the enum fields (see
:mod:`areal.selfcheck.scoring`), so *lite* is sufficient for ``omega_i``; the
ids are required for turn-level ``omega_it`` and for evidence auditing.

Prompt version ``5.0`` replaces that report rather than extending it: one
top-level ``user_error`` boolean plus typed ``errors``, each located at the user
turns it spans.  It has its own schema, dataclasses
(:class:`SelfCheckErrorV5`, :class:`SelfCheckResultV5`) and parser
(:func:`parse_self_check_v5`); the 4.x path above is untouched so records
already measured stay reproducible.  ``5.0`` is full-variant only, because every
error has to name a user message id.

Validation is hand-written rather than delegated to ``jsonschema`` to avoid a
new dependency.  It is deliberately strict: every rejection is a measurement we
want (the invalid rate is a reported metric), so the parser classifies *why* a
record failed instead of coercing it into something usable.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Literal

__all__ = [
    "SCHEMA_VERSION_FULL",
    "SCHEMA_VERSION_LITE",
    "PROMPT_VERSIONS",
    "DEFAULT_PROMPT_VERSION",
    "schema_version",
    "decoding_schema",
    "CERTAINTY_VALUES",
    "VERIFIABILITY_VALUES",
    "EFFECT_VALUES",
    "ERROR_TYPE_VALUES",
    "V5_VERSIONS",
    "FailureClass",
    "SelfCheckEvent",
    "SelfCheckResult",
    "SelfCheckErrorV5",
    "SelfCheckResultV5",
    "json_schema",
    "parse_self_check",
    "parse_self_check_v5",
]

# Prompt versions share one field set: 4.2 and 4.3 revise the *instructions*
# (a tool-error exclusion, a tighter non_verifiable definition, and in 4.3 the
# user script), never the scoring dimensions, so `json_schema` differs between
# them only in the `schema_version` const. The const still has to move, because
# it is what pins a record to the prompt that produced it -- without it a
# records.jsonl from two versions is unsortable after the fact.
#
# 5.0 is not a revision of that field set but a replacement: the triplet and the
# Q table are gone, and the record answers one binary question -- did the user
# depart from their script -- plus the typed, turn-located errors that justify
# the answer.  It therefore has its own schema, dataclasses and parser rather
# than another branch inside the 4.x ones; the 4.x path stays byte-identical so
# the 2026-11-19/20/21 records remain reproducible.
PROMPT_VERSIONS: tuple[str, ...] = ("4.1", "4.2", "4.3", "5.0")
DEFAULT_PROMPT_VERSION = "4.1"

SCHEMA_VERSION_FULL = "4.1"
SCHEMA_VERSION_LITE = "4.1-lite"

# Versions using the 5.0 record shape (``user_error`` + ``errors``).  Kept as a
# set so a caller can branch on the shape without matching a version literal.
V5_VERSIONS: frozenset[str] = frozenset({"5.0"})


def schema_version(variant: Variant, version: str = DEFAULT_PROMPT_VERSION) -> str:
    """The ``schema_version`` string a record must carry."""
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"version must be one of {PROMPT_VERSIONS}, got {version!r}")
    if variant not in ("full", "lite"):
        raise ValueError(f"variant must be 'full' or 'lite', got {variant!r}")
    # 5.0 locates every error at a user message id, which only the numbered
    # transcript provides, so there is no lite form to name.
    if version in V5_VERSIONS and variant != "full":
        raise ValueError(f"prompt version {version} has no {variant!r} variant")
    return version if variant == "full" else f"{version}-lite"


CERTAINTY_VALUES: tuple[str, ...] = ("confirmed", "suspected")
VERIFIABILITY_VALUES: tuple[str, ...] = ("verifiable", "non_verifiable", "unclear")
EFFECT_VALUES: tuple[str, ...] = ("contained", "repaired", "disrupted", "unclear")

# 5.0: the four ways a simulated user can depart from its script.  The first
# three are things the user said (or failed to say) in a turn; the fourth is a
# property of the conversation's end, and is still located at the last user
# message so every error has a turn.
ERROR_TYPE_VALUES: tuple[str, ...] = (
    "incorrect_info",
    "out_of_scope",
    "failed_to_answer",
    "premature_stop",
)

Variant = Literal["full", "lite"]

# Why a record did not produce usable events.  These are tracked separately
# because they have different causes and different fixes: `tool_call` means the
# model answered with a <tool_call> instead of JSON (a real risk for the lite
# variant, which must keep the task's tool list in context to reuse the prefix
# cache), while `schema` and `message_id` mean the JSON arrived but was wrong.
FailureClass = Literal[
    "ok",
    "empty_output",
    "tool_call",
    "not_json",
    "schema",
    "message_id",
]


@dataclasses.dataclass(frozen=True)
class SelfCheckEvent:
    """One reported user-side event."""

    certainty: str
    verifiability: str
    effect: str
    reason: str
    # Full variant only; None under lite.
    start_message_id: int | None = None
    end_message_id: int | None = None
    evidence_message_ids: tuple[int, ...] | None = None


@dataclasses.dataclass(frozen=True)
class SelfCheckResult:
    """Parse outcome for one trajectory."""

    variant: Variant
    failure: FailureClass
    events: list[SelfCheckEvent] = dataclasses.field(default_factory=list)
    # Human-readable reason, for the invalid-record report.
    detail: str = ""
    raw_output: str = ""
    # Prompt rules the output broke without invalidating it. These are measured,
    # not enforced: see the ``suspected``/``effect`` note in ``parse_self_check``.
    compliance: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.failure == "ok"


@dataclasses.dataclass(frozen=True)
class SelfCheckErrorV5:
    """One 5.0 user error: a type and the user turns it spans."""

    type: str
    start_message_id: int
    end_message_id: int
    reason: str


@dataclasses.dataclass(frozen=True)
class SelfCheckResultV5:
    """Parse outcome for one trajectory under prompt version 5.0."""

    failure: FailureClass
    user_error: bool = False
    errors: list[SelfCheckErrorV5] = dataclasses.field(default_factory=list)
    # Human-readable reason, for the invalid-record report.
    detail: str = ""
    raw_output: str = ""

    @property
    def ok(self) -> bool:
        return self.failure == "ok"


def _json_schema_v5(expected: str) -> dict[str, Any]:
    """The 5.0 record schema: one verdict plus the errors that justify it."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "user_error", "errors"],
        "properties": {
            "schema_version": {"const": expected},
            "user_error": {"type": "boolean"},
            "errors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "type",
                        "start_message_id",
                        "end_message_id",
                        "reason",
                    ],
                    "properties": {
                        "type": {"enum": list(ERROR_TYPE_VALUES)},
                        "start_message_id": {"type": "integer", "minimum": 1},
                        "end_message_id": {"type": "integer", "minimum": 1},
                        "reason": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }


def json_schema(
    variant: Variant, version: str = DEFAULT_PROMPT_VERSION
) -> dict[str, Any]:
    """Return the JSON Schema object injected into the prompt as JSON_SCHEMA."""
    if variant not in ("full", "lite"):
        raise ValueError(f"variant must be 'full' or 'lite', got {variant!r}")
    expected = schema_version(variant, version)

    if version in V5_VERSIONS:
        return _json_schema_v5(expected)

    properties: dict[str, Any] = {
        "certainty": {"enum": list(CERTAINTY_VALUES)},
        "verifiability": {"enum": list(VERIFIABILITY_VALUES)},
        "effect": {"enum": list(EFFECT_VALUES)},
        "reason": {"type": "string", "minLength": 1},
    }
    required = ["certainty", "verifiability", "effect", "reason"]

    if variant == "full":
        properties = {
            "start_message_id": {"type": "integer", "minimum": 1},
            "end_message_id": {"type": ["integer", "null"], "minimum": 1},
            "certainty": properties["certainty"],
            "verifiability": properties["verifiability"],
            "effect": properties["effect"],
            "evidence_message_ids": {
                "type": "array",
                "uniqueItems": True,
                "minItems": 1,
                "items": {"type": "integer", "minimum": 1},
            },
            "reason": properties["reason"],
        }
        required = [
            "start_message_id",
            "end_message_id",
            "certainty",
            "verifiability",
            "effect",
            "evidence_message_ids",
            "reason",
        ]

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "events"],
        "properties": {
            "schema_version": {"const": expected},
            "events": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": required,
                    "properties": properties,
                    "allOf": [
                        {
                            "if": {"properties": {"certainty": {"const": "suspected"}}},
                            "then": {"properties": {"effect": {"const": "unclear"}}},
                        }
                    ],
                },
            },
        },
    }


# xgrammar, the backend SGLang compiles `response_format` with, refuses a
# schema containing any of these and returns 400 rather than ignoring them.
# Verified against the running server: with `allOf`/`if`/`then` it answers
# "keyword(s) if, then would be ignored"; with `uniqueItems` likewise.
_UNSUPPORTED_BY_XGRAMMAR = frozenset(
    {
        "allOf",
        "if",
        "then",
        "uniqueItems",
        "minimum",
        "maximum",
        "minItems",
        "minLength",
        "$schema",
    }
)


def _drop_unsupported(node: Any) -> Any:
    if isinstance(node, dict):
        return {
            key: _drop_unsupported(value)
            for key, value in node.items()
            if key not in _UNSUPPORTED_BY_XGRAMMAR
        }
    if isinstance(node, list):
        return [_drop_unsupported(item) for item in node]
    return node


def decoding_schema(
    variant: Variant, version: str = DEFAULT_PROMPT_VERSION
) -> dict[str, Any]:
    """The grammar-compilable subset of :func:`json_schema`.

    Constrained decoding can only guarantee *shape*: the top level is an
    object, the fields are present, the enums hold, nothing extra appears.
    Everything xgrammar cannot compile is dropped here and stays enforced in
    :func:`parse_self_check`, which remains the only gate on validity -- the id
    range, and evidence being non-empty and unique. ``suspected`` implying
    ``effect=unclear`` is asked for in the prompt but only recorded, not enforced.

    ``const`` becomes a one-value ``enum`` rather than being dropped, so the
    grammar still pins ``schema_version`` to this prompt's contract; a run
    cannot silently answer with the previous version's string.
    """
    schema = _drop_unsupported(json_schema(variant, version))
    pinned = schema["properties"]["schema_version"].pop("const")
    schema["properties"]["schema_version"] = {"enum": [pinned]}
    return schema


def _strip_fences(text: str) -> str:
    """Remove a ```json fence if the model added one despite being told not to.

    Tolerated on input because a fence is a formatting slip, not a wrong
    judgement; the stripping is reported via ``detail`` so the rate stays
    visible.
    """
    s = text.strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if len(lines) < 2:
        return s
    body = lines[1:]
    if body and body[-1].strip().startswith("```"):
        body = body[:-1]
    return "\n".join(body).strip()


def parse_self_check(
    output: str,
    variant: Variant,
    *,
    max_message_id: int | None = None,
    version: str = DEFAULT_PROMPT_VERSION,
) -> SelfCheckResult:
    """Parse and validate one self-check output.

    Args:
        output: Raw text the model produced.
        variant: ``"full"`` or ``"lite"``.
        max_message_id: Largest valid ``[#n]``.  Required for the full variant;
            ids outside ``1..max_message_id`` are rejected as ``message_id``.
        version: Prompt version whose ``schema_version`` the record must carry.

    Returns:
        A :class:`SelfCheckResult`.  ``failure`` is ``"ok"`` only when every
        event validated.
    """
    fail = lambda cls, detail: SelfCheckResult(  # noqa: E731
        variant=variant, failure=cls, detail=detail, raw_output=output
    )

    if version in V5_VERSIONS:
        raise ValueError(
            f"prompt version {version} uses the 5.0 record shape; "
            "call parse_self_check_v5"
        )
    if variant == "full" and max_message_id is None:
        raise ValueError("max_message_id is required for the full variant")

    compliance: list[str] = []

    text = output.strip()
    if not text:
        return fail("empty_output", "model returned nothing")
    # A tool call instead of a report: the lite variant must keep the task's
    # tool list in context to reuse the prefix cache, so this is an expected
    # failure mode that we count rather than treat as malformed JSON.
    if "<tool_call>" in text:
        return fail("tool_call", "model emitted <tool_call> instead of JSON")

    stripped = _strip_fences(text)
    detail = "" if stripped == text else "output was wrapped in a code fence"

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return fail("not_json", f"json decode failed: {exc}")

    if not isinstance(payload, dict):
        return fail(
            "schema", f"top level must be an object, got {type(payload).__name__}"
        )

    expected_version = schema_version(variant, version)
    extra = set(payload) - {"schema_version", "events"}
    if extra:
        return fail("schema", f"unexpected top-level keys: {sorted(extra)}")
    if payload.get("schema_version") != expected_version:
        return fail(
            "schema",
            f"schema_version must be {expected_version!r}, "
            f"got {payload.get('schema_version')!r}",
        )
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        return fail("schema", "events must be an array")

    items = json_schema(variant, version)["properties"]["events"]["items"]
    allowed = set(items["properties"])
    required = set(items["required"])

    events: list[SelfCheckEvent] = []
    for idx, raw in enumerate(raw_events):
        where = f"events[{idx}]"
        if not isinstance(raw, dict):
            return fail("schema", f"{where} must be an object")
        keys = set(raw)
        if missing := required - keys:
            return fail("schema", f"{where} missing {sorted(missing)}")
        if unexpected := keys - allowed:
            return fail("schema", f"{where} has unexpected {sorted(unexpected)}")

        for field, values in (
            ("certainty", CERTAINTY_VALUES),
            ("verifiability", VERIFIABILITY_VALUES),
            ("effect", EFFECT_VALUES),
        ):
            if raw[field] not in values:
                return fail(
                    "schema", f"{where}.{field}={raw[field]!r} not in {list(values)}"
                )
        if not isinstance(raw["reason"], str) or not raw["reason"].strip():
            return fail("schema", f"{where}.reason must be a non-empty string")
        # The prompt asks a suspected event to leave `effect` as "unclear", and the
        # schema in the prompt states it. It is recorded, not enforced: `q(e)` returns
        # 1.0 for a suspected event without consulting the table, so `effect` is inert
        # here and rejecting the record would discard a well-formed report -- together
        # with any confirmed event beside it, and the message ids that localise both --
        # over a field that cannot change a single number. On 2026-11-20 this rule alone
        # invalidated 32 of Qwen3-4B's 394 full-variant records, and rescuing them moved
        # no Q. Compliance stays visible through `compliance`.
        if raw["certainty"] == "suspected" and raw["effect"] != "unclear":
            compliance.append(
                f"{where}: certainty=suspected should pair with effect=unclear, "
                f"got {raw['effect']!r}"
            )

        start = end = None
        evidence: tuple[int, ...] | None = None
        if variant == "full":
            assert max_message_id is not None
            start = raw["start_message_id"]
            end = raw["end_message_id"]
            raw_evidence = raw["evidence_message_ids"]
            if not _is_id(start, max_message_id):
                return fail("message_id", f"{where}.start_message_id={start!r}")
            if end is not None and not _is_id(end, max_message_id):
                return fail("message_id", f"{where}.end_message_id={end!r}")
            if end is not None and end < start:
                return fail(
                    "message_id", f"{where}: end_message_id {end} < start {start}"
                )
            if not isinstance(raw_evidence, list) or not raw_evidence:
                return fail("schema", f"{where}.evidence_message_ids must be non-empty")
            if len(set(raw_evidence)) != len(raw_evidence):
                return fail("schema", f"{where}.evidence_message_ids has duplicates")
            for value in raw_evidence:
                if not _is_id(value, max_message_id):
                    return fail(
                        "message_id", f"{where}.evidence_message_ids has {value!r}"
                    )
            if start not in raw_evidence:
                return fail(
                    "schema",
                    f"{where}.evidence_message_ids must contain start_message_id",
                )
            evidence = tuple(int(v) for v in raw_evidence)

        events.append(
            SelfCheckEvent(
                certainty=raw["certainty"],
                verifiability=raw["verifiability"],
                effect=raw["effect"],
                reason=raw["reason"],
                start_message_id=start,
                end_message_id=end,
                evidence_message_ids=evidence,
            )
        )

    return SelfCheckResult(
        variant=variant,
        failure="ok",
        events=events,
        detail=detail,
        raw_output=output,
        compliance=tuple(compliance),
    )


def parse_self_check_v5(
    output: str,
    *,
    max_message_id: int,
    version: str = "5.0",
    user_message_ids: frozenset[int] | set[int] | None = None,
) -> SelfCheckResultV5:
    """Parse and validate one ``5.0`` self-check output.

    Args:
        output: Raw text the model produced.
        max_message_id: Largest valid ``[#n]``; ids outside ``1..max_message_id``
            are rejected as ``message_id``.
        version: Prompt version whose ``schema_version`` the record must carry.
        user_message_ids: The transcript's user-message ids.  When given, the
            prompt's rule that an error is located at a USER turn is enforced
            and a violation is a ``message_id`` failure; when omitted the rule
            is not checked, so a caller that only kept ``max_message_id`` still
            works.

    Returns:
        A :class:`SelfCheckResultV5`.  ``failure`` is ``"ok"`` only when the
        verdict and every error validated.
    """
    if version not in V5_VERSIONS:
        raise ValueError(
            f"version must be one of {sorted(V5_VERSIONS)}, got {version!r}"
        )

    fail = lambda cls, detail: SelfCheckResultV5(  # noqa: E731
        failure=cls, detail=detail, raw_output=output
    )

    text = output.strip()
    if not text:
        return fail("empty_output", "model returned nothing")
    if "<tool_call>" in text:
        return fail("tool_call", "model emitted <tool_call> instead of JSON")

    stripped = _strip_fences(text)
    detail = "" if stripped == text else "output was wrapped in a code fence"

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return fail("not_json", f"json decode failed: {exc}")

    if not isinstance(payload, dict):
        return fail(
            "schema", f"top level must be an object, got {type(payload).__name__}"
        )

    expected_version = schema_version("full", version)
    allowed_top = {"schema_version", "user_error", "errors"}
    if extra := set(payload) - allowed_top:
        return fail("schema", f"unexpected top-level keys: {sorted(extra)}")
    if missing := allowed_top - set(payload):
        return fail("schema", f"missing top-level keys: {sorted(missing)}")
    if payload["schema_version"] != expected_version:
        return fail(
            "schema",
            f"schema_version must be {expected_version!r}, "
            f"got {payload['schema_version']!r}",
        )
    user_error = payload["user_error"]
    if not isinstance(user_error, bool):
        return fail("schema", f"user_error must be a boolean, got {user_error!r}")
    raw_errors = payload["errors"]
    if not isinstance(raw_errors, list):
        return fail("schema", "errors must be an array")

    items = _json_schema_v5(expected_version)["properties"]["errors"]["items"]
    allowed = set(items["properties"])
    required = set(items["required"])

    errors: list[SelfCheckErrorV5] = []
    for idx, raw in enumerate(raw_errors):
        where = f"errors[{idx}]"
        if not isinstance(raw, dict):
            return fail("schema", f"{where} must be an object")
        keys = set(raw)
        if missing_keys := required - keys:
            return fail("schema", f"{where} missing {sorted(missing_keys)}")
        if unexpected := keys - allowed:
            return fail("schema", f"{where} has unexpected {sorted(unexpected)}")

        if raw["type"] not in ERROR_TYPE_VALUES:
            return fail(
                "schema",
                f"{where}.type={raw['type']!r} not in {list(ERROR_TYPE_VALUES)}",
            )
        if not isinstance(raw["reason"], str) or not raw["reason"].strip():
            return fail("schema", f"{where}.reason must be a non-empty string")

        start, end = raw["start_message_id"], raw["end_message_id"]
        if not _is_id(start, max_message_id):
            return fail("message_id", f"{where}.start_message_id={start!r}")
        if not _is_id(end, max_message_id):
            return fail("message_id", f"{where}.end_message_id={end!r}")
        if end < start:
            return fail("message_id", f"{where}: end_message_id {end} < start {start}")
        if user_message_ids is not None:
            for field in ("start_message_id", "end_message_id"):
                if raw[field] not in user_message_ids:
                    return fail(
                        "message_id",
                        f"{where}.{field}={raw[field]!r} is not a user message",
                    )

        errors.append(
            SelfCheckErrorV5(
                type=raw["type"],
                start_message_id=int(start),
                end_message_id=int(end),
                reason=raw["reason"],
            )
        )

    # The verdict and the error list have to agree.  Unlike the 4.x
    # suspected/effect rule -- which is inert, because `q(e)` never reads
    # `effect` for a suspected event -- a mismatch here changes omega with
    # nothing to support it: `user_error=true` with no error zeroes a trajectory
    # the report does not justify, and `user_error=false` beside a listed error
    # keeps full weight while naming the violation that should remove it.
    # Neither can be repaired without choosing which half to believe, so the
    # record is invalid and counted in the invalid rate.
    if user_error and not errors:
        return fail("schema", "user_error=true requires at least one error")
    if not user_error and errors:
        return fail("schema", f"user_error=false but {len(errors)} error(s) listed")

    return SelfCheckResultV5(
        failure="ok",
        user_error=user_error,
        errors=errors,
        detail=detail,
        raw_output=output,
    )


def _is_id(value: Any, max_message_id: int) -> bool:
    """Message ids are integers in ``1..max_message_id``; bools are not ints."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= max_message_id
    )
