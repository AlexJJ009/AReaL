# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared self-check scorer that offline and online paths call.

The offline behaviour is covered through the offline script's wrappers in
``test_selfcheck_offline.py``; this file covers what the shared module adds:
an explicit lite context, and the retry bookkeeping when an attempt raises.
"""

import asyncio

import pytest

from examples.tau2 import selfcheck_scorer as scorer
from tests.test_selfcheck_offline import (
    VALID_FULL,
    _StubResponse,
    _trajectory,
)


class _FlakyClient:
    """Raises on the listed attempts, otherwise replies with *content*."""

    def __init__(self, content, raise_on):
        self._content = content
        self._raise_on = set(raise_on)
        self.calls = []
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                outer.calls.append(kwargs)
                if len(outer.calls) in outer._raise_on:
                    raise RuntimeError("connection reset")
                return _StubResponse(outer._content)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def _score(client, trajectory, **overrides):
    kwargs = dict(
        variant="full",
        language="en",
        context=None,
        model="stub",
        temperature=0.0,
        max_tokens=16,
        semaphore=asyncio.Semaphore(1),
    )
    kwargs.update(overrides)
    return asyncio.run(scorer.score_one(client, trajectory, **kwargs))


def test_score_one_request_error_then_valid_reply_records_first_failure(tmp_path):
    """Test that a retry after a raised request keeps the first attempt's class."""
    # Arrange
    client = _FlakyClient(VALID_FULL, raise_on=[1])
    # Act
    record = _score(client, _trajectory(tmp_path), max_attempts=3)
    # Assert
    assert len(client.calls) == 2
    assert record["failure"] == "ok"
    assert record["q"] == 0.25
    assert record["attempts"] == 2
    assert record["first_attempt_failure"] == "request_error"


def test_score_one_bad_reply_then_request_error_records_first_failure(tmp_path):
    """Test that a trailing request error does not overwrite the first class."""
    # Arrange
    client = _FlakyClient("not json at all", raise_on=[2])
    # Act
    record = _score(client, _trajectory(tmp_path), max_attempts=2)
    # Assert
    assert record["failure"] == "request_error"
    assert record["first_attempt_failure"] == "not_json"


def test_build_request_lite_uses_the_given_context(tmp_path):
    """Test that the lite request carries the caller's system prompt and tools."""
    # Arrange
    context = scorer.EpisodeContext(system_prompt="POLICY", tools=[{"x": 1}])
    # Act
    messages, tools, _ = scorer.build_request(
        _trajectory(tmp_path), variant="lite", language="en", context=context
    )
    # Assert
    assert messages[0] == {"role": "system", "content": "POLICY"}
    assert tools == [{"x": 1}]


def test_build_request_lite_without_context_raises(tmp_path):
    """Test that lite refuses to build a request with no episode context."""
    with pytest.raises(ValueError, match="EpisodeContext"):
        scorer.build_request(
            _trajectory(tmp_path), variant="lite", language="en", context=None
        )


def test_build_request_full_ignores_context(tmp_path):
    """Test that the full variant's request does not depend on the context."""
    # Arrange
    trajectory = _trajectory(tmp_path)
    context = scorer.EpisodeContext(system_prompt="POLICY", tools=[{"x": 1}])
    # Act
    with_ctx = scorer.build_request(
        trajectory, variant="full", language="en", context=context
    )
    without = scorer.build_request(
        trajectory, variant="full", language="en", context=None
    )
    # Assert
    assert with_ctx == without
    assert with_ctx[1] is None


# -- startup script coverage --------------------------------------------------


class _Scenario:
    def __init__(self, dumped):
        self._dumped = dumped

    def model_dump(self, mode):
        assert mode == "json"
        return self._dumped


class _Task:
    def __init__(self, dumped):
        self.user_scenario = None if dumped is None else _Scenario(dumped)


SCRIPTED = {"persona": "P", "instructions": {"reason_for_call": "Refund."}}


def _tasks_for(sources, calls):
    def tasks_for(domain, pack, split):
        calls.append((domain, pack, split))
        return sources[domain, pack, split]

    return tasks_for


def test_coverage_lists_tasks_without_a_script_and_loads_each_source_once():
    """I11: persona-only and absent scenarios fail; each source loads once."""
    # Arrange
    sources = {
        ("airline", None, "train"): {
            "1": _Task(SCRIPTED),
            "2": _Task({"persona": "Only a persona.", "instructions": None}),
        },
        ("retail", "/packs/v2", "train"): {
            "7": _Task(None),
            "8": _Task({"instructions": "Return the lamp."}),
        },
    }
    rows = [
        {"domain": "airline", "task_id": "1", "task_pack": None},
        {"domain": "airline", "task_id": "2", "task_pack": None},
        {"domain": "airline", "task_id": "2", "task_pack": None},  # repeat
        {"domain": "retail", "task_id": "7", "task_pack": "/packs/v2"},
        {"domain": "retail", "task_id": "8", "task_pack": "/packs/v2"},
    ]
    calls = []
    # Act
    missing = scorer.tasks_missing_user_script(rows, "4.3", _tasks_for(sources, calls))
    # Assert
    assert missing == ["airline/2", "/packs/v2:retail/7"]
    assert calls == [("airline", None, "train"), ("retail", "/packs/v2", "train")]


def test_coverage_is_not_checked_for_a_script_free_version():
    """Test that a version without a script block loads nothing."""
    # Arrange
    calls = []
    rows = [{"domain": "airline", "task_id": "2"}]
    # Act
    missing = scorer.tasks_missing_user_script(rows, "4.1", _tasks_for({}, calls))
    # Assert
    assert missing == [] and calls == []


def test_coverage_refuses_a_row_its_source_does_not_contain():
    """Test that an unknown task id is an error, not a silent pass."""
    sources = {("airline", None, "train"): {"1": _Task(SCRIPTED)}}
    rows = [{"domain": "airline", "task_id": "9"}]
    with pytest.raises(ValueError, match="airline/9 not found"):
        scorer.tasks_missing_user_script(rows, "4.3", _tasks_for(sources, []))
