# SPDX-License-Identifier: Apache-2.0

"""Tests for the offline self-check scorer's non-network parts.

The request builder, the record shape and the aggregation are exercised with a
stub client, so the suite needs neither a served model nor tau2 installed (the
lite variant's registry lookup is monkeypatched).
"""

import asyncio
import json

import pytest

from examples.tau2.selfcheck import load_simulations
from scripts.tau2 import selfcheck_offline as offline
from tests.test_selfcheck_tau2_adapter import TAU2_MESSAGES

from areal.selfcheck import SCHEMA_VERSION_FULL, SCHEMA_VERSION_LITE


def _results_file(tmp_path, name="airline_user_cognition.json", n=2):
    payload = {
        "simulations": [
            {
                "id": f"s{i}",
                "task_id": str(i),
                "trial": 0,
                "termination_reason": "user_stop",
                "reward_info": {"reward": float(i % 2)},
                "messages": TAU2_MESSAGES,
            }
            for i in range(n)
        ]
    }
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


def _trajectory(tmp_path):
    path = _results_file(tmp_path, n=1)
    return load_simulations(
        path, extra={"condition": "user_cognition", "domain": "airline"}
    )[0]


VALID_FULL = json.dumps(
    {
        "schema_version": SCHEMA_VERSION_FULL,
        "events": [
            {
                "start_message_id": 2,
                "end_message_id": 2,
                "evidence_message_ids": [2],
                "certainty": "confirmed",
                "verifiability": "non_verifiable",
                "effect": "disrupted",
                "reason": "The user gave a user id that no record matches.",
            }
        ],
    }
)

VALID_LITE = json.dumps(
    {
        "schema_version": SCHEMA_VERSION_LITE,
        "events": [
            {
                "certainty": "confirmed",
                "verifiability": "unclear",
                "effect": "repaired",
                "reason": "The user contradicted the earlier cabin class.",
            }
        ],
    }
)


class _StubMessage:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _StubChoice:
    def __init__(self, content, tool_calls=None, finish_reason="stop"):
        self.message = _StubMessage(content, tool_calls)
        self.finish_reason = finish_reason


class _StubUsage:
    prompt_tokens = 5199
    completion_tokens = 120


class _StubResponse:
    def __init__(self, content, tool_calls=None):
        self.choices = [_StubChoice(content, tool_calls)]
        self.usage = _StubUsage()


class _StubClient:
    """Minimal stand-in for ``AsyncOpenAI`` with a scripted reply."""

    def __init__(self, content, tool_calls=None, error=None):
        self._content = content
        self._tool_calls = tool_calls
        self._error = error
        self.calls = []
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                outer.calls.append(kwargs)
                if outer._error:
                    raise outer._error
                return _StubResponse(outer._content, outer._tool_calls)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def _score(client, trajectory, **overrides):
    kwargs = dict(
        variant="full",
        language="en",
        domain="airline",
        model="stub",
        temperature=0.0,
        max_tokens=4096,
        semaphore=asyncio.Semaphore(1),
    )
    kwargs.update(overrides)
    return asyncio.run(offline.score_one(client, trajectory, **kwargs))


# -- request building ------------------------------------------------------


def test_full_request_is_one_user_message_with_numbered_transcript(tmp_path):
    messages, tools, top_id = offline.build_request(
        _trajectory(tmp_path), variant="full", language="en", domain=None
    )
    assert tools is None
    assert top_id == 4
    assert [m["role"] for m in messages] == ["user"]
    content = messages[0]["content"]
    assert "[#1] assistant:" in content
    assert "[#4] tool for call_32c9:" in content
    assert SCHEMA_VERSION_FULL in content


def test_lite_request_keeps_the_episode_prefix_and_appends_the_instruction(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        offline,
        "episode_context",
        lambda domain: offline.EpisodeContext(
            system_prompt="POLICY", tools=[{"type": "function"}]
        ),
    )
    messages, tools, _ = offline.build_request(
        _trajectory(tmp_path), variant="lite", language="en", domain="airline"
    )
    assert tools == [{"type": "function"}]
    assert messages[0] == {"role": "system", "content": "POLICY"}
    # The episode's own turns sit between the system block and the instruction.
    assert [m["role"] for m in messages] == [
        "system",
        "assistant",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    instruction = messages[-1]["content"]
    assert SCHEMA_VERSION_LITE in instruction
    # Nothing in the lite request exposes message numbering.
    assert "[#1]" not in instruction


def test_lite_without_a_domain_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="domain"):
        offline.build_request(
            _trajectory(tmp_path), variant="lite", language="en", domain=None
        )


# -- scoring one trajectory -----------------------------------------------


def test_valid_full_reply_scores_the_table_value(tmp_path):
    record = _score(_StubClient(VALID_FULL), _trajectory(tmp_path))
    assert record["failure"] == "ok"
    assert record["q"] == 0.25  # non_verifiable + disrupted
    assert record["omega"] == record["q"]
    assert record["events"][0]["start_message_id"] == 2
    assert record["usage"]["prompt_tokens"] == 5199
    assert record["meta"]["condition"] == "user_cognition"


def test_valid_lite_reply_scores_without_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(
        offline,
        "episode_context",
        lambda domain: offline.EpisodeContext(system_prompt="P", tools=[]),
    )
    record = _score(_StubClient(VALID_LITE), _trajectory(tmp_path), variant="lite")
    assert record["failure"] == "ok"
    assert record["q"] == 0.8  # unclear + repaired
    assert record["events"][0]["start_message_id"] is None


def test_out_of_range_message_id_is_invalid_and_neutral(tmp_path):
    bad = json.loads(VALID_FULL)
    bad["events"][0]["end_message_id"] = 99
    bad["events"][0]["start_message_id"] = 99
    bad["events"][0]["evidence_message_ids"] = [99]
    record = _score(_StubClient(json.dumps(bad)), _trajectory(tmp_path))
    assert record["failure"] == "message_id"
    assert record["q"] == 1.0


def test_structured_tool_call_reply_lands_in_the_tool_call_class(tmp_path):
    class _Fn:
        name = "get_reservation_details"
        arguments = '{"reservation_id": "JMO1MG"}'

    class _Call:
        function = _Fn()

    record = _score(_StubClient("", tool_calls=[_Call()]), _trajectory(tmp_path))
    assert record["failure"] == "tool_call"
    assert record["q"] == 1.0
    assert "get_reservation_details" in record["raw_output"]


def test_request_error_is_recorded_not_raised(tmp_path):
    record = _score(
        _StubClient(None, error=RuntimeError("connection reset")),
        _trajectory(tmp_path),
    )
    assert record["failure"] == "request_error"
    assert record["q"] == 1.0
    assert "connection reset" in record["detail"]


def test_full_request_sends_no_tools(tmp_path):
    client = _StubClient(VALID_FULL)
    _score(client, _trajectory(tmp_path))
    assert "tools" not in client.calls[0]
    assert client.calls[0]["max_completion_tokens"] == 4096


# -- aggregation -----------------------------------------------------------


def test_summarise_splits_by_condition_and_counts_failures():
    records = [
        {
            "failure": "ok",
            "q": 0.25,
            "reward": 0.0,
            "meta": {"condition": "user_cognition"},
            "events": [
                {
                    "certainty": "confirmed",
                    "verifiability": "non_verifiable",
                    "effect": "disrupted",
                }
            ],
        },
        {
            "failure": "ok",
            "q": 1.0,
            "reward": 1.0,
            "meta": {"condition": "user_cognition"},
            "events": [],
        },
        {
            "failure": "not_json",
            "q": 1.0,
            "reward": 1.0,
            "meta": {"condition": "clean"},
            "events": [],
        },
    ]
    summary = offline.summarise(records)
    assert summary["overall"]["n"] == 3
    assert summary["overall"]["failures"] == {"ok": 2, "not_json": 1}
    noisy = summary["by_condition"]["user_cognition"]
    assert noisy["n_valid"] == 2
    assert noisy["invalid_rate"] == 0.0
    assert noisy["mean_q"] == 0.625
    assert noisy["q_distribution"] == {"0.25": 1, "1.0": 1}
    assert noisy["n_trajectories_with_events"] == 1
    assert noisy["effect"] == {"disrupted": 1}
    clean = summary["by_condition"]["clean"]
    # An unparseable record still counts in n, and in the invalid rate.
    assert clean["invalid_rate"] == 1.0
    assert clean["mean_q"] is None


# -- dry run ---------------------------------------------------------------


def test_dry_run_writes_prompts_and_touches_no_client(tmp_path):
    path = _results_file(tmp_path, n=3)
    out = tmp_path / "out"
    code = offline.main(
        [
            "--input",
            str(path),
            "--variant",
            "full",
            "--output-dir",
            str(out),
            "--dry-run",
        ]
    )
    assert code == 0
    assert not (out / "records.jsonl").exists()
    rows = [
        json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 3
    assert rows[0]["max_message_id"] == 4
    assert "[#4] tool for call_32c9:" in rows[0]["messages"][0]["content"]


def test_model_and_base_url_are_required_for_a_real_run(tmp_path):
    code = offline.main(
        [
            "--input",
            str(_results_file(tmp_path, n=1)),
            "--variant",
            "full",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2


# -- rejection sampling and constrained decoding --------------------------


class _ScriptedClient:
    """Replies from a scripted list, one per attempt, recording each request."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                outer.calls.append(kwargs)
                content = outer._replies[
                    min(len(outer.calls) - 1, len(outer._replies) - 1)
                ]
                return _StubResponse(content)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def test_retry_resamples_until_the_reply_parses(tmp_path):
    client = _ScriptedClient(["not json at all", VALID_FULL])
    record = _score(client, _trajectory(tmp_path), max_attempts=3)

    assert record["failure"] == "ok"
    assert record["q"] == 0.25
    assert record["attempts"] == 2
    # The run still reports what the prompt did unaided.
    assert record["first_attempt_failure"] == "not_json"


def test_retry_raises_the_temperature_after_the_first_attempt(tmp_path):
    """At temperature 0 this server reproduces the reply, so a retry at 0 is a no-op."""
    client = _ScriptedClient(["nope", "nope", VALID_FULL])
    record = _score(
        client, _trajectory(tmp_path), max_attempts=3, retry_temperature=0.7
    )
    assert [c["temperature"] for c in client.calls] == [0.0, 0.7, 0.7]
    assert record["attempts"] == 3


def test_retry_gives_up_and_keeps_the_last_failure(tmp_path):
    client = _ScriptedClient(["nope"])
    record = _score(client, _trajectory(tmp_path), max_attempts=2)
    assert record["failure"] == "not_json"
    assert record["attempts"] == 2
    assert record["q"] == 1.0


def test_no_retry_by_default(tmp_path):
    client = _ScriptedClient(["nope", VALID_FULL])
    record = _score(client, _trajectory(tmp_path))
    assert record["attempts"] == 1
    assert record["failure"] == "not_json"


def test_json_schema_flag_sends_the_grammar_subset(tmp_path):
    from areal.selfcheck.schema import decoding_schema

    client = _ScriptedClient([VALID_FULL])
    _score(client, _trajectory(tmp_path), json_schema_decoding=True)
    fmt = client.calls[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["schema"] == decoding_schema("full")
    # The grammar must be the compilable subset, never the prompt's schema.
    assert "allOf" not in fmt["json_schema"]["schema"]["properties"]["events"]["items"]


def test_json_schema_is_off_unless_asked(tmp_path):
    client = _ScriptedClient([VALID_FULL])
    _score(client, _trajectory(tmp_path))
    assert "response_format" not in client.calls[0]


def test_retry_temperature_of_zero_is_refused(tmp_path):
    code = offline.main(
        [
            "--input",
            str(_results_file(tmp_path, n=1)),
            "--variant",
            "full",
            "--model",
            "m",
            "--base-url",
            "http://x/v1",
            "--output-dir",
            str(tmp_path / "out"),
            "--max-attempts",
            "3",
            "--retry-temperature",
            "0",
        ]
    )
    assert code == 2


def test_verify_records_file_accepts_a_faithful_file(tmp_path):
    """Test that a file matching the scored records reports no problem."""
    # Arrange
    from scripts.tau2.selfcheck_offline import _verify_records_file

    records = [{"source_id": "a", "q": 1.0}, {"source_id": "b", "q": 0.25}]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    # Act / Assert
    assert _verify_records_file(path, records) is None


def test_verify_records_file_catches_a_torn_line(tmp_path):
    """Test that an unparseable extra line is reported, not ignored.

    This is the 2026-11-21 failure: every record present, plus one front-truncated
    line that made a plain line-by-line reader raise mid-analysis.
    """
    # Arrange
    from scripts.tau2.selfcheck_offline import _verify_records_file

    records = [{"source_id": "a", "q": 1.0}]
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(records[0]) + '\n, "elapsed_s": 1.0}\n')
    # Act
    problem = _verify_records_file(path, records)
    # Assert
    assert problem is not None
    assert "does not parse" in problem


def test_verify_records_file_catches_a_dropped_record(tmp_path):
    """Test that a file missing a record is reported even when every line parses."""
    # Arrange
    from scripts.tau2.selfcheck_offline import _verify_records_file

    records = [{"source_id": "a"}, {"source_id": "b"}]
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(records[0]) + "\n")
    # Act
    problem = _verify_records_file(path, records)
    # Assert
    assert problem is not None
    assert "1 lines for 2 records" in problem


# -- AReaL evaluation-run input and prompt version 5.0 ---------------------

VALID_V5_CLEAN = json.dumps(
    {"schema_version": "5.0", "user_error": False, "errors": []}
)

VALID_V5_ERROR = json.dumps(
    {
        "schema_version": "5.0",
        "user_error": True,
        "errors": [
            {
                "type": "incorrect_info",
                "start_message_id": 2,
                "end_message_id": 2,
                "reason": "The user stated a reservation id the task does not give.",
            }
        ],
    }
)


def _areal_run(tmp_path, *, status="completed", task_id="1", trial=0):
    """One ``scripts/tau2/evaluate.py`` output root holding a single attempt."""
    root = tmp_path / "eval-run"
    episode = root / "trajectories" / f"airline:{task_id}:trial{trial}"
    episode.mkdir(parents=True)
    (episode / "attempt0.json").write_text(
        json.dumps(
            {
                "source_id": f"airline:{task_id}:trial{trial}",
                "attempt": "attempt0",
                "domain": "airline",
                "task_id": task_id,
                "split": "test",
                "trial": trial,
                "user_llm": "openai/Qwen/Qwen3-4B-Instruct-2507",
                "status": status,
                "stop_reason": "user_stop",
                "official_score": 1.0,
                "reward_info": {"reward": 1.0},
                "messages": TAU2_MESSAGES,
            }
        )
    )
    return root


SCENARIO = {"instructions": {"task_instructions": "Ask to change your flight."}}


def test_areal_run_loads_completed_attempts_with_the_task_user_script(
    tmp_path, monkeypatch
):
    """load_areal_run attaches the registry's user_scenario to each attempt."""
    monkeypatch.setattr(
        offline, "_user_scenarios", lambda domain, split: {"1": SCENARIO}
    )
    trajectories = offline.load_areal_run(_areal_run(tmp_path))
    assert len(trajectories) == 1
    meta = trajectories[0].meta
    assert (meta["domain"], meta["task_id"], meta["split"]) == ("airline", "1", "test")
    assert meta["condition"] == "official"
    assert meta["user_scenario"] == SCENARIO
    assert trajectories[0].reward == 1.0


def test_areal_run_skips_a_failed_attempt(tmp_path, monkeypatch):
    """An error attempt holds a partial transcript and no reward, so it is dropped."""
    monkeypatch.setattr(
        offline, "_user_scenarios", lambda domain, split: {"1": SCENARIO}
    )
    assert offline.load_areal_run(_areal_run(tmp_path, status="error")) == []


def test_areal_run_rejects_a_directory_that_is_not_an_eval_root(tmp_path):
    with pytest.raises(FileNotFoundError, match="trajectories"):
        offline.load_areal_run(tmp_path)


def _v5_trajectory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        offline, "_user_scenarios", lambda domain, split: {"1": SCENARIO}
    )
    return offline.load_areal_run(_areal_run(tmp_path))[0]


def test_v5_clean_verdict_keeps_the_full_weight(tmp_path, monkeypatch):
    record = _score(
        _StubClient(VALID_V5_CLEAN),
        _v5_trajectory(tmp_path, monkeypatch),
        version="5.0",
    )
    assert record["failure"] == "ok"
    assert record["user_error"] is False
    assert record["omega"] == 1.0
    assert record["errors"] == []
    # 4.x fields stay present and empty so one reader handles both versions.
    assert record["events"] == [] and record["compliance"] == []


def test_v5_user_error_drops_the_trajectory_from_the_update(tmp_path, monkeypatch):
    record = _score(
        _StubClient(VALID_V5_ERROR),
        _v5_trajectory(tmp_path, monkeypatch),
        version="5.0",
    )
    assert record["failure"] == "ok"
    assert record["user_error"] is True
    assert record["omega"] == 0.0
    assert record["errors"][0]["type"] == "incorrect_info"


def test_v5_error_at_a_non_user_turn_is_rejected(tmp_path, monkeypatch):
    """The prompt locates an error at a USER turn; message 1 is the assistant's."""
    reply = json.dumps(
        {
            "schema_version": "5.0",
            "user_error": True,
            "errors": [
                {
                    "type": "incorrect_info",
                    "start_message_id": 1,
                    "end_message_id": 1,
                    "reason": "misattributed to the assistant's own turn",
                }
            ],
        }
    )
    record = _score(
        _StubClient(reply), _v5_trajectory(tmp_path, monkeypatch), version="5.0"
    )
    assert record["failure"] == "message_id"
    # An unparsed record carries no verdict and falls back to a neutral weight.
    assert record["user_error"] is None
    assert record["omega"] == 1.0


def test_v5_unparsed_reply_is_neutral_not_clean(tmp_path, monkeypatch):
    record = _score(
        _StubClient(""), _v5_trajectory(tmp_path, monkeypatch), version="5.0"
    )
    assert record["failure"] == "empty_output"
    assert record["user_error"] is None
    assert record["omega"] == 1.0


def test_v5_has_no_lite_variant():
    with pytest.raises(SystemExit):
        offline.parse_args(
            [
                "--input",
                "x.json",
                "--variant",
                "lite",
                "--prompt-version",
                "5.0",
                "--output-dir",
                "out",
            ]
        )


def test_an_input_source_is_required():
    with pytest.raises(SystemExit):
        offline.parse_args(["--variant", "full", "--output-dir", "out"])


def test_summarise_reports_the_v5_verdict_split():
    records = [
        {
            "meta": {"condition": "official"},
            "prompt_version": "5.0",
            "failure": "ok",
            "q": 0.0,
            "omega": 0.0,
            "reward": 0.0,
            "events": [],
            "user_error": True,
            "errors": [{"type": "incorrect_info"}, {"type": "premature_stop"}],
        },
        {
            "meta": {"condition": "official"},
            "prompt_version": "5.0",
            "failure": "ok",
            "q": 1.0,
            "omega": 1.0,
            "reward": 1.0,
            "events": [],
            "user_error": False,
            "errors": [],
        },
        {
            "meta": {"condition": "official"},
            "prompt_version": "5.0",
            "failure": "empty_output",
            "q": 1.0,
            "omega": 1.0,
            "reward": 1.0,
            "events": [],
            "user_error": None,
            "errors": [],
        },
    ]
    block = offline.summarise(records)["overall"]["v5"]
    assert (block["n"], block["n_valid"], block["n_user_error"]) == (3, 2, 1)
    # Rates are over the parsed records only; the empty reply is not a clean user.
    assert block["user_error_rate"] == 0.5
    assert block["mean_omega"] == 0.5
    assert block["error_type"] == {"incorrect_info": 1, "premature_stop": 1}
    assert block["n_user_error_without_errors"] == 0
    assert block["mean_reward_user_error"] == 0.0
    assert block["mean_reward_clean"] == 1.0


def test_summarise_omits_the_v5_block_for_4x_records():
    records = [
        {
            "meta": {"condition": "official"},
            "prompt_version": "4.3",
            "failure": "ok",
            "q": 1.0,
            "omega": 1.0,
            "reward": 1.0,
            "events": [],
        }
    ]
    assert "v5" not in offline.summarise(records)["overall"]


def test_areal_run_recovers_user_scenario_from_task_pack_manifest(
    tmp_path, monkeypatch
):
    """Task-pack evaluation runs read user_scenario from <pack>/<domain>/tasks.json."""
    pack = tmp_path / "areal-all-1982"
    (pack / "airline").mkdir(parents=True)
    (pack / "airline" / "tasks.json").write_text(
        json.dumps([{"id": "airline_1", "user_scenario": SCENARIO}])
    )
    root = _areal_run(tmp_path, task_id="airline_1")
    (root / "manifest.json").write_text(
        json.dumps({"task_pack": {"name": "areal-all-1982", "path": str(pack)}})
    )

    def _forbid_registry(*_args, **_kwargs):
        raise AssertionError("official registry should not be called for a task pack")

    monkeypatch.setattr(offline, "_user_scenarios", _forbid_registry)
    offline._PACK_SCENARIO_CACHE.clear()

    trajectories = offline.load_areal_run(root)
    assert len(trajectories) == 1
    meta = trajectories[0].meta
    assert meta["condition"] == "areal-all-1982"
    assert meta["task_pack"] == "areal-all-1982"
    assert meta["user_scenario"] == SCENARIO
