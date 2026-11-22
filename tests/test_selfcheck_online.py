# SPDX-License-Identifier: Apache-2.0

"""Online self-check: rollout metadata, tensor columns and the scorer step.

Invariants from the online design (section 3.7):

* I1  self-check metadata adds columns and changes no existing tensor key;
* I3  a scorer failure never escapes ``run()`` (which would replay the episode);
* I4  with self-check off no ``selfcheck_*`` key appears anywhere;
* I8  ``selfcheck_turn_q`` must have one entry per generated segment;
* I10 the online request is byte-identical to the offline one.

Tests that drive ``Tau2AgentWorkflow`` import tau2 and skip where it is not
installed; the scorer logic they wrap is covered here without tau2.
"""

import asyncio
import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.tau2 import selfcheck_scorer as scorer
from examples.tau2.selfcheck import load_simulations
from tests.test_selfcheck_offline import VALID_FULL, _StubResponse
from tests.test_selfcheck_tau2_adapter import TAU2_MESSAGES

from areal.experimental.openai.types import (
    AgentWorkflowResult,
    InteractionWithTokenLogpReward,
)
from areal.utils.data import concat_padded_tensors, drop_non_model_forward_metadata

EXISTING_KEYS = (
    "input_ids",
    "loss_mask",
    "action_origin_mask",
    "logprobs",
    "versions",
    "turn_ids",
    "attention_mask",
    "rewards",
    "original_rewards",
    "terminated",
    "truncated",
    "bootstrap_mask",
    "episode_ids",
    "task_budget_failure",
)

# The same reply, stamped with the 4.3 schema version the online default uses.
VALID_FULL_43 = json.dumps({**json.loads(VALID_FULL), "schema_version": "4.3"})

SELFCHECK_METADATA = {
    "selfcheck_q": 0.5,
    "selfcheck_status": 0,
    "selfcheck_elapsed_s": 12.5,
}

USER_SCENARIO = {
    "persona": "A frequent flyer.",
    "instructions": {
        "reason_for_call": "Upgrade reservation JMO1MG to business.",
        "known_info": "User id anya_garcia_5901.",
        "unknown_info": "The fare difference.",
        "task_instructions": "Insist on the upgrade.",
    },
}


# -- tensor pipeline --------------------------------------------------------


def _interaction(inputs, outputs, parent=None):
    return InteractionWithTokenLogpReward(
        model_response=SimpleNamespace(
            input_tokens=inputs,
            output_tokens=outputs,
            input_len=len(inputs),
            output_len=len(outputs),
            output_logprobs=[-0.2] * len(outputs),
            output_versions=[1] * len(outputs),
        ),
        parent=parent,
        chat_template_type="concat",
    )


def _three_turns(extra_child=False):
    """Prompt(2) gen(2) | obs(1) gen(3) | obs(2) gen(1): turn ids 0, 1, 2."""
    first = _interaction([7, 7], [1, 1])
    second = _interaction([7, 7, 1, 1, 8], [2, 2, 2], parent=first)
    third = _interaction([7, 7, 1, 1, 8, 2, 2, 2, 9, 9], [3], parent=second)
    if not extra_child:
        return third
    return _interaction([7, 7, 1, 1, 8, 2, 2, 2, 9, 9, 3, 6], [4, 4], parent=third)


def _export(interaction, metadata):
    interaction.apply_episode_result(
        AgentWorkflowResult(
            reward=0.0, terminated=True, truncated=False, metadata=metadata
        ),
        episode_id=5,
    )
    return interaction.to_tensor_dict()


def _assert_existing_keys_equal(left, right):
    for key in EXISTING_KEYS:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


def test_selfcheck_metadata_leaves_existing_tensor_keys_unchanged():
    """I1: the self-check columns are additions; every existing key is identical."""
    # Arrange
    metadata = {**SELFCHECK_METADATA, "selfcheck_turn_q": [0.25, 0.5, 0.8]}

    # Act
    plain = _export(_three_turns(), {})
    scored = _export(_three_turns(), metadata)

    # Assert
    _assert_existing_keys_equal(plain, scored)
    assert plain["loss_mask"].sum() == scored["loss_mask"].sum()
    assert set(scored) - set(plain) == {
        "selfcheck_q",
        "selfcheck_status",
        "selfcheck_elapsed_s",
        "selfcheck_turn_q",
    }


def test_extra_policy_call_changes_existing_tensor_keys():
    """I1 control: a scorer call routed through the session would show up."""
    # Arrange: one more child interaction, as a misrouted scorer call would add.
    plain = _export(_three_turns(), {})
    polluted = _export(_three_turns(extra_child=True), SELFCHECK_METADATA)

    # Act / Assert
    with pytest.raises(AssertionError):
        _assert_existing_keys_equal(plain, polluted)


def test_selfcheck_scalars_have_the_documented_dtype_and_shape():
    """The three scalars are [1] columns: f32, i8, f32."""
    # Act
    result = _export(_three_turns(), SELFCHECK_METADATA)

    # Assert
    torch.testing.assert_close(
        result["selfcheck_q"], torch.tensor([0.5], dtype=torch.float32)
    )
    torch.testing.assert_close(
        result["selfcheck_status"], torch.tensor([0], dtype=torch.int8)
    )
    torch.testing.assert_close(
        result["selfcheck_elapsed_s"], torch.tensor([12.5], dtype=torch.float32)
    )
    assert "selfcheck_turn_q" not in result


def test_selfcheck_turn_q_maps_each_generated_token_to_its_turn():
    """Turn q aligns with turn_ids; context tokens keep 1.0."""
    # Act
    result = _export(
        _three_turns(), {**SELFCHECK_METADATA, "selfcheck_turn_q": [0.25, 0.5, 0.8]}
    )

    # Assert
    expected = torch.tensor([[1.0, 1.0, 0.25, 0.25, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 0.8]])
    assert result["selfcheck_turn_q"].shape == result["input_ids"].shape
    torch.testing.assert_close(result["selfcheck_turn_q"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("turn_q", [[0.25, 0.5], [0.25, 0.5, 0.8, 1.0]])
def test_selfcheck_turn_q_length_mismatch_raises(turn_q):
    """I8: a turn list that does not match the generated segments is refused."""
    with pytest.raises(ValueError, match="generated segments"):
        _export(_three_turns(), {**SELFCHECK_METADATA, "selfcheck_turn_q": turn_q})


@pytest.mark.parametrize(
    "metadata",
    [
        {"selfcheck_q": 0.5},
        {**SELFCHECK_METADATA, "selfcheck_q": 1.5},
        {**SELFCHECK_METADATA, "selfcheck_status": True},
        {**SELFCHECK_METADATA, "selfcheck_elapsed_s": float("nan")},
        {**SELFCHECK_METADATA, "selfcheck_turn_q": [0.5, 0.5, 2.0]},
    ],
)
def test_malformed_selfcheck_metadata_raises(metadata):
    """Partial or out-of-range self-check metadata is refused, not coerced."""
    with pytest.raises(ValueError):
        _export(_three_turns(), metadata)


def test_selfcheck_columns_survive_the_flagged_boundary_branch():
    """The flagged-boundary branch returns early; self-check keys still appear."""
    # Arrange: kinds 1, 2, 4 for the three turns, the first one flagged.
    metadata = {
        **SELFCHECK_METADATA,
        "selfcheck_turn_q": [0.25, 0.5, 0.8],
        "user_boundary_types": [1, 2, 4],
        "user_boundary_flags": [True, False, False],
        "user_boundary_detectors": ["U1", None, None],
        "user_td_beta_flagged": 0.0,
    }

    # Act
    result = _export(_three_turns(), metadata)

    # Assert
    assert "user_boundary_flags" in result
    for key in (
        "selfcheck_q",
        "selfcheck_status",
        "selfcheck_elapsed_s",
        "selfcheck_turn_q",
    ):
        assert key in result


def test_selfcheck_off_adds_no_tensor_keys():
    """I4 (tensors): without self-check metadata no selfcheck_* column exists."""
    result = _export(_three_turns(), {"official_score": 0.0})
    assert not [key for key in result if key.startswith("selfcheck")]


def test_selfcheck_columns_are_dropped_from_model_forward():
    """The new columns are metadata, not model inputs."""
    # Arrange
    payload = dict(
        _export(
            _three_turns(),
            {**SELFCHECK_METADATA, "selfcheck_turn_q": [0.25, 0.5, 0.8]},
        )
    )

    # Act
    drop_non_model_forward_metadata(payload)

    # Assert
    assert not [key for key in payload if key.startswith("selfcheck")]


def test_selfcheck_columns_keep_dtype_and_shape_through_batch_concat():
    """Two episodes of different lengths stack into [B] scalars and [B, Tmax]."""
    # Arrange
    short = _export(
        _interaction([7, 7], [1, 1]),
        {**SELFCHECK_METADATA, "selfcheck_status": 2, "selfcheck_turn_q": [0.4]},
    )
    long = _export(
        _three_turns(), {**SELFCHECK_METADATA, "selfcheck_turn_q": [0.25, 0.5, 0.8]}
    )

    # Act
    batch = concat_padded_tensors([short, long])

    # Assert
    assert batch["selfcheck_q"].dtype == torch.float32
    assert batch["selfcheck_q"].shape == (2,)
    torch.testing.assert_close(
        batch["selfcheck_status"], torch.tensor([2, 0], dtype=torch.int8)
    )
    assert batch["selfcheck_elapsed_s"].shape == (2,)
    assert batch["selfcheck_turn_q"].shape == batch["input_ids"].shape == (2, 11)
    # Padding takes concat_padded_tensors' pad value (0.0) under a zero
    # attention mask; real context tokens keep 1.0.
    torch.testing.assert_close(
        batch["selfcheck_turn_q"][0],
        torch.tensor([1.0, 1.0, 0.4, 0.4] + [0.0] * 7),
        rtol=0,
        atol=0,
    )


def test_exported_episodes_feed_attach_with_require_column():
    """The real tensor export carries every column the trainer requires."""
    from examples.tau2.selfcheck_weights import attach_selfcheck_weights

    # Arrange: _export marks both episodes failed, so omega = Q.
    groups = [
        _export(_three_turns(), {**SELFCHECK_METADATA, "selfcheck_q": 0.25}),
        _export(_three_turns(), {**SELFCHECK_METADATA, "selfcheck_status": 2}),
    ]

    # Act
    stats = attach_selfcheck_weights(groups, require_column=True)

    # Assert
    torch.testing.assert_close(
        groups[0]["selfcheck_weight"],
        torch.full(groups[0]["input_ids"].shape, 0.25),
        rtol=0,
        atol=0,
    )
    assert stats["selfcheck/request_error"] == 0.5
    assert stats["selfcheck/elapsed_p50"] == SELFCHECK_METADATA["selfcheck_elapsed_s"]


def test_exported_episode_without_selfcheck_is_refused_by_attach():
    """I4 control on real tensors: an unscored export cannot pass as Q=1."""
    from examples.tau2.selfcheck_weights import attach_selfcheck_weights

    groups = [_export(_three_turns(), {})]
    with pytest.raises(ValueError, match="no selfcheck_q column"):
        attach_selfcheck_weights(groups, require_column=True)


# -- scorer step ------------------------------------------------------------


class _Msg:
    """A tau2 Message stand-in: attributes plus ``model_dump``."""

    def __init__(self, raw, policy):
        self._raw = raw
        self.role = raw["role"]
        self.raw_data = {"id": "gen"} if policy else raw.get("raw_data")

    def model_dump(self, mode="python"):
        # pydantic dumps every field, raw_data included.
        return {**self._raw, "raw_data": self.raw_data}


class _Scenario:
    def __init__(self, payload):
        self._payload = payload

    def model_dump(self, mode="python"):
        return json.loads(json.dumps(self._payload))


def _run_info(reward=0.0, scenario=USER_SCENARIO, policy=True):
    # Message 3 (the tool call) is the policy's completion; message 1 is the
    # orchestrator's greeting and carries no raw_data.
    messages = [_Msg(raw, policy and i == 2) for i, raw in enumerate(TAU2_MESSAGES)]
    return SimpleNamespace(
        messages=messages,
        reward=reward,
        stop_reason="user_stop",
        task=SimpleNamespace(
            id="0",
            user_scenario=None if scenario is None else _Scenario(scenario),
        ),
    )


def _settings(**overrides):
    values = dict(
        model="scorer",
        base_url="http://scorer.invalid/v1",
        variant="full",
        weighting="trajectory",
        language="en",
        prompt_version="4.3",
        max_tokens=64,
        api_key_env="SELFCHECK_TEST_KEY",
        temperature=0.0,
        json_schema=True,
        max_attempts=3,
        retry_temperature=0.7,
        request_timeout=5.0,
        deadline_seconds=5.0,
        concurrency=2,
        skip_success=False,
    )
    values.update(overrides)
    return scorer.SelfCheckSettings(**values)


class _ScriptedClient:
    """Replies with *content*, raises *error*, or sleeps *delay* seconds first."""

    def __init__(self, content=VALID_FULL_43, error=None, delay=0.0):
        self.calls = []
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                outer.calls.append(kwargs)
                if delay:
                    await asyncio.sleep(delay)
                if error is not None:
                    raise error
                response = _StubResponse(content)
                response.model = "scorer-27b"
                return response

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


@pytest.fixture
def client(monkeypatch):
    """Install a scripted client for every new event loop."""
    holder = {"client": _ScriptedClient()}
    monkeypatch.setattr(scorer, "_make_client", lambda settings: holder["client"])
    monkeypatch.setattr(scorer, "_CLIENTS", {})
    monkeypatch.setattr(scorer, "_SEMAPHORES", {})

    def install(**kwargs):
        holder["client"] = _ScriptedClient(**kwargs)
        return holder["client"]

    return install


def _score(settings, run_info, context=None):
    return asyncio.run(
        scorer.score_episode(settings, run_info, context, source_id="airline:0")
    )


def test_valid_reply_scores_below_one(client):
    """A parsed confirmed event lowers Q and records the returned model name."""
    # Arrange
    stub = client()

    # Act
    outcome = _score(_settings(), _run_info())

    # Assert
    assert outcome.status == "ok"
    assert outcome.q < 1.0
    assert outcome.record["response_model"] == "scorer-27b"
    assert len(stub.calls) == 1
    meta = outcome.metadata()
    assert meta["selfcheck_status"] == scorer.SELFCHECK_STATUS["ok"]
    assert set(meta) == {"selfcheck_q", "selfcheck_status", "selfcheck_elapsed_s"}


def test_request_errors_yield_neutral_q_without_raising(client):
    """I3: every attempt raising becomes request_error with Q=1.0."""
    # Arrange
    stub = client(error=RuntimeError("connection reset"))

    # Act
    outcome = _score(_settings(), _run_info())

    # Assert
    assert outcome.status == "request_error"
    assert outcome.q == 1.0
    assert len(stub.calls) == 3


def test_unparseable_reply_yields_invalid_and_neutral_q(client):
    """I3: a reply that never parses is invalid with Q=1.0."""
    # Arrange
    stub = client(content="not json")

    # Act
    outcome = _score(_settings(), _run_info())

    # Assert
    assert outcome.status == "invalid"
    assert outcome.q == 1.0
    assert len(stub.calls) == 3


def test_error_before_the_request_is_recorded_not_raised(client):
    """I3: lite without a context fails while building the request; still no raise."""
    # Arrange
    stub = client()

    # Act
    outcome = _score(_settings(variant="lite"), _run_info(), context=None)

    # Assert
    assert outcome.status == "request_error"
    assert outcome.q == 1.0
    assert "EpisodeContext" in outcome.record["detail"]
    assert stub.calls == []


def test_deadline_bounds_the_retry_loop(client):
    """The overall deadline ends a slow scorer with status=deadline and Q=1.0."""
    # Arrange
    client(delay=1.0)

    # Act
    outcome = _score(_settings(deadline_seconds=0.05), _run_info())

    # Assert
    assert outcome.status == "deadline"
    assert outcome.q == 1.0
    assert outcome.elapsed_s < 0.9


def test_cancellation_propagates(client):
    """Only cancellation escapes: the episode is being torn down."""
    client(error=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        _score(_settings(), _run_info())


def test_episode_without_policy_turn_is_skipped(client):
    """No action token to weight: no request, Q=1.0."""
    # Arrange
    stub = client()

    # Act
    outcome = _score(_settings(), _run_info(policy=False))

    # Assert
    assert outcome.status == "skipped_no_policy_turn"
    assert outcome.q == 1.0
    assert stub.calls == []


@pytest.mark.parametrize("skip_success", [False, True])
def test_success_is_scored_unless_skip_success(client, skip_success):
    """D3: R=1 episodes are scored by default; skip_success skips them."""
    # Arrange
    stub = client()

    # Act
    outcome = _score(_settings(skip_success=skip_success), _run_info(reward=1.0))

    # Assert
    if skip_success:
        assert outcome.status == "skipped_success"
        assert outcome.q == 1.0
        assert stub.calls == []
    else:
        assert outcome.status == "ok"
        assert len(stub.calls) == 1


@pytest.mark.parametrize(
    "scenario", [None, {"persona": "A frequent flyer.", "instructions": {}}]
)
def test_missing_script_under_4_3_is_skipped(client, scenario):
    """v4.3 without a usable script sends nothing; a persona alone is no script."""
    # Arrange
    stub = client()

    # Act
    outcome = _score(_settings(), _run_info(scenario=scenario))

    # Assert
    assert outcome.status == "no_script"
    assert outcome.q == 1.0
    assert stub.calls == []


def test_run_selfcheck_writes_the_sidecar_and_returns_metadata(client, tmp_path):
    """The sidecar holds the outcome and settings; metadata matches it."""
    # Arrange
    client()
    path = tmp_path / "airline_0" / "abc.selfcheck.json"

    # Act
    meta = asyncio.run(
        scorer.run_selfcheck(
            dataclasses.asdict(_settings()),
            _run_info(),
            None,
            source_id="airline:0",
            attempt="abc",
            sidecar_path=path,
        )
    )

    # Assert
    saved = json.loads(path.read_text())
    assert saved["status"] == "ok"
    assert saved["attempt"] == "abc"
    assert saved["q"] == meta["selfcheck_q"]
    assert saved["settings"]["api_key_env"] == "SELFCHECK_TEST_KEY"
    assert meta["selfcheck_status"] == 0


def test_run_selfcheck_survives_an_unwritable_sidecar(client, tmp_path):
    """A sidecar that cannot be written is logged; the metadata still returns."""
    # Arrange: the parent "directory" is a file.
    client()
    blocker = tmp_path / "blocker"
    blocker.write_text("")

    # Act
    meta = asyncio.run(
        scorer.run_selfcheck(
            _settings(),
            _run_info(),
            None,
            source_id="airline:0",
            attempt="abc",
            sidecar_path=blocker / "abc.selfcheck.json",
        )
    )

    # Assert
    assert meta["selfcheck_status"] == 0


def test_client_and_semaphore_are_cached_per_event_loop(monkeypatch):
    """One client per loop; a new loop gets new asyncio objects."""
    # Arrange
    made = []
    monkeypatch.setattr(
        scorer, "_make_client", lambda settings: made.append(object()) or made[-1]
    )
    monkeypatch.setattr(scorer, "_CLIENTS", {})
    monkeypatch.setattr(scorer, "_SEMAPHORES", {})
    settings = _settings()

    async def twice():
        return scorer._client_and_semaphore(settings), scorer._client_and_semaphore(
            settings
        )

    # Act
    (c1, s1), (c2, s2) = asyncio.run(twice())
    (c3, s3), _ = asyncio.run(twice())

    # Assert
    assert c1 is c2 and s1 is s2
    assert c3 is not c1 and s3 is not s1
    assert len(made) == 2


def test_turn_weighting_with_lite_is_refused_by_the_settings():
    """D4: lite has no message ids, so the rebuilt settings refuse turn+lite."""
    with pytest.raises(ValueError, match="requires selfcheck_variant='full'"):
        _settings(weighting="turn", variant="lite")
    assert _settings(weighting="turn").weighting == "turn"


def test_settings_round_trip_through_a_plain_dict():
    """The workflow receives asdict(settings) and rebuilds the same settings."""
    settings = _settings()
    assert scorer.SelfCheckSettings.from_dict(dataclasses.asdict(settings)) == settings


def test_settings_from_config_reads_every_selfcheck_field():
    """from_config maps each selfcheck_* field without the prefix."""
    # Arrange
    values = dataclasses.asdict(_settings())
    config = SimpleNamespace(**{f"selfcheck_{k}": v for k, v in values.items()})

    # Act / Assert
    assert scorer.SelfCheckSettings.from_config(config) == _settings()


def test_settings_fields_match_the_config_dataclass():
    """Every selfcheck_* config field has a setting, and the reverse.

    Read from source: utils.py imports tau2 at module level.
    """
    # Arrange
    source = (Path(__file__).parents[1] / "examples" / "tau2" / "utils.py").read_text()

    # Act
    config_fields = set(re.findall(r"^    selfcheck_(\w+):", source, re.MULTILINE))

    # Assert
    assert config_fields == {
        f.name for f in dataclasses.fields(scorer.SelfCheckSettings)
    }


# -- online and offline requests --------------------------------------------


def _offline_trajectory(tmp_path, scenario=USER_SCENARIO):
    payload = {
        "tasks": [{"id": "0", "user_scenario": scenario}],
        "simulations": [
            {
                "id": "s0",
                "task_id": "0",
                "trial": 0,
                "termination_reason": "user_stop",
                "reward_info": {"reward": 0.0},
                "messages": TAU2_MESSAGES,
            }
        ],
    }
    path = tmp_path / "airline_official.json"
    path.write_text(json.dumps(payload))
    return load_simulations(path, extra={"domain": "airline"})[0]


CONTEXT = scorer.EpisodeContext(
    system_prompt="You are a customer service agent.",
    tools=[{"type": "function", "function": {"name": "get_reservation_details"}}],
)


@pytest.mark.parametrize("variant", ["full", "lite"])
def test_online_request_is_byte_identical_to_offline(tmp_path, variant):
    """I10: the same episode yields the same request on both paths."""
    # Arrange
    offline = _offline_trajectory(tmp_path)
    online = scorer.trajectory_from_run(_run_info(), source_id="airline:0")

    # Act
    requests = [
        json.dumps(
            scorer.build_request(
                trajectory,
                variant=variant,
                language="en",
                context=CONTEXT,
                version="4.3",
            ),
            ensure_ascii=False,
            sort_keys=True,
        )
        for trajectory in (offline, online)
    ]

    # Assert
    assert requests[0] == requests[1]


@pytest.mark.parametrize("variant", ["full", "lite"])
def test_score_episode_sends_the_offline_request(tmp_path, client, variant):
    """I10 through the scorer: the sent messages and tools match offline."""
    # Arrange
    stub = client()
    expected_messages, expected_tools, _ = scorer.build_request(
        _offline_trajectory(tmp_path),
        variant=variant,
        language="en",
        context=CONTEXT,
        version="4.3",
    )

    # Act
    _score(_settings(variant=variant), _run_info(), context=CONTEXT)

    # Assert
    sent = stub.calls[0]
    assert json.dumps(sent["messages"], sort_keys=True) == json.dumps(
        expected_messages, sort_keys=True
    )
    assert sent.get("tools") == expected_tools


def test_online_request_differs_when_the_script_differs(tmp_path):
    """I10 control: the comparison sees the script the online path carries."""
    # Arrange
    other = json.loads(json.dumps(USER_SCENARIO))
    other["instructions"]["task_instructions"] = "Accept any outcome."
    offline = _offline_trajectory(tmp_path)
    online = scorer.trajectory_from_run(
        _run_info(scenario=other), source_id="airline:0"
    )

    # Act
    requests = [
        scorer.build_request(
            trajectory, variant="full", language="en", context=None, version="4.3"
        )
        for trajectory in (offline, online)
    ]

    # Assert
    assert requests[0] != requests[1]


# -- workflow (needs tau2) --------------------------------------------------


def _workflow_module(monkeypatch, run_info, calls):
    pytest.importorskip("tau2")
    import examples.tau2.agent as module

    class Runner:
        def __init__(self, **kwargs):
            self.messages = run_info.messages
            self.agent_context = None

        def llm_route_evidence(self):
            return {}

        async def run(self, task):
            calls.append(task)
            return SimpleNamespace(
                messages=run_info.messages,
                task=run_info.task,
                reward_info=None,
                reward=0.0,
                terminated=True,
                truncated=False,
                stop_reason="user_stop",
                error_type=None,
            )

    monkeypatch.setattr(module, "Tau2Runner", Runner)
    monkeypatch.setattr(module, "_get_task", lambda **kwargs: object())
    monkeypatch.delenv("TAU2_USAGE_LOG", raising=False)
    monkeypatch.setenv("TAU2_TEST_SELFCHECK_USER_KEY", "test-user")
    return module


def _workflow(module, **kwargs):
    from examples.tau2.utils import Tau2EnvConfig

    return module.Tau2AgentWorkflow(
        econfig=Tau2EnvConfig(
            user_llm="test-user",
            user_llm_base_url="http://user.invalid/v1",
            user_llm_api_key_env="TAU2_TEST_SELFCHECK_USER_KEY",
        ),
        **kwargs,
    )


async def _run(workflow):
    return await workflow.run(
        {"task_id": "unused"},
        base_url="http://policy.invalid/v1",
        api_key="test-policy",
    )


@pytest.mark.asyncio
async def test_workflow_scorer_failure_returns_normally(monkeypatch, client):
    """I3: run() returns with request_error and Q=1.0; the episode ran once."""
    # Arrange
    calls = []
    module = _workflow_module(monkeypatch, _run_info(), calls)
    stub = client(error=RuntimeError("scorer down"))
    workflow = _workflow(
        module, selfcheck=dataclasses.asdict(_settings(max_attempts=1))
    )

    # Act
    result = await _run(workflow)

    # Assert
    assert len(stub.calls) == 1
    assert len(calls) == 1
    assert (
        result.metadata["selfcheck_status"] == scorer.SELFCHECK_STATUS["request_error"]
    )
    assert result.metadata["selfcheck_q"] == 1.0


@pytest.mark.asyncio
async def test_workflow_without_selfcheck_adds_no_metadata(monkeypatch, client):
    """I4 (metadata): self-check off sends nothing and adds no selfcheck_* key."""
    # Arrange
    calls = []
    module = _workflow_module(monkeypatch, _run_info(), calls)
    stub = client()

    # Act
    result = await _run(_workflow(module))

    # Assert
    assert stub.calls == []
    assert not [key for key in result.metadata if key.startswith("selfcheck")]


def test_workflow_refuses_selfcheck_in_evaluation(monkeypatch):
    """Self-check runs on training rollouts only."""
    module = _workflow_module(monkeypatch, _run_info(), [])
    with pytest.raises(ValueError, match="training rollouts"):
        _workflow(
            module,
            evaluation=True,
            selfcheck=dataclasses.asdict(_settings()),
        )


# -- turn-level omega_it (D4: full variant, start/end span rule) ------------

# Ids 1..8.  Policy completions (assistant + raw_data) at 3, 5 and 7; the
# greeting (1) has no raw_data.  Turn windows: k0 (0, 3], k1 (3, 5], k2 (5, 7];
# message 8 is the final user message, after the last completion.
TURN_MESSAGES = [
    {"role": "assistant", "content": "Hi!", "turn_idx": 0, "raw_data": None},
    {"role": "user", "content": "Upgrade JMO1MG.", "turn_idx": 1, "raw_data": {}},
    {"role": "assistant", "content": "Checking.", "turn_idx": 2, "raw_data": {}},
    {"role": "tool", "content": "{}", "id": "c1", "turn_idx": 3},
    {"role": "assistant", "content": "Which cabin?", "turn_idx": 4, "raw_data": {}},
    {"role": "user", "content": "Business.", "turn_idx": 5, "raw_data": {}},
    {"role": "assistant", "content": "Done.", "turn_idx": 6, "raw_data": {}},
    {"role": "user", "content": "Thanks, bye.", "turn_idx": 7, "raw_data": {}},
]


def _event(start, end, effect="disrupted", certainty="confirmed"):
    """non_verifiable: disrupted 0.25, repaired 0.5, contained 0.8."""
    from areal.selfcheck import SelfCheckEvent

    return SelfCheckEvent(
        certainty=certainty,
        verifiability="non_verifiable",
        effect=effect,
        reason="r",
        start_message_id=start,
        end_message_id=end,
        evidence_message_ids=(start,),
    )


def test_policy_turn_by_message_id_skips_the_greeting_and_non_policy_messages():
    """Only assistant messages with raw_data get a turn index, in order."""
    from examples.tau2.selfcheck import policy_turn_by_message_id

    assert policy_turn_by_message_id(TURN_MESSAGES) == {3: 0, 5: 1, 7: 2}


def test_policy_turn_by_message_id_follows_the_positional_fallback():
    """Without turn_idx the ids are positional, as in the transcript."""
    from examples.tau2.selfcheck import policy_turn_by_message_id

    # Arrange: turn_idx shifted by 10 is not a complete 0-based run.
    shifted = [{**m, "turn_idx": m["turn_idx"] + 10} for m in TURN_MESSAGES]

    # Act / Assert
    assert policy_turn_by_message_id(shifted) == {3: 0, 5: 1, 7: 2}


def test_compute_turn_q_without_confirmed_events_is_all_ones():
    """No events, or only suspected ones, leave every turn at 1.0."""
    assert scorer.compute_turn_q([], TURN_MESSAGES, 3) == [1.0, 1.0, 1.0]
    suspected = [_event(2, None, certainty="suspected")]
    assert scorer.compute_turn_q(suspected, TURN_MESSAGES, 3) == [1.0, 1.0, 1.0]


def test_compute_turn_q_span_covers_the_turn_that_reads_the_start_message():
    """A user event at 6 reaches the completion at 7, not the one at 5."""
    assert scorer.compute_turn_q([_event(6, 6)], TURN_MESSAGES, 3) == [1.0, 1.0, 0.25]


def test_compute_turn_q_open_end_covers_every_later_turn():
    """end_message_id=None runs to the end of the trajectory."""
    events = [_event(4, None, effect="repaired")]
    assert scorer.compute_turn_q(events, TURN_MESSAGES, 3) == [1.0, 0.5, 0.5]


def test_compute_turn_q_overlapping_events_take_the_min():
    """Overlapping spans: each turn keeps the lowest q that reaches it."""
    # Arrange: 0.8 over turns 0-1, 0.5 over turn 1 only.
    events = [_event(2, 5, effect="contained"), _event(4, 5, effect="repaired")]

    # Act / Assert
    assert scorer.compute_turn_q(events, TURN_MESSAGES, 3) == [0.8, 0.5, 1.0]


def test_compute_turn_q_event_after_the_last_turn_reaches_no_turn():
    """An event that starts after the last completion is counted, not applied."""
    # Act
    turn_q, uncovered = scorer._turn_q_and_uncovered(
        [_event(8, None), _event(2, 2, effect="contained")], TURN_MESSAGES, 3
    )

    # Assert
    assert turn_q == [0.8, 1.0, 1.0]
    assert uncovered == 1


def test_compute_turn_q_refuses_a_turn_count_that_disagrees():
    """The list aligns with turn_ids, so a count mismatch is an error."""
    with pytest.raises(ValueError, match="policy completions"):
        scorer.compute_turn_q([], TURN_MESSAGES, 2)


def test_turn_weighting_puts_turn_q_into_the_outcome(client):
    """A scored episode under turn weighting carries selfcheck_turn_q."""
    # Arrange: VALID_FULL reports a disrupted event at user message 2; the
    # one completion (id 3) reads it.
    client()

    # Act
    outcome = _score(_settings(weighting="turn"), _run_info())

    # Assert
    assert outcome.status == "ok"
    assert outcome.turn_q == [0.25]
    assert outcome.metadata()["selfcheck_turn_q"] == [0.25]
    assert outcome.record["turn_uncovered_events"] == 0


@pytest.mark.parametrize(
    "kwargs, policy, status, expected",
    [
        ({"error": RuntimeError("down")}, True, "request_error", [1.0]),
        ({"content": "not json"}, True, "invalid", [1.0]),
        ({}, False, "skipped_no_policy_turn", []),
    ],
)
def test_turn_weighting_gives_every_outcome_a_neutral_turn_q(
    client, kwargs, policy, status, expected
):
    """Batch concat refuses mixed keys, so skips and errors carry all-1.0 turns."""
    # Arrange
    client(**kwargs)

    # Act
    outcome = _score(_settings(weighting="turn"), _run_info(policy=policy))

    # Assert
    assert outcome.status == status
    assert outcome.metadata()["selfcheck_turn_q"] == expected


def test_run_selfcheck_fallback_keeps_turn_q_under_turn_weighting(monkeypatch):
    """The outer fallback of run_selfcheck also emits a neutral turn list."""

    # Arrange
    async def broken(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(scorer, "score_episode", broken)

    # Act
    meta = asyncio.run(
        scorer.run_selfcheck(
            dataclasses.asdict(_settings(weighting="turn")),
            _run_info(),
            None,
            source_id="airline:0",
            attempt="abc",
            sidecar_path=None,
        )
    )

    # Assert
    assert meta["selfcheck_status"] == scorer.SELFCHECK_STATUS["request_error"]
    assert meta["selfcheck_turn_q"] == [1.0]


def test_trajectory_weighting_emits_no_turn_q(client):
    """Trajectory weighting keeps the three scalar keys only."""
    client()
    outcome = _score(_settings(), _run_info())
    assert "selfcheck_turn_q" not in outcome.metadata()


def _turn_batch(turn_q):
    """Export _three_turns() with turn_q, attach omega, add critic values."""
    from examples.tau2.selfcheck_weights import attach_selfcheck_weights

    data = _export(_three_turns(), {**SELFCHECK_METADATA, "selfcheck_turn_q": turn_q})
    stats = attach_selfcheck_weights([data], require_column=True)
    data["values"] = torch.linspace(0.125, 1.375, data["input_ids"].shape[1])[None]
    data["attention_mask"] = data["attention_mask"].bool()
    return data, stats


def test_i7_each_turn_first_action_token_gets_its_turn_q():
    """I7: after the actor's roll, turn k's first action token carries q_k.

    Input tokens: prompt 0-1, turn 0 at 2-3, obs 4, turn 1 at 5-7, obs 8-9,
    turn 2 at 10.  Rolled to the next-token convention, the first action
    tokens sit at 1, 4 and 9.  Three distinct values, so a missing roll (which
    reads the context weight 1.0 there) fails.
    """
    from tests.test_user_td_split import actor

    # Arrange
    weighted, stats = _turn_batch([0.25, 0.5, 0.8])
    plain = {k: v for k, v in weighted.items() if k != "selfcheck_weight"}
    omega = weighted["selfcheck_weight"][0]
    context = weighted["action_origin_mask"][0] == 0

    # Act
    base = actor(1.0)._compute_advantages(plain)["advantages"][0]
    result = actor(1.0)._compute_advantages(weighted)["advantages"][0]

    # Assert
    assert stats["selfcheck/turn_groups"] == 1.0
    torch.testing.assert_close(omega[context], torch.ones(int(context.sum())))
    for position, q in ((1, 0.25), (4, 0.5), (9, 0.8)):
        assert base[position] != 0
        torch.testing.assert_close(result[position], base[position] * q)
    expected = torch.ones_like(base)
    expected[[1, 2]] = 0.25
    expected[[4, 5, 6]] = 0.5
    expected[9] = 0.8
    torch.testing.assert_close(result, base * expected, rtol=1e-6, atol=0)


def test_turn_weights_are_reward_gated_per_row():
    """A successful episode keeps omega=1 on every token under turn weighting."""
    from examples.tau2.selfcheck_weights import attach_selfcheck_weights

    # Arrange
    data = _export(
        _three_turns(), {**SELFCHECK_METADATA, "selfcheck_turn_q": [0.25, 0.5, 0.8]}
    )
    data["original_rewards"] = torch.tensor([1.0])

    # Act
    attach_selfcheck_weights([data], require_column=True)

    # Assert
    torch.testing.assert_close(
        data["selfcheck_weight"], torch.ones_like(data["selfcheck_turn_q"])
    )
