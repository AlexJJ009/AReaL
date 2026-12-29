# SPDX-License-Identifier: Apache-2.0

"""Reward assignment at the inline proxy workflow boundary."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import httpx
import pytest

from areal.experimental.openai.proxy import OpenAIProxyWorkflow, server
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra import workflow_context
from areal.utils import stats_tracker


async def _episode(
    monkeypatch,
    rewards,
    *,
    empty=False,
    incomplete=False,
    reward_status=None,
    cleanup_failure=None,
    end_count="actual",
    validate=None,
    retries=0,
):
    """Use the real worker over ASGI, adapting its responses to the aiohttp client."""
    for name in (
        "_session_cache",
        "_api_key_to_session",
        "_session_to_api_key",
        "_start_requests",
    ):
        monkeypatch.setattr(srv, name, {})
    monkeypatch.setattr(srv, "_capacity", 0)
    monkeypatch.setattr(srv, "_last_cleanup_time", 0.0)
    accepted = []
    failures = [reward_status] if reward_status is not None else []
    lifecycle = []
    cleanup_routes = {
        server.RL_END_SESSION_PATHNAME: "end",
        server.EXPORT_TRAJECTORIES_PATHNAME: "export",
    }
    if validate is None:
        validate = Mock()

    async def run(data, *, api_key, **kwargs):
        sid = srv._api_key_to_session[api_key]
        assert srv._session_to_api_key[sid] == api_key
        if not empty:
            interaction = InteractionWithTokenLogpReward(
                output_message_list=None if incomplete else []
            )
            interaction.interaction_id = "known"
            srv._session_cache[sid].completions["known"] = interaction
        return rewards

    @asynccontextmanager
    async def post(url, *, headers, json=None, **kwargs):
        route = url.lstrip("/")
        if route in cleanup_routes:
            lifecycle.append(cleanup_routes[route])
        if route == server.EXPORT_TRAJECTORIES_PATHNAME:
            assert srv._session_cache[json["session_id"]].is_completed

        if route == server.RL_SET_REWARD_PATHNAME and failures:
            actual = httpx.Response(failures.pop())
        elif cleanup_failure and cleanup_routes.get(route) == cleanup_failure:
            actual = httpx.Response(500)
        else:
            actual = await client.post(url, json=json, headers=headers)
        response = Mock(spec=aiohttp.ClientResponse)
        response.status = actual.status_code
        if actual.is_error:
            response.raise_for_status.side_effect = aiohttp.ClientResponseError(
                request_info=Mock(), history=(), status=actual.status_code
            )
        else:
            body = actual.json()
            if route == server.RL_SET_REWARD_PATHNAME:
                accepted.append(json["reward"])
            if route == server.RL_END_SESSION_PATHNAME and end_count != "actual":
                if end_count is None:
                    del body["interaction_count"]
                else:
                    body["interaction_count"] = end_count
            response.json.return_value = body
        yield response

    monkeypatch.setattr(
        workflow_context,
        "get_aiohttp_session",
        AsyncMock(return_value=SimpleNamespace(post=post)),
    )
    tracker = Mock()
    monkeypatch.setattr(stats_tracker, "get", Mock(return_value=tracker))
    agent = SimpleNamespace(
        run=run,
        validate_exported_interactions=validate,
        infra_retries=retries,
        retry_delay=0,
        should_retry_episode=lambda exc: isinstance(exc, aiohttp.ClientResponseError),
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=agent, admin_api_key=srv._admin_api_key
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=srv.app),
        base_url="http://testserver",
        trust_env=False,
    ) as client:
        monkeypatch.setattr(
            workflow_context, "get_httpx_client", AsyncMock(return_value=client)
        )
        try:
            return await workflow.arun_episode(engine=None, data={}), accepted
        except aiohttp.ClientResponseError:
            validate.assert_not_called()
            assert all(
                "reward" not in call.kwargs for call in tracker.scalar.call_args_list
            )
            raise
        finally:
            expected = ["end"] if cleanup_failure == "end" else ["end", "export"]
            assert lifecycle == expected
            if cleanup_failure is None:
                assert not srv._session_cache
                assert not srv._api_key_to_session
                assert not srv._session_to_api_key


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rewards, empty",
    [
        ({"unknown": 1.0}, False),
        ({"known": 0.5, "unknown": 1.0}, False),
        ({"unknown": 1.0}, True),
    ],
    ids=["unknown", "partial", "empty"],
)
async def test_unknown_reward_id_rejects_episode(monkeypatch, rewards, empty):
    """An explicit ID always requires a successful write, even in an empty session."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        await _episode(monkeypatch, rewards, empty=empty)
    assert caught.value.status == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("incomplete", [False, True], ids=["complete", "filtered"])
async def test_scalar_failure_with_recorded_interaction(monkeypatch, incomplete):
    """An empty filtered export cannot establish that the session was empty."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        await _episode(monkeypatch, 1.0, incomplete=incomplete, reward_status=400)
    assert caught.value.status == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("end_count", [None, False, "0"])
async def test_empty_scalar_requires_confirmed_count(monkeypatch, end_count):
    """Only an explicit integer zero confirms an empty session."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        await _episode(monkeypatch, 1.0, empty=True, end_count=end_count)
    assert caught.value.status == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["end", "export"])
async def test_cleanup_preserves_reward_error(monkeypatch, failure):
    """Cleanup must not replace the error used by the workflow retry policy."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        await _episode(monkeypatch, {"unknown": 1.0}, cleanup_failure=failure)
    assert caught.value.status == 400


@pytest.mark.asyncio
async def test_empty_scalar_episode_has_no_trajectory(monkeypatch):
    """An agent can finish without producing a policy interaction."""
    validate = AsyncMock()
    interactions, _ = await _episode(monkeypatch, 1.0, empty=True, validate=validate)
    assert interactions is None
    validate.assert_awaited_once_with(
        interactions={}, export_style="individual", data={}
    )


@pytest.mark.asyncio
async def test_empty_scalar_discard_failure_does_not_retry(monkeypatch):
    """The worker confirmed zero interactions before its discard failed."""
    interactions, _ = await _episode(
        monkeypatch, 1.0, empty=True, cleanup_failure="export", retries=1
    )
    assert interactions is None


@pytest.mark.asyncio
async def test_empty_scalar_validation_failure_propagates(monkeypatch):
    """Agent validation can reject even an empty export with its own error."""
    validate = AsyncMock(side_effect=ValueError("empty export"))
    with pytest.raises(ValueError, match="empty export"):
        await _episode(monkeypatch, 1.0, empty=True, validate=validate)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rewards, expected", [(0.0, 0.0), (1.0, 1.0), ({"known": 0.5}, 0.5)]
)
async def test_accepted_reward_survives_export(monkeypatch, rewards, expected):
    """Distinguish an acknowledged zero from an unset reward defaulted at export."""
    interactions, accepted = await _episode(monkeypatch, rewards)
    assert accepted == [expected]
    assert interactions["known"].reward == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("rewards", [1.0, {"known": 1.0}])
async def test_expired_reward_session_propagates(monkeypatch, rewards):
    """A lost session must remain visible to the caller."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        await _episode(monkeypatch, rewards, reward_status=410)
    assert caught.value.status == 410


@pytest.mark.asyncio
async def test_transient_reward_failure_retries(monkeypatch):
    """A successful retry still yields the assigned reward exactly once."""
    interactions, accepted = await _episode(monkeypatch, 0.5, reward_status=503)
    assert accepted == [0.5]
    assert interactions["known"].reward == 0.5
