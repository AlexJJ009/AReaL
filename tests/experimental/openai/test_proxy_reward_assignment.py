# SPDX-License-Identifier: Apache-2.0

"""Reward assignment at the inline proxy workflow boundary."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from areal.experimental.openai.proxy import OpenAIProxyWorkflow, server
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra import workflow_context
from areal.utils import stats_tracker


async def _episode(monkeypatch, rewards, *, empty=False, expired=False):
    """Run the real client and cache with an in-memory HTTP transport."""
    session = server.SessionData("episode")
    if not empty:
        interaction = InteractionWithTokenLogpReward(output_message_list=[])
        interaction.interaction_id = "known"
        session.completions["known"] = interaction
    accepted = []

    @asynccontextmanager
    async def post(url, *, json=None, **kwargs):
        route = url.lstrip("/")
        response = Mock(spec=aiohttp.ClientResponse)
        response.status = 200
        body = {"message": "success"}
        if route == server.RL_START_SESSION_PATHNAME:
            body = {"session_id": session.session_id, "api_key": ""}
        elif route == server.RL_SET_REWARD_PATHNAME:
            target = json.get("interaction_id")
            if target is None and session.completions:
                target = session.completions.last_interaction_id
            if expired or target not in session.completions:
                response.status = 410 if expired else 400
                if expired:
                    body = {"detail": "Session already ended or expired"}
                elif target is None:
                    body = {"detail": "No interactions in session"}
                else:
                    body = {"detail": f"Interaction {target} not found"}
                response.raise_for_status.side_effect = aiohttp.ClientResponseError(
                    request_info=Mock(), history=(), status=response.status
                )
            else:
                session.completions.set_reward(target, json["reward"])
                accepted.append(json["reward"])
        elif route == server.RL_END_SESSION_PATHNAME:
            session.finish()
            body["interaction_count"] = len(session.completions)
        elif route == server.EXPORT_TRAJECTORIES_PATHNAME:
            assert session.is_completed
            exported = session.export_interactions(json["discount"], json["style"])
            body = {"interactions": server.serialize_interactions(exported)}
        else:
            assert route == server.GRANT_CAPACITY_PATHNAME
        response.json.return_value = body
        yield response

    transport = SimpleNamespace(post=post)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=transport)
    )
    monkeypatch.setattr(
        workflow_context, "get_httpx_client", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(stats_tracker, "get", Mock())
    agent = SimpleNamespace(run=AsyncMock(return_value=rewards))
    workflow = OpenAIProxyWorkflow(mode="inline", agent=agent)
    try:
        return await workflow.arun_episode(engine=None, data={}), accepted
    finally:
        assert session.is_completed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rewards",
    [{"unknown": 1.0}, {"known": 0.5, "unknown": 1.0}],
    ids=["unknown", "partial"],
)
async def test_unknown_reward_id_rejects_episode(monkeypatch, rewards):
    """A rejected write must never yield a default or partially rewarded trajectory."""
    try:
        interactions, _ = await _episode(monkeypatch, rewards)
    except aiohttp.ClientResponseError as exc:
        assert exc.status == 400
    else:
        assert interactions is None


@pytest.mark.asyncio
async def test_empty_scalar_episode_has_no_trajectory(monkeypatch):
    """An agent can finish without producing a policy interaction."""
    interactions, _ = await _episode(monkeypatch, 1.0, empty=True)
    assert interactions is None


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
        await _episode(monkeypatch, rewards, expired=True)
    assert caught.value.status == 410
