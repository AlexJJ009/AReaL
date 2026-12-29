# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import atexit
import hashlib
import inspect
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

import aiohttp

from areal.api import RolloutWorkflow
from areal.infra import workflow_context
from areal.utils import logging, stats_tracker
from areal.utils.perf_tracer import session_context, trace_session

from .client_session import OpenAIProxyClient
from .server import DEFAULT_ADMIN_API_KEY, GRANT_CAPACITY_PATHNAME

if TYPE_CHECKING:
    from ..client import TRolloutEngine
    from ..types import InteractionWithTokenLogpReward
    from .proxy_gateway import CompletedSessionInfo

from ..types import AgentWorkflowResult

logger = logging.getLogger("OpenAIProxyWorkflow")


# Lazy-initialized process pool for running agent tasks
_executor: ProcessPoolExecutor | None = None
_executor_lock = threading.Lock()
_executor_max_workers: int | None = None


def _get_executor(max_workers: int = 4) -> ProcessPoolExecutor:
    """Get or create the shared process pool executor.

    Parameters
    ----------
    max_workers : int
        Maximum number of worker processes for the pool. Only used when
        creating a new executor. If an executor already exists, this
        parameter is ignored.
    """
    global _executor, _executor_max_workers
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ProcessPoolExecutor(max_workers=max_workers)
                _executor_max_workers = max_workers
                # Register cleanup on process exit
                atexit.register(_shutdown_executor)
    return _executor


def _shutdown_executor() -> None:
    """Shutdown the shared process pool executor if it exists."""
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False)
        _executor = None


def _wrap_run(agent: Any, data: dict[str, Any], extra_envs: dict[str, str]):
    """Run agent in subprocess with environment variables."""
    for key, value in extra_envs.items():
        os.environ[key] = value
    return asyncio.run(agent.run(data))


class OpenAIProxyWorkflow(RolloutWorkflow):
    def __init__(
        self,
        mode: str,
        agent: Any | None = None,
        proxy_addr: str = "",
        admin_api_key: str = DEFAULT_ADMIN_API_KEY,
        discount: float = 1.0,
        export_style: str = "individual",
        subproc_max_workers: int = 4,
        proxy_gateway_addr: str | None = None,
        drop_retry_orphans: bool = False,
    ):
        if mode not in ("inline", "subproc", "online"):
            raise ValueError(
                f"Invalid mode: {mode}. Must be 'inline', 'subproc', or 'online'"
            )

        if mode == "online":
            if proxy_gateway_addr is None:
                raise ValueError("proxy_gateway_addr is required when mode='online'")
            from .online_agent import _OnlineAgent

            agent = _OnlineAgent(
                proxy_gateway_addr=proxy_gateway_addr,
                admin_api_key=admin_api_key,
            )
        else:
            if agent is None:
                raise ValueError("agent is required when mode is 'inline' or 'subproc'")
            # Validate that agent has an async 'run' method
            if not hasattr(agent, "run") or not callable(getattr(agent, "run")):
                raise TypeError(
                    f"Agent must have a callable 'run' method. "
                    f"Got agent of type {type(agent).__name__} without a callable 'run' attribute."
                )
            if not asyncio.iscoroutinefunction(agent.run):
                raise TypeError(
                    f"Agent's 'run' method must be an async function. "
                    f"Got {type(agent).__name__}.run which is not a coroutine function."
                )

        self.mode = mode
        self.agent = agent
        self.proxy_addr = proxy_addr
        self._admin_api_key = admin_api_key
        self.discount = discount
        self.export_style = export_style
        self.subproc_max_workers = subproc_max_workers
        self.drop_retry_orphans = drop_retry_orphans

    @trace_session("run_agent")
    async def _run_agent(self, session_api_key: str, data: dict):
        if self.mode == "inline":
            http_client = await workflow_context.get_httpx_client()
            extra_kwargs = {
                "base_url": self.proxy_addr,
                "http_client": http_client,
                "api_key": session_api_key,
            }
            return await self.agent.run(data, **extra_kwargs)
        if self.mode == "subproc":
            extra_envs = {
                "OPENAI_BASE_URL": self.proxy_addr,
                "OPENAI_API_KEY": session_api_key,
                "ANTHROPIC_BASE_URL": self.proxy_addr,
                "ANTHROPIC_API_KEY": session_api_key,
                "AREAL_PROXY_SESSION_API_KEY": session_api_key,
            }
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                _get_executor(max_workers=self.subproc_max_workers),
                _wrap_run,
                self.agent,
                data,
                extra_envs,
            )
        if self.mode == "online":
            http_client = await workflow_context.get_httpx_client()
            extra_kwargs = {
                "base_url": self.proxy_addr,
                "http_client": http_client,
                "api_key": self._admin_api_key,
            }
            return await self.agent.run(data, **extra_kwargs)
        raise ValueError(f"Unsupported mode: {self.mode}")

    async def _grant_capacity(self, session: aiohttp.ClientSession) -> None:
        """Grant capacity via HTTP."""
        url = f"{self.proxy_addr}/{GRANT_CAPACITY_PATHNAME}"
        headers = {"Authorization": f"Bearer {self._admin_api_key}"}
        async with session.post(url, headers=headers) as resp:
            resp.raise_for_status()

    async def _validate_exported_interactions(
        self,
        interactions: dict[str, InteractionWithTokenLogpReward],
        data: dict[str, Any],
    ) -> None:
        validate_export = getattr(self.agent, "validate_exported_interactions", None)
        if validate_export is None:
            return
        result = validate_export(
            interactions=interactions,
            export_style=self.export_style,
            data=data,
        )
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _episode_tensor_id(identity: str) -> int:
        raw = hashlib.sha256(identity.encode("utf-8")).digest()[:8]
        return int.from_bytes(raw, "big") & ((1 << 63) - 1)

    @session_context()
    async def arun_episode(
        self, engine: TRolloutEngine, data: dict[str, Any]
    ) -> dict[str, InteractionWithTokenLogpReward] | None:
        # Each retry owns a fresh proxy session as well as a fresh environment.
        # Retrying inside agent.run would otherwise mix abandoned interactions
        # into the successful episode's concat export.
        retries = getattr(self.agent, "infra_retries", 0)
        should_retry = getattr(self.agent, "should_retry_episode", None)
        retry_delay = getattr(self.agent, "retry_delay", None)
        # An agent may ask for an episode that exhausted its retries to be lost
        # (None) instead of failing its whole group.
        reject_exhausted = getattr(self.agent, "reject_exhausted_episode", False)
        for attempt in range(retries + 1):
            try:
                return await self._arun_episode(engine, data)
            except Exception as exc:
                retryable = should_retry is not None and should_retry(exc)
                if reject_exhausted and (not retryable or attempt == retries):
                    on_rejected = getattr(self.agent, "on_episode_rejected", None)
                    if on_rejected is not None:
                        await on_rejected(exc)
                if attempt == retries and retryable and reject_exhausted:
                    logger.warning(
                        "Episode failed after %d retries; dropping it from its group: %s",
                        retries,
                        exc,
                        exc_info=True,
                    )
                    stats_tracker.get(workflow_context.stat_scope()).scalar(
                        infra_exhausted=1
                    )
                    return None
                if attempt == retries or not retryable:
                    raise
                logger.warning(
                    "Retrying episode from a fresh session after transient failure (%d/%d)",
                    attempt + 1,
                    retries,
                )
                stats_tracker.get(workflow_context.stat_scope()).scalar(infra_retries=1)
                await asyncio.sleep(
                    min(2**attempt, 8) if retry_delay is None else retry_delay
                )
        raise AssertionError("Unreachable retry state")

    async def _arun_episode(
        self, engine: TRolloutEngine, data: dict[str, Any]
    ) -> dict[str, InteractionWithTokenLogpReward] | None:
        context = workflow_context.get()
        task_id = context.task_id
        # Qualify the proxy session with the group sample index so each group
        # member owns a distinct, run-stable session namespace.
        proxy_task_id = (
            f"{task_id}:{context.sample_idx}"
            if context.sample_idx is not None
            else str(task_id)
        )

        http_session = await workflow_context.get_aiohttp_session()

        # Grant capacity for clients, otherwise agent sessions are rejected.
        # Designed for online mode. Users' requests do not have any staleness
        # control, which may be detrimental to RL training. We use a hacky way
        # to control the staleness. The staleness is always explicitly controlled
        # by the rollout controller and staleness manager. If the code runs
        # to this point, it means that we are within the allowed staleness window,
        # so we can grant capacity to let the agent session proceed.
        await self._grant_capacity(http_session)

        if self.mode == "online":
            # Online mode: _OnlineAgent waits for external user session.
            # Returns CompletedSessionInfo with session credentials.
            session_info: CompletedSessionInfo = await self._run_agent(
                self._admin_api_key, data
            )

            # Create proxy client for export only (no start/end session).
            proxy_client = OpenAIProxyClient(
                session=http_session,
                base_url=self.proxy_addr,
                task_id=proxy_task_id,
                admin_api_key=self._admin_api_key,
            )
            proxy_client.session_id = session_info.session_id

            interactions = await proxy_client.export_interactions(
                discount=self.discount,
                style=self.export_style,
                drop_retry_orphans=self.drop_retry_orphans,
            )
            await self._validate_exported_interactions(interactions, data)

            # Return None if no interactions (empty session — user never sent chat/completions)
            if not interactions:
                logger.warning(
                    f"Session {session_info.session_id} has no interactions, "
                    "trajectory will be rejected."
                )
                return None

            # Record stats
            last_id = next(reversed(interactions))
            last_reward = interactions[last_id].reward
            stats_tracker.get(workflow_context.stat_scope()).scalar(reward=last_reward)
            return interactions

        # ---- Normal mode (inline / subproc) ----

        proxy_client = OpenAIProxyClient(
            session=http_session,
            base_url=self.proxy_addr,
            task_id=proxy_task_id,
            admin_api_key=self._admin_api_key,
        )
        episode_result: AgentWorkflowResult | None = None
        rewards = None
        try:
            async with proxy_client:
                # Run the user code.
                try:
                    rewards = await self._run_agent(proxy_client.session_api_key, data)
                except Exception as exc:
                    logger.warning(
                        "Agent task failed (%s: %s). This trajectory will be rejected.",
                        type(exc).__name__,
                        exc,
                        exc_info=True,
                    )
                    raise

                if isinstance(rewards, AgentWorkflowResult):
                    episode_result = rewards
                    rewards = rewards.reward

                # Assign rewards back according to user code output
                if isinstance(rewards, dict):
                    for completion_id, reward in rewards.items():
                        await proxy_client.set_reward(completion_id, reward)
                elif isinstance(rewards, float):
                    await proxy_client.set_last_reward(rewards)
                else:
                    raise ValueError(f"Invalid reward type: {type(rewards)}")
        except aiohttp.ClientResponseError as exc:
            # Only an implicit last-reward write can legitimately have no target.
            # Export may filter incomplete interactions, so use the raw end count.
            if (
                not isinstance(rewards, float)
                or exc.status != 400
                or proxy_client.interaction_count != 0
            ):
                raise
            # The failed session was already finalized and discard was attempted.
            interactions = {}
        else:
            interactions = await proxy_client.export_interactions(
                discount=self.discount,
                style=self.export_style,
                drop_retry_orphans=self.drop_retry_orphans,
            )
        await self._validate_exported_interactions(interactions, data)
        # The agent finished without calling the policy, so there is nothing to
        # train on. Reject it like an empty online session.
        if not interactions:
            logger.warning(
                f"Session {proxy_client.session_id} has no interactions, "
                "trajectory will be rejected."
            )
            return None
        if episode_result is not None:
            episode_id = self._episode_tensor_id(
                f"{proxy_task_id}:{proxy_client.session_id}"
            )
            for interaction in interactions.values():
                interaction.apply_episode_result(
                    episode_result,
                    episode_id=episode_id,
                )

        # Record stats
        last_id = list(interactions.keys())[-1] if interactions else None
        if last_id and interactions:
            last_reward = interactions[last_id].reward
            stats_tracker.get(workflow_context.stat_scope()).scalar(reward=last_reward)

        return interactions
