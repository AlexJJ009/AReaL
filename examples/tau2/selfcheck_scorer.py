# SPDX-License-Identifier: Apache-2.0

"""Request construction and scoring shared by the offline and online self-check.

The offline script (``scripts/tau2/selfcheck_offline.py``) and the online path
inside the PPO rollout both build the request and parse the reply here, so the
two measure the same prompt.  The only input that differs between them is
where the lite variant's system prompt and tool schemas come from: offline
looks them up per domain, online takes them from the runner that drove the
episode.  Callers resolve that themselves and pass an :class:`EpisodeContext`.

The online part (:func:`score_episode`, :func:`run_selfcheck`) runs inside the
PPO rollout after the episode's reward is fixed.  It never raises an
``Exception``: the proxy workflow replays the whole episode on any exception
from ``run()``, which would pay for the user simulator a second time.

Nothing here imports tau2; run objects are read by duck typing.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from examples.tau2.selfcheck import (
    NormalizedTrajectory,
    format_user_script,
    normalize_messages,
    policy_turn_by_message_id,
    to_openai_messages,
)

from areal.selfcheck import (
    SelfCheckEvent,
    compute_omega_v5,
    event_weight,
    max_message_id,
    parse_self_check,
    parse_self_check_v5,
    render_transcript,
    result_q,
)
from areal.selfcheck.prompt import (
    ROLE_TAG_VERSIONS,
    SCRIPT_VERSIONS,
    build_instruction,
)
from areal.selfcheck.schema import (
    DEFAULT_PROMPT_VERSION,
    V5_VERSIONS,
    decoding_schema,
)
from areal.utils import logging

__all__ = [
    "EpisodeContext",
    "SELFCHECK_STATUS",
    "SelfCheckOutcome",
    "SelfCheckSettings",
    "build_request",
    "compute_turn_q",
    "run_selfcheck",
    "score_episode",
    "score_one",
    "task_user_scenario",
    "tasks_missing_user_script",
    "trajectory_from_run",
    "user_script_for",
]

logger = logging.getLogger("SelfCheckScorer")


@dataclasses.dataclass
class EpisodeContext:
    """The system prompt and tool schemas the policy ran with."""

    system_prompt: str
    tools: list[dict[str, Any]]


def user_script_for(trajectory: NormalizedTrajectory, version: str) -> str | None:
    """The script block for a script-carrying prompt version, or None.

    Raises:
        ValueError: If the version needs a script and this trajectory has none.
            Falling back to the script-free wording would put two different
            prompts in one records.jsonl with nothing left to tell them apart.
    """
    if version not in SCRIPT_VERSIONS:
        return None
    script = format_user_script(trajectory.meta.get("user_scenario"))
    if not script:
        raise ValueError(
            f"prompt version {version} needs the user script, but "
            f"{trajectory.source_id} carries no usable user_scenario "
            f"(its source file may have no 'tasks' list)"
        )
    return script


def build_request(
    trajectory: NormalizedTrajectory,
    *,
    variant: str,
    language: str,
    context: EpisodeContext | None,
    version: str = DEFAULT_PROMPT_VERSION,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, int]:
    """Build ``(messages, tools, max_message_id)`` for one trajectory.

    *context* is read only by the lite variant, which rebuilds the episode's
    own message list behind the policy's system prompt and tool schemas.

    Raises:
        ValueError: If the lite variant is asked for without a context.
    """
    top_id = max_message_id(trajectory.messages)
    script = user_script_for(trajectory, version)

    if variant == "full":
        instruction = build_instruction(
            "full",
            language,
            transcript=render_transcript(
                trajectory.messages, role_tags=version in ROLE_TAG_VERSIONS
            ),
            version=version,
            user_script=script,
        )
        return [{"role": "user", "content": instruction}], None, top_id

    if context is None:
        raise ValueError(
            "the lite variant needs the episode's system prompt and tool "
            "schemas (an EpisodeContext)"
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": context.system_prompt}
    ]
    messages.extend(to_openai_messages(trajectory.raw_messages))
    messages.append(
        {
            "role": "user",
            "content": build_instruction(
                "lite", language, version=version, user_script=script
            ),
        }
    )
    return messages, context.tools, top_id


async def score_one(
    client: Any,
    trajectory: NormalizedTrajectory,
    *,
    variant: str,
    language: str,
    context: EpisodeContext | None,
    model: str,
    version: str = DEFAULT_PROMPT_VERSION,
    temperature: float,
    max_tokens: int,
    semaphore: asyncio.Semaphore,
    json_schema_decoding: bool = False,
    max_attempts: int = 1,
    retry_temperature: float = 0.7,
) -> dict[str, Any]:
    """Send the self-check request, retrying while the reply does not parse.

    The first attempt runs at *temperature*; retries run at
    *retry_temperature*, which must be above zero.  On this server
    ``temperature=0`` is bit-reproducible (four sequential identical requests
    returned the identical string), so retrying at zero would resample the same
    failure and the rejection loop would be a no-op.

    A request that raises is recorded as ``request_error`` with Q=1.0 rather
    than propagated.
    """
    messages, tools, top_id = build_request(
        trajectory,
        variant=variant,
        language=language,
        context=context,
        version=version,
    )
    base: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }
    if tools:
        base["tools"] = tools
    if json_schema_decoding:
        base["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": f"selfcheck_{variant}",
                "schema": decoding_schema(variant, version),  # type: ignore[arg-type]
            },
        }

    started = time.monotonic()
    record: dict[str, Any] | None = None
    # The honest "does this prompt work" number, before any retry. Set by the
    # first attempt whether it returned a reply or raised.
    first: str | None = None
    for attempt in range(1, max_attempts + 1):
        kwargs = dict(
            base,
            temperature=temperature if attempt == 1 else retry_temperature,
        )
        async with semaphore:
            try:
                response = await client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                logger.warning(
                    "request failed for %s (attempt %d): %s",
                    trajectory.source_id,
                    attempt,
                    exc,
                )
                record = _record(
                    trajectory,
                    variant=variant,
                    version=version,
                    top_id=top_id,
                    output="",
                    failure_override="request_error",
                    detail=str(exc),
                    elapsed=time.monotonic() - started,
                    attempts=attempt,
                )
                if first is None:
                    first = record["failure"]
                continue

        choice = response.choices[0]
        output = choice.message.content or ""
        # A tools-enabled request can come back as a structured tool call rather
        # than text; surface it so it lands in the `tool_call` failure class.
        if not output and getattr(choice.message, "tool_calls", None):
            output = "<tool_call>" + json.dumps(
                [
                    {"name": c.function.name, "arguments": c.function.arguments}
                    for c in choice.message.tool_calls
                ],
                ensure_ascii=False,
            )
        usage = getattr(response, "usage", None)
        record = _record(
            trajectory,
            variant=variant,
            version=version,
            top_id=top_id,
            output=output,
            elapsed=time.monotonic() - started,
            usage={
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
            }
            if usage
            else None,
            finish_reason=choice.finish_reason,
            attempts=attempt,
            response_model=getattr(response, "model", None),
        )
        if first is None:
            first = record["failure"]
        if record["failure"] == "ok":
            break

    assert record is not None and first is not None
    record["first_attempt_failure"] = first
    return record


def _user_message_ids(trajectory: NormalizedTrajectory) -> frozenset[int]:
    """The ``[#n]`` ids of the transcript's user turns.

    Prompt 5.0 requires every reported error to be located at a user message,
    and ``parse_self_check_v5`` enforces that rule only when it is given the
    ids. They come from the same normalised messages the transcript was
    rendered from, so an id the model could have read is never rejected for
    being absent here.
    """
    return frozenset(
        message.message_id for message in trajectory.messages if message.role == "user"
    )


def _record(
    trajectory: NormalizedTrajectory,
    *,
    variant: str,
    top_id: int,
    version: str = DEFAULT_PROMPT_VERSION,
    output: str,
    elapsed: float,
    failure_override: str | None = None,
    detail: str = "",
    usage: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    attempts: int = 1,
    response_model: str | None = None,
) -> dict[str, Any]:
    v5 = version in V5_VERSIONS
    # 5.0 answers one binary question and locates typed errors at user turns, so
    # it has no events, no certainty/verifiability/effect and no Q tier. The
    # record keeps `omega` as the common field across versions and carries the
    # 5.0-only parts in `user_error` / `errors`; `q`, `events` and `compliance`
    # stay present and empty so a reader written for 4.x does not KeyError on a
    # 5.0 line. Which fields are meaningful is decided by `prompt_version`.
    user_error: bool | None = None
    errors: list[dict[str, Any]] = []
    if failure_override is not None:
        failure, events, q, parsed_detail = failure_override, [], 1.0, detail
        compliance: tuple[str, ...] = ()
        if v5:
            # The same neutral fallback compute_omega_v5 applies to an invalid
            # record: a request that never produced an answer is a measurement
            # of the judge, not evidence about the user.
            user_error = None
    elif v5:
        v5_result = parse_self_check_v5(
            output,
            max_message_id=top_id,
            version=version,
            user_message_ids=_user_message_ids(trajectory),
        )
        failure = v5_result.failure
        events = []
        compliance = ()
        q = compute_omega_v5(v5_result)
        parsed_detail = v5_result.detail
        user_error = v5_result.user_error if v5_result.ok else None
        errors = [dataclasses.asdict(e) for e in v5_result.errors]
    else:
        result = parse_self_check(
            output,
            variant=variant,  # type: ignore[arg-type]
            max_message_id=top_id if variant == "full" else None,
            version=version,
        )
        failure = result.failure
        events = [dataclasses.asdict(e) for e in result.events]
        q = result_q(result)
        parsed_detail = result.detail
        compliance = result.compliance

    return {
        "source_id": trajectory.source_id,
        "meta": trajectory.meta,
        "reward": trajectory.reward,
        "termination_reason": trajectory.termination_reason,
        "n_messages": len(trajectory.messages),
        "max_message_id": top_id,
        "positional_ids": trajectory.positional_ids,
        "variant": variant,
        "prompt_version": version,
        "failure": failure,
        "detail": parsed_detail,
        # Prompt rules the output broke without being invalid; see parse_self_check.
        "compliance": list(compliance),
        "q": q,
        "omega": q,
        "events": events,
        # 5.0 only; None on both 4.x records and on a 5.0 record that did not
        # parse, where the verdict is unknown rather than False.
        "user_error": user_error,
        "errors": errors,
        "raw_output": output,
        "finish_reason": finish_reason,
        # The model name the server reports; logged, not enforced.
        "response_model": response_model,
        "attempts": attempts,
        "usage": usage,
        "elapsed_s": round(elapsed, 3),
    }


# -- online scoring inside the rollout -------------------------------------

# Integer codes carried by the ``selfcheck_status`` tensor column.
SELFCHECK_STATUS: dict[str, int] = {
    "ok": 0,
    "invalid": 1,
    "request_error": 2,
    "skipped_success": 3,
    "skipped_no_policy_turn": 4,
    "no_script": 5,
    "deadline": 6,
}

# What counts as a successful episode; the same default as the reward gate in
# ``areal.trainer.ppo.omega.compute_omega_weights``.
SUCCESS_THRESHOLD = 1.0 - 1e-6


@dataclasses.dataclass(frozen=True)
class SelfCheckSettings:
    """The ``selfcheck_*`` fields of ``Tau2PPOConfig`` without the prefix.

    Passed to the workflow as a plain dict (``dataclasses.asdict``), as
    ``econfig`` is, and rebuilt with :meth:`from_dict`.  Holds the name of the
    key's environment variable, never the key.
    """

    model: str
    base_url: str
    variant: str
    weighting: str
    language: str
    prompt_version: str
    max_tokens: int
    api_key_env: str
    temperature: float
    json_schema: bool
    max_attempts: int
    retry_temperature: float
    request_timeout: float
    deadline_seconds: float
    concurrency: int
    skip_success: bool

    def __post_init__(self) -> None:
        if not self.model or not self.base_url:
            raise ValueError("self-check needs a scorer model and base_url")
        # Rebuilt from a dict inside the workflow, past validate_selfcheck, so
        # the one rule turn weighting depends on is checked again here.
        if self.weighting == "turn" and self.variant != "full":
            raise ValueError(
                "selfcheck_weighting='turn' requires selfcheck_variant='full': "
                "only the full variant locates events by message id"
            )

    @classmethod
    def from_config(cls, config: Any) -> SelfCheckSettings:
        return cls(
            **{
                f.name: getattr(config, f"selfcheck_{f.name}")
                for f in dataclasses.fields(cls)
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelfCheckSettings:
        return cls(**data)


@dataclasses.dataclass(frozen=True)
class SelfCheckOutcome:
    """One episode's self-check result, as it enters the training metadata."""

    status: str
    q: float
    elapsed_s: float
    record: dict[str, Any]
    # One entry per policy turn, under turn weighting only.  Every outcome
    # carries it then, skips and errors as all 1.0, because the batch concat
    # refuses episodes whose metadata keys differ.
    turn_q: list[float] | None = None

    def metadata(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "selfcheck_q": float(self.q),
            "selfcheck_status": SELFCHECK_STATUS[self.status],
            "selfcheck_elapsed_s": float(self.elapsed_s),
        }
        if self.turn_q is not None:
            out["selfcheck_turn_q"] = [float(value) for value in self.turn_q]
        return out


def count_policy_turns(messages: list[Any]) -> int:
    """Policy completions, by the rule of ``examples.tau2.agent.policy_turns``.

    The orchestrator's fixed greeting is an assistant message without
    ``raw_data``; only generated completions carry it.
    """
    return sum(
        getattr(m, "role", None) == "assistant"
        and getattr(m, "raw_data", None) is not None
        for m in messages
    )


def _turn_q_and_uncovered(
    events: list[SelfCheckEvent],
    raw_messages: list[dict[str, Any]],
    n_policy_turns: int,
) -> tuple[list[float], int]:
    turn_of = policy_turn_by_message_id(raw_messages)
    if len(turn_of) != n_policy_turns:
        raise ValueError(
            f"{len(turn_of)} policy completions in the messages, "
            f"{n_policy_turns} expected"
        )
    policy_ids = sorted(turn_of, key=turn_of.__getitem__)
    if policy_ids != sorted(policy_ids):
        raise ValueError("policy completion ids are out of trajectory order")
    turn_q = [1.0] * n_policy_turns
    uncovered = 0
    for event in events:
        q = event_weight(event)
        if q >= 1.0:
            continue
        if event.start_message_id is None:
            raise ValueError("turn weighting needs events with start_message_id")
        start = event.start_message_id
        end = math.inf if event.end_message_id is None else event.end_message_id
        hit = False
        previous = 0
        for k, policy_id in enumerate(policy_ids):
            # Turn k consumes the messages (previous, policy_id]: the context
            # since the last completion, then its own completion.
            if start <= policy_id and end > previous:
                turn_q[k] = min(turn_q[k], q)
                hit = True
            previous = policy_id
        uncovered += not hit
    return turn_q, uncovered


def compute_turn_q(
    events: list[SelfCheckEvent],
    raw_messages: list[dict[str, Any]],
    n_policy_turns: int,
) -> list[float]:
    """Per-policy-turn Q under the D4 span rule (full variant).

    Each policy completion consumes the messages since the previous one, plus
    itself: turn k owns ids ``(p_{k-1}, p_k]``, with ``p_k`` the id of the k-th
    completion and ``p_{-1} = 0``.  A confirmed event with ``q(e) < 1`` lowers
    every turn whose window meets ``[start_message_id, end_message_id]``;
    ``end_message_id = None`` runs to the end of the trajectory.  Overlapping
    events take the min, and turns no event reaches keep 1.0.

    Assigning a message to the completion that reads it, not to the one before
    it, follows the prompt: ``start_message_id`` is the user message where the
    issue first appears, and the turn that acted before it did not see it.  An
    event that starts after the last completion therefore reaches no turn.

    Args:
        events: Parsed events; only ``certainty``, ``verifiability``,
            ``effect`` and the two span ids are read.
        raw_messages: The tau2 message dicts the transcript was rendered from,
            ``raw_data`` included, so ids match the judge's ``[#n]``.
        n_policy_turns: Policy completions in the episode; must match the
            messages, since the list aligns with the exported ``turn_ids``.

    Returns:
        ``n_policy_turns`` values in ``[0, 1]``, indexed by turn.
    """
    return _turn_q_and_uncovered(events, raw_messages, n_policy_turns)[0]


def trajectory_from_run(run_info: Any, *, source_id: str) -> NormalizedTrajectory:
    """Build the offline input shape from a finished ``Tau2RunInfo``.

    Messages are dumped the way the AReaL attempt record and tau2's
    ``results.json`` store them, and the task's ``user_scenario`` lands in
    ``meta`` where :func:`user_script_for` looks for it, so the online request
    is built from the same fields as the offline one.
    """
    raw = [m.model_dump(mode="json") for m in run_info.messages]
    messages, positional = normalize_messages(raw)
    task = run_info.task
    return NormalizedTrajectory(
        source_id=source_id,
        messages=messages,
        raw_messages=raw,
        reward=float(run_info.reward),
        termination_reason=run_info.stop_reason,
        positional_ids=positional,
        meta={
            "task_id": getattr(task, "id", None),
            "user_scenario": task_user_scenario(task),
        },
    )


def task_user_scenario(task: Any) -> dict[str, Any] | None:
    """A tau2 task's ``user_scenario`` in the JSON shape ``results.json`` stores."""
    scenario = getattr(task, "user_scenario", None)
    return scenario.model_dump(mode="json") if scenario is not None else None


def tasks_missing_user_script(
    rows: Iterable[Mapping[str, Any]],
    version: str,
    tasks_for: Callable[[str, str | None, str], Mapping[str, Any]],
) -> list[str]:
    """Training tasks for which ``version`` would have no user script.

    The startup check behind the rollout's ``no_script`` fallback: a task listed
    here would be trained unweighted on every episode. It renders the script
    exactly as :func:`trajectory_from_run` and :func:`user_script_for` do.

    Args:
        rows: Training rows with ``domain``, ``task_id`` and optionally
            ``task_pack`` and ``split``, as the rollout workflow reads them.
        version: Self-check prompt version; versions outside
            ``SCRIPT_VERSIONS`` need no script and return ``[]``.
        tasks_for: ``(domain, task_pack, split) -> {task_id: task}``; called
            once per distinct triple.

    Returns:
        Identifiers of the tasks without a script, in first-seen order.

    Raises:
        ValueError: If a row names a task its source does not contain.
    """
    if version not in SCRIPT_VERSIONS:
        return []
    sources: dict[tuple[str, str | None, str], Mapping[str, Any]] = {}
    seen: set[tuple[str, str | None, str, str]] = set()
    missing: list[str] = []
    plain = 0
    for row in rows:
        domain, task_id = row["domain"], str(row["task_id"])
        pack = row.get("task_pack") or None
        split = row.get("split") or "train"
        if (domain, pack, split, task_id) in seen:
            continue
        seen.add((domain, pack, split, task_id))
        if (domain, pack, split) not in sources:
            sources[domain, pack, split] = tasks_for(domain, pack, split)
        label = f"{domain}/{task_id}" if pack is None else f"{pack}:{domain}/{task_id}"
        task = sources[domain, pack, split].get(task_id)
        if task is None:
            raise ValueError(f"training task {label} not found in its source")
        scenario = task_user_scenario(task)
        if format_user_script(scenario) is None:
            missing.append(label)
        elif isinstance(scenario.get("instructions"), str):
            plain += 1
    if plain:
        # Accepted, but not the structured shape the offline runs measured.
        logger.warning(
            "%d training tasks give the user script as one plain-string "
            "instructions block, not the structured sections",
            plain,
        )
    return missing


# One client and one semaphore per event loop.  The workflow is rebuilt for
# every episode, so these cannot live on it; and asyncio objects are bound to
# the loop they were first used in.  Each entry keeps its loop so a new loop
# that reuses a dead loop's id() does not inherit its objects.
_CLIENTS: dict[tuple[Any, ...], tuple[asyncio.AbstractEventLoop, Any]] = {}
_SEMAPHORES: dict[
    tuple[Any, ...], tuple[asyncio.AbstractEventLoop, asyncio.Semaphore]
] = {}
_SEEN_MODELS: set[str] = set()


def _make_client(settings: SelfCheckSettings) -> Any:
    from openai import AsyncOpenAI

    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        logger.warning(
            "%s is unset; sending the scorer requests with a placeholder key",
            settings.api_key_env,
        )
        api_key = "EMPTY"
    return AsyncOpenAI(
        base_url=settings.base_url,
        api_key=api_key,
        timeout=settings.request_timeout,
    )


def _loop_cached(cache: dict, key: tuple[Any, ...], factory: Any) -> Any:
    loop = asyncio.get_running_loop()
    for stale in [k for k, (owner, _) in cache.items() if owner.is_closed()]:
        del cache[stale]
    full_key = (id(loop), *key)
    entry = cache.get(full_key)
    if entry is None or entry[0] is not loop:
        entry = (loop, factory())
        cache[full_key] = entry
    return entry[1]


def _client_and_semaphore(settings: SelfCheckSettings) -> tuple[Any, asyncio.Semaphore]:
    client = _loop_cached(
        _CLIENTS,
        (settings.base_url, settings.api_key_env, settings.request_timeout),
        lambda: _make_client(settings),
    )
    semaphore = _loop_cached(
        _SEMAPHORES,
        (settings.base_url, settings.concurrency),
        lambda: asyncio.Semaphore(settings.concurrency),
    )
    return client, semaphore


def _status_of(record: dict[str, Any]) -> str:
    failure = record.get("failure")
    if failure == "ok":
        return "ok"
    if failure == "request_error":
        return "request_error"
    return "invalid"


async def _score(
    settings: SelfCheckSettings,
    run_info: Any,
    agent_context: EpisodeContext | None,
    source_id: str,
) -> tuple[str, float, dict[str, Any]]:
    if count_policy_turns(run_info.messages) == 0:
        return "skipped_no_policy_turn", 1.0, {}
    reward = float(run_info.reward)
    if settings.skip_success and reward >= SUCCESS_THRESHOLD:
        return "skipped_success", 1.0, {"reward": reward}
    trajectory = trajectory_from_run(run_info, source_id=source_id)
    try:
        user_script_for(trajectory, settings.prompt_version)
    except ValueError as exc:
        # The startup coverage check should have refused this task.
        logger.warning("no user script for %s: %s", source_id, exc)
        return "no_script", 1.0, {"detail": str(exc)}

    client, semaphore = _client_and_semaphore(settings)
    deadline = asyncio.timeout(settings.deadline_seconds)
    try:
        async with deadline:
            record = await score_one(
                client,
                trajectory,
                variant=settings.variant,
                language=settings.language,
                context=agent_context if settings.variant == "lite" else None,
                model=settings.model,
                version=settings.prompt_version,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                semaphore=semaphore,
                json_schema_decoding=settings.json_schema,
                max_attempts=settings.max_attempts,
                retry_temperature=settings.retry_temperature,
            )
    except TimeoutError:
        if not deadline.expired():
            raise
        logger.warning(
            "self-check for %s passed its %.0fs deadline",
            source_id,
            settings.deadline_seconds,
        )
        return "deadline", 1.0, {"detail": f"deadline {settings.deadline_seconds}s"}

    model_name = record.get("response_model")
    if model_name and model_name not in _SEEN_MODELS:
        _SEEN_MODELS.add(model_name)
        logger.info("self-check scorer replies as model %s", model_name)
    status = _status_of(record)
    return status, float(record["q"]), record


async def score_episode(
    settings: SelfCheckSettings | dict[str, Any],
    run_info: Any,
    agent_context: EpisodeContext | None,
    *,
    source_id: str = "",
) -> SelfCheckOutcome:
    """Score one finished episode with the external scorer.

    Skips without a request (Q=1.0) when the episode has no policy turn, when
    ``skip_success`` is set and the reward is a success, or when a
    script-carrying prompt version finds no user script.  Any error, a reply
    that does not parse, or the overall deadline also yields Q=1.0 with its
    status.  Only cancellation (a ``BaseException``) propagates.
    """
    started = time.monotonic()
    turn_q = _neutral_turn_q(settings, run_info)
    try:
        if not isinstance(settings, SelfCheckSettings):
            settings = SelfCheckSettings.from_dict(settings)
        status, q, record = await _score(settings, run_info, agent_context, source_id)
        if turn_q is not None and status == "ok":
            raw = [m.model_dump(mode="json") for m in run_info.messages]
            events = [SelfCheckEvent(**event) for event in record["events"]]
            scored, uncovered = _turn_q_and_uncovered(events, raw, len(turn_q))
            # Q can sit below every turn's weight when an event starts after
            # the last completion; the count keeps that visible.
            record["turn_q"] = scored
            record["turn_uncovered_events"] = uncovered
            turn_q = scored
    except Exception as exc:  # noqa: BLE001 - an exception here replays the episode
        logger.warning(
            "self-check failed for %s: %s: %s", source_id, type(exc).__name__, exc
        )
        status, q = "request_error", 1.0
        record = {"failure": "request_error", "detail": f"{type(exc).__name__}: {exc}"}
    return SelfCheckOutcome(
        status=status,
        q=q,
        elapsed_s=time.monotonic() - started,
        record=record,
        turn_q=turn_q,
    )


def _neutral_turn_q(
    settings: SelfCheckSettings | dict[str, Any], run_info: Any
) -> list[float] | None:
    """All-1.0 turn weights under turn weighting, None otherwise; never raises."""
    try:
        weighting = (
            settings.weighting
            if isinstance(settings, SelfCheckSettings)
            else settings.get("weighting")
        )
        if weighting != "turn":
            return None
        return [1.0] * count_policy_turns(run_info.messages)
    except Exception:  # noqa: BLE001 - an exception here replays the episode
        logger.warning("could not count policy turns", exc_info=True)
        return None


def write_selfcheck_record(
    path: Path, outcome: SelfCheckOutcome, settings: Any, attempt: str
) -> None:
    """Write the sidecar ``<attempt>.selfcheck.json`` next to the attempt record.

    A separate file leaves the completed record's shape alone and survives a
    self-check that is cancelled.  Failure to write is logged, never raised.
    """
    try:
        if isinstance(settings, SelfCheckSettings):
            settings = dataclasses.asdict(settings)
        payload = {
            **outcome.record,
            "attempt": attempt,
            "status": outcome.status,
            "status_code": SELFCHECK_STATUS[outcome.status],
            "q": outcome.q,
            "elapsed_s": round(outcome.elapsed_s, 3),
            "settings": settings,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
    except Exception:  # noqa: BLE001 - the episode outcome must survive
        logger.warning("could not write self-check record %s", path, exc_info=True)


async def run_selfcheck(
    settings: SelfCheckSettings | dict[str, Any],
    run_info: Any,
    agent_context: EpisodeContext | None,
    *,
    source_id: str,
    attempt: str,
    sidecar_path: Path | None,
) -> dict[str, Any]:
    """Score, write the sidecar record, and return the episode metadata.

    The workflow's whole self-check step; it never raises an ``Exception``.
    """
    started = time.monotonic()
    try:
        outcome = await score_episode(
            settings, run_info, agent_context, source_id=source_id
        )
        if sidecar_path is not None:
            write_selfcheck_record(sidecar_path, outcome, settings, attempt)
        return outcome.metadata()
    except Exception:  # noqa: BLE001 - an exception here replays the episode
        logger.warning("self-check step failed for %s", source_id, exc_info=True)
        return SelfCheckOutcome(
            status="request_error",
            q=1.0,
            elapsed_s=time.monotonic() - started,
            record={},
            turn_q=_neutral_turn_q(settings, run_info),
        ).metadata()
