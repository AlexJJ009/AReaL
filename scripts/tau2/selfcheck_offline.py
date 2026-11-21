# SPDX-License-Identifier: Apache-2.0

"""Score saved tau2 / AgentNoiseBench trajectories with the self-check prompt.

Offline arm of the pre-experiment.  It re-reads trajectories that already exist
on disk, so it costs no sampling and a prompt revision is just a re-run.

Two variants, chosen with ``--variant``:

``full``
    One user message holding the ``[#n]`` rendering of the transcript.  The
    model can locate events, so ``start_message_id`` / ``end_message_id`` /
    ``evidence_message_ids`` come back.

``lite``
    The episode's own message list is rebuilt -- system prompt, tool schemas
    and every turn -- and the instruction is appended as one more user turn, so
    the model reads the context it lived through.  No numbering is visible.
    The system+tools block is byte-identical to the episode's, which is both
    what keeps the shared prefix cached and what gives the model the tool list
    it needs to judge ``verifiability``; it also means the request carries the
    task's tools, so the model may answer with a tool call instead of JSON.
    That outcome is counted separately as the ``tool_call`` failure class.

Outputs, under ``--output-dir``:

``records.jsonl``
    One line per trajectory: provenance, Q_i, omega_i, failure class, parsed
    events, raw model output, token usage.
``summary.json``
    Counts and rates per condition: failure classes, Q_i distribution, and the
    event-field breakdown.

Example::

    python scripts/tau2/selfcheck_offline.py \\
        --input "$D/eval-runs/.../noisebench/*.json" \\
        --variant full --language en \\
        --base-url http://127.0.0.1:23001/v1 \\
        --model Qwen/Qwen3-4B-Instruct-2507 \\
        --output-dir "$D/selfcheck-runs/20261119-full-qwen3-4b"
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from examples.tau2.selfcheck import (
    NormalizedTrajectory,
    format_user_script,
    load_simulations,
    to_openai_messages,
)

from areal.selfcheck import (
    max_message_id,
    parse_self_check,
    render_transcript,
    result_q,
)
from areal.selfcheck.prompt import (
    PROMPT_VERSIONS,
    ROLE_TAG_VERSIONS,
    SCRIPT_VERSIONS,
    build_instruction,
)
from areal.selfcheck.schema import DEFAULT_PROMPT_VERSION, decoding_schema
from areal.utils import logging

logger = logging.getLogger("SelfCheckOffline")

# Domains whose policy and tool schemas can be rebuilt for the lite variant.
# The trajectory does not store them, so they come from the tau2 registry and
# the file name has to say which domain produced the run.
_DOMAIN_HINTS = ("airline", "retail", "telecom")


def infer_domain(path: str) -> str | None:
    """Guess the tau2 domain from a results file name."""
    stem = Path(path).stem.lower()
    for domain in _DOMAIN_HINTS:
        if stem.startswith(domain):
            return domain
    return None


def infer_condition(path: str) -> str:
    """``airline_user_cognition.json`` -> ``user_cognition``; else ``official``."""
    stem = Path(path).stem
    for domain in _DOMAIN_HINTS:
        if stem.lower().startswith(domain + "_"):
            return stem[len(domain) + 1 :]
    return stem


@dataclasses.dataclass
class EpisodeContext:
    """The system prompt and tool schemas the policy ran with."""

    system_prompt: str
    tools: list[dict[str, Any]]


_CONTEXT_CACHE: dict[str, EpisodeContext] = {}


def load_context_file(path: str | Path) -> None:
    """Populate the context cache from ``dump_agent_context.py`` output.

    This is how the lite variant runs where tau2 is not installed: the system
    prompt and tool schemas are dumped once on a machine that has it.
    """
    payload = json.loads(Path(path).read_text())
    for domain, context in payload.items():
        if not context.get("system_prompt") or not context.get("tools"):
            raise ValueError(f"{path}: {domain} has no system_prompt or tools")
        _CONTEXT_CACHE[domain] = EpisodeContext(
            system_prompt=context["system_prompt"], tools=context["tools"]
        )
    logger.info("loaded agent context for %s", ", ".join(sorted(payload)))


def episode_context(domain: str) -> EpisodeContext:
    """A domain's system prompt and tool schemas.

    Served from the cache when ``--context-file`` was given, otherwise rebuilt
    from the tau2 registry, imported lazily so the full variant and the tests
    do not need tau2 installed.
    """
    if domain in _CONTEXT_CACHE:
        return _CONTEXT_CACHE[domain]
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    from tau2.registry import registry

    env = registry.get_env_constructor(domain)()
    context = EpisodeContext(
        system_prompt=SYSTEM_PROMPT.format(
            domain_policy=env.get_policy(), agent_instruction=AGENT_INSTRUCTION
        ),
        tools=[tool.openai_schema for tool in env.get_tools()],
    )
    _CONTEXT_CACHE[domain] = context
    return context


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
    domain: str | None,
    version: str = DEFAULT_PROMPT_VERSION,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, int]:
    """Build ``(messages, tools, max_message_id)`` for one trajectory."""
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

    if domain is None:
        raise ValueError(
            "the lite variant needs the domain to rebuild the system prompt "
            "and tool schemas; pass --domain or name files <domain>_*.json"
        )
    context = episode_context(domain)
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
    domain: str | None,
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
    """
    messages, tools, top_id = build_request(
        trajectory,
        variant=variant,
        language=language,
        domain=domain,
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
        )
        if attempt == 1:
            # The honest "does this prompt work" number, before any retry.
            first = record["failure"]
        record["first_attempt_failure"] = first
        if record["failure"] == "ok":
            break

    assert record is not None
    record.setdefault("first_attempt_failure", record["failure"])
    return record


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
) -> dict[str, Any]:
    if failure_override is not None:
        failure, events, q, parsed_detail = failure_override, [], 1.0, detail
        compliance: tuple[str, ...] = ()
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
        "raw_output": output,
        "finish_reason": finish_reason,
        "attempts": attempts,
        "usage": usage,
        "elapsed_s": round(elapsed, 3),
    }


def _verify_records_file(path: Path, records: list[dict[str, Any]]) -> str | None:
    """Return a description of how ``path`` differs from ``records``, else ``None``.

    Checks what a downstream reader actually does: every line parses as JSON, and the
    lines correspond one-to-one with the records by ``source_id``.
    """
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    parsed: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError as exc:
            return f"line {number} of {len(lines)} does not parse ({exc})"
    if len(parsed) != len(records):
        return f"{len(parsed)} lines for {len(records)} records"
    want = [r["source_id"] for r in records]
    got = [r.get("source_id") for r in parsed]
    if got != want:
        return "source_id order or contents differ from the scored records"
    return None


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per condition: failure rates, Q distribution, field counts."""
    by_condition: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for record in records:
        by_condition[record["meta"].get("condition", "unknown")].append(record)

    def block(group: list[dict[str, Any]]) -> dict[str, Any]:
        failures = collections.Counter(r["failure"] for r in group)
        valid = [r for r in group if r["failure"] == "ok"]
        q_counts = collections.Counter(r["q"] for r in valid)
        events = [e for r in valid for e in r["events"]]
        return {
            "n": len(group),
            "n_valid": len(valid),
            "invalid_rate": round(1 - len(valid) / len(group), 4) if group else None,
            "failures": dict(failures),
            "q_distribution": {str(k): v for k, v in sorted(q_counts.items())},
            "mean_q": (
                round(sum(r["q"] for r in valid) / len(valid), 4) if valid else None
            ),
            "n_trajectories_with_events": sum(1 for r in valid if r["events"]),
            "n_events": len(events),
            "certainty": dict(collections.Counter(e["certainty"] for e in events)),
            "verifiability": dict(
                collections.Counter(e["verifiability"] for e in events)
            ),
            "effect": dict(collections.Counter(e["effect"] for e in events)),
            "mean_reward": (
                round(
                    sum(r["reward"] for r in group if r["reward"] is not None)
                    / max(1, sum(1 for r in group if r["reward"] is not None)),
                    4,
                )
            ),
        }

    return {
        "overall": block(records),
        "by_condition": {k: block(v) for k, v in sorted(by_condition.items())},
    }


def dry_run(
    args: argparse.Namespace,
    trajectories: list[NormalizedTrajectory],
    output_dir: Path,
) -> int:
    """Build every request and write it out without contacting a model.

    This is how the prompt gets inspected and its size estimated before any GPU
    time is spent, and it is the part of the script that runs on a CPU-only
    box.
    """
    path = output_dir / "prompts.jsonl"
    sizes: list[int] = []
    with path.open("w") as handle:
        for trajectory in trajectories:
            messages, tools, top_id = build_request(
                trajectory,
                variant=args.variant,
                version=args.prompt_version,
                language=args.language,
                domain=args.domain or trajectory.meta.get("domain"),
            )
            chars = sum(len(m.get("content") or "") for m in messages)
            sizes.append(chars)
            handle.write(
                json.dumps(
                    {
                        "source_id": trajectory.source_id,
                        "meta": trajectory.meta,
                        "variant": args.variant,
                        "prompt_version": args.prompt_version,
                        "max_message_id": top_id,
                        "n_messages": len(messages),
                        "n_tools": len(tools or []),
                        "prompt_chars": chars,
                        "messages": messages,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    sizes.sort()
    logger.info(
        "dry run: %d requests, prompt chars min/median/max %d/%d/%d -> %s",
        len(sizes),
        sizes[0],
        sizes[len(sizes) // 2],
        sizes[-1],
        path,
    )
    return 0


async def run(args: argparse.Namespace) -> int:
    paths: list[str] = []
    for pattern in args.input:
        matched = sorted(glob.glob(pattern))
        if not matched:
            logger.warning("no files matched %s", pattern)
        paths.extend(matched)
    if not paths:
        logger.error("no input files")
        return 2

    if args.context_file:
        load_context_file(args.context_file)

    trajectories: list[NormalizedTrajectory] = []
    for path in paths:
        domain = args.domain or infer_domain(path)
        loaded = load_simulations(
            path, extra={"condition": infer_condition(path), "domain": domain}
        )
        trajectories.extend(loaded)
        logger.info("%s: %d trajectories", Path(path).name, len(loaded))

    if args.max_trajectories:
        trajectories = trajectories[: args.max_trajectories]
    if not trajectories:
        logger.error("no trajectories with messages")
        return 2

    positional = sum(1 for t in trajectories if t.positional_ids)
    if positional:
        logger.warning(
            "%d/%d trajectories fell back to positional numbering",
            positional,
            len(trajectories),
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    if records_path.exists() and not args.overwrite and not args.dry_run:
        logger.error("%s exists; pass --overwrite to replace it", records_path)
        return 2

    if args.dry_run:
        return dry_run(args, trajectories, output_dir)

    if args.max_attempts > 1 and args.retry_temperature <= 0:
        logger.error(
            "--retry-temperature must exceed 0: at 0 the server reproduces the "
            "same reply and rejection sampling cannot escape a bad one"
        )
        return 2
    if not args.model or not args.base_url:
        logger.error("--model and --base-url are required unless --dry-run")
        return 2

    from openai import AsyncOpenAI

    api_key = os.environ.get(args.api_key_env, "EMPTY")
    client = AsyncOpenAI(base_url=args.base_url, api_key=api_key, timeout=args.timeout)
    semaphore = asyncio.Semaphore(args.concurrency)

    started = time.monotonic()
    tasks = [
        score_one(
            client,
            trajectory,
            variant=args.variant,
            version=args.prompt_version,
            language=args.language,
            domain=args.domain or trajectory.meta.get("domain"),
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            semaphore=semaphore,
            json_schema_decoding=args.json_schema,
            max_attempts=args.max_attempts,
            retry_temperature=args.retry_temperature,
        )
        for trajectory in trajectories
    ]

    records: list[dict[str, Any]] = []
    with records_path.open("w") as handle:
        for index, coro in enumerate(asyncio.as_completed(tasks), start=1):
            record = await coro
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 25 == 0 or index == len(tasks):
                logger.info("scored %d/%d", index, len(tasks))

    # The in-memory list is authoritative; records.jsonl is a derived artifact. On
    # 2026-11-21 a 4B run produced a file with all 394 records intact plus one extra,
    # front-truncated line, which made a plain `for line in open(...)` reader raise
    # halfway through an analysis. The mechanism was never identified, so verify the
    # file against what we meant to write instead of trusting it: a torn line that
    # nobody checks is worse than one that stops the run.
    integrity = _verify_records_file(records_path, records)
    if integrity is not None:
        logger.error("records.jsonl integrity: %s -- rewriting from memory", integrity)
        with records_path.open("w") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        again = _verify_records_file(records_path, records)
        if again is not None:
            raise RuntimeError(f"records.jsonl still corrupt after rewrite: {again}")

    summary = summarise(records)
    summary["run"] = {
        "variant": args.variant,
        "prompt_version": args.prompt_version,
        "language": args.language,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "concurrency": args.concurrency,
        "json_schema_decoding": args.json_schema,
        "max_attempts": args.max_attempts,
        "retry_temperature": args.retry_temperature,
        "n_inputs": len(paths),
        "n_trajectories": len(trajectories),
        "positional_id_fallbacks": positional,
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )

    overall = summary["overall"]
    logger.info(
        "done: %d trajectories, invalid rate %.3f, mean Q %s, %.1fs",
        overall["n"],
        overall["invalid_rate"],
        overall["mean_q"],
        summary["run"]["wall_seconds"],
    )
    logger.info("records: %s", records_path)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="results.json paths or globs (tau2 or AgentNoiseBench shape)",
    )
    parser.add_argument("--variant", choices=("full", "lite"), required=True)
    parser.add_argument(
        "--prompt-version",
        choices=PROMPT_VERSIONS,
        default="4.1",
        help=(
            "Prompt version. 4.1 is the frozen original; 4.2 adds the "
            "tool-error exclusion and the tightened non_verifiable rule; 4.3 "
            "additionally shows the model the user's script, which requires the "
            "source file to carry a 'tasks' list."
        ),
    )
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--model", help="required unless --dry-run")
    parser.add_argument("--base-url", help="required unless --dry-run")
    parser.add_argument(
        "--api-key-env",
        default="SELFCHECK_API_KEY",
        help="environment variable holding the API key (never the key itself)",
    )
    parser.add_argument(
        "--domain",
        choices=_DOMAIN_HINTS,
        help="override the domain inferred from the file name (lite needs it)",
    )
    parser.add_argument(
        "--context-file",
        help="JSON from scripts/tau2/dump_agent_context.py; lets the lite "
        "variant run without tau2 installed",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="completion cap; keep it at the benchmark's own reply length",
    )
    parser.add_argument(
        "--json-schema",
        action="store_true",
        help="constrain decoding with the grammar-compilable schema subset",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help="resample while the reply does not parse (rejection sampling)",
    )
    parser.add_argument(
        "--retry-temperature",
        type=float,
        default=0.7,
        help="temperature for attempts after the first; must exceed 0, because "
        "temperature=0 reproduces the same reply and the retry would be a no-op",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-trajectories", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and dump the requests without calling a model",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
