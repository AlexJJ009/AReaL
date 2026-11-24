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

Two input shapes:

``--input``
    ``results.json`` files from the official tau2 runner or AgentNoiseBench,
    read through :func:`examples.tau2.selfcheck.load_simulations`.

``--areal-run``
    ``--output-root`` directories of ``scripts/tau2/evaluate.py``, read through
    :func:`load_areal_run`. An AReaL attempt record stores the transcript but
    not the task, so the user script that 4.3 and 5.0 need is recovered from the
    tau2 registry by domain, split and task id.

Outputs, under ``--output-dir``:

``records.jsonl``
    One line per trajectory: provenance, Q_i, omega_i, failure class, parsed
    events, raw model output, token usage. Under prompt version 5.0 the record
    carries ``user_error`` and ``errors`` instead of events, and ``omega`` is
    0.0 or 1.0.
``summary.json``
    Counts and rates per condition: failure classes, Q_i distribution, and the
    event-field breakdown; a ``v5`` block when the records are 5.0.

Example::

    python scripts/tau2/selfcheck_offline.py \\
        --input "$D/eval-runs/.../noisebench/*.json" \\
        --variant full --language en \\
        --base-url http://127.0.0.1:23001/v1 \\
        --model Qwen/Qwen3-4B-Instruct-2507 \\
        --output-dir "$D/selfcheck-runs/20261119-full-qwen3-4b"

    python scripts/tau2/selfcheck_offline.py \\
        --areal-run "$D/selfcheck-v5-runs/user-3-4b" \\
        --variant full --prompt-version 5.0 --language en \\
        --base-url http://127.0.0.1:30000/v1 \\
        --model Qwen/Qwen3.8-27B-FP8 \\
        --output-dir "$D/selfcheck-v5-runs/scored/user-3-4b-by-27b"
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from examples.tau2.selfcheck import (
    NormalizedTrajectory,
    load_areal_attempt,
    load_simulations,
)

# EpisodeContext and user_script_for are re-exported: callers and tests import
# them from the offline script.
from examples.tau2.selfcheck_scorer import (  # noqa: F401
    EpisodeContext,
    task_user_scenario,
    user_script_for,
)
from examples.tau2.selfcheck_scorer import build_request as _build_request
from examples.tau2.selfcheck_scorer import score_one as _score_one

from areal.selfcheck.prompt import PROMPT_VERSIONS
from areal.selfcheck.schema import DEFAULT_PROMPT_VERSION, V5_VERSIONS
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


_SCENARIO_CACHE: dict[tuple[str, str], dict[str, dict[str, Any] | None]] = {}
_PACK_SCENARIO_CACHE: dict[tuple[str, str], dict[str, dict[str, Any] | None]] = {}


def _user_scenarios(domain: str, split: str) -> dict[str, dict[str, Any] | None]:
    """``{task_id: user_scenario}`` for one domain and official split.

    An AReaL attempt record stores the transcript but not the task, so the
    script-carrying prompt versions (4.3 and 5.0) have to recover the user
    scenario from the benchmark itself. The registry reads TAU2_DATA_DIR, which
    is the same pinned task data the episodes were generated against, so the
    script attached here is the one the user simulator was actually given.
    """
    key = (domain, split)
    if key not in _SCENARIO_CACHE:
        from tau2.registry import registry

        _SCENARIO_CACHE[key] = {
            str(task.id): task_user_scenario(task)
            for task in registry.get_tasks_loader(domain)(split)
        }
    return _SCENARIO_CACHE[key]


def _pack_user_scenarios(
    pack_path: str, domain: str
) -> dict[str, dict[str, Any] | None]:
    """``{task_id: user_scenario}`` for one domain of a task pack.

    Reads ``<pack_path>/<domain>/tasks.json`` directly so scoring a task-pack
    evaluation run recovers each task's user script without touching the
    official registry or needing tau2 installed.
    """
    key = (pack_path, domain)
    if key not in _PACK_SCENARIO_CACHE:
        tasks_file = Path(pack_path) / domain / "tasks.json"
        tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
        _PACK_SCENARIO_CACHE[key] = {
            str(task["id"]): task.get("user_scenario")
            for task in tasks
            if isinstance(task, dict) and "id" in task
        }
    return _PACK_SCENARIO_CACHE[key]


def _run_task_pack(root: Path) -> tuple[str | None, str | None]:
    """Return ``(pack_name, pack_path)`` from ``manifest.json`` if present."""
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return None, None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pack = manifest.get("task_pack")
    if not isinstance(pack, dict):
        return None, None
    path = pack.get("path")
    name = pack.get("name")
    return (
        str(name) if name else None,
        str(path) if path else None,
    )


def load_areal_run(
    root: str | Path, *, statuses: tuple[str, ...] = ("completed",)
) -> list[NormalizedTrajectory]:
    """Load the episodes of one ``scripts/tau2/evaluate.py`` output directory.

    ``evaluate.py`` writes one directory per episode under ``trajectories/``,
    named ``<domain>:<task_id>:trial<n>``, holding one JSON record per attempt.
    Those records are the trajectories this study's own evaluations produce, as
    opposed to the ``simulations`` files :func:`load_simulations` reads.

    Args:
        root: The ``--output-root`` of the evaluation.
        statuses: Which attempt statuses to keep. The default keeps only
            ``completed``: an ``error`` attempt holds whatever partial
            transcript existed when it failed and carries no reward, so
            scoring it would measure an infrastructure failure as a user one.

    Returns:
        Trajectories with ``domain``, ``task_id``, ``trial``, ``split``,
        ``status`` and ``user_scenario`` in ``meta``, and ``condition`` set to
        the task pack name (for ``--task-pack`` runs) or ``official``.

    Raises:
        FileNotFoundError: If ``root`` has no ``trajectories`` directory, which
            means the path is not an evaluation output root.
    """
    root = Path(root)
    trajectory_root = root / "trajectories"
    if not trajectory_root.is_dir():
        raise FileNotFoundError(f"{root} holds no trajectories/ directory")
    pack_name, pack_path = _run_task_pack(root)
    out: list[NormalizedTrajectory] = []
    for path in sorted(trajectory_root.glob("*/*.json")):
        record = json.loads(path.read_text())
        if record.get("status") not in statuses:
            continue
        trajectory = load_areal_attempt(path)
        if trajectory is None:
            continue
        domain = record.get("domain")
        task_id = str(record.get("task_id"))
        split = record.get("split") or "test"
        if not domain:
            scenario = None
        elif pack_path:
            scenario = _pack_user_scenarios(pack_path, domain).get(task_id)
        else:
            scenario = _user_scenarios(domain, split).get(task_id)
        trajectory.meta.update(
            run_root=str(root),
            domain=domain,
            task_id=task_id,
            trial=record.get("trial"),
            split=split,
            condition=pack_name or "official",
            task_pack=pack_name,
            user_llm=record.get("user_llm"),
            user_scenario=scenario,
        )
        out.append(trajectory)
    return out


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


def _lite_context(variant: str, domain: str | None) -> EpisodeContext | None:
    """The offline source of the lite variant's context: the per-domain registry."""
    if variant != "lite":
        return None
    if domain is None:
        raise ValueError(
            "the lite variant needs the domain to rebuild the system prompt "
            "and tool schemas; pass --domain or name files <domain>_*.json"
        )
    return episode_context(domain)


def build_request(
    trajectory: NormalizedTrajectory,
    *,
    variant: str,
    language: str,
    domain: str | None,
    version: str = DEFAULT_PROMPT_VERSION,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, int]:
    """Build ``(messages, tools, max_message_id)`` for one trajectory.

    Resolves the lite context from *domain*, then defers to the shared builder.
    """
    return _build_request(
        trajectory,
        variant=variant,
        language=language,
        context=_lite_context(variant, domain),
        version=version,
    )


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
    """Score one trajectory; see ``examples.tau2.selfcheck_scorer.score_one``."""
    return await _score_one(
        client,
        trajectory,
        variant=variant,
        language=language,
        context=_lite_context(variant, domain),
        model=model,
        version=version,
        temperature=temperature,
        max_tokens=max_tokens,
        semaphore=semaphore,
        json_schema_decoding=json_schema_decoding,
        max_attempts=max_attempts,
        retry_temperature=retry_temperature,
    )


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


def _mean_reward(records: list[dict[str, Any]]) -> float | None:
    """Mean official reward over the records that carry one, else ``None``."""
    rewards = [r["reward"] for r in records if r.get("reward") is not None]
    return round(sum(rewards) / len(rewards), 4) if rewards else None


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
        summary = {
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
        # 5.0 reports a verdict and typed errors instead of events, so the
        # event-field counters above are empty for it and the breakdown it does
        # have is added here rather than replacing them: a records.jsonl can
        # hold only one prompt version, but one analysis reads several
        # summary.json files side by side and the shared keys stay in place.
        v5 = [r for r in group if r.get("prompt_version") in V5_VERSIONS]
        if v5:
            v5_valid = [r for r in v5 if r["failure"] == "ok"]
            flagged = [r for r in v5_valid if r["user_error"]]
            errors = [e for r in v5_valid for e in r["errors"]]
            summary["v5"] = {
                "n": len(v5),
                "n_valid": len(v5_valid),
                "n_user_error": len(flagged),
                # Over the valid records only: an unparsed record carries no
                # verdict, and counting it as "no user error" would move this
                # rate with the judge's format compliance.
                "user_error_rate": (
                    round(len(flagged) / len(v5_valid), 4) if v5_valid else None
                ),
                "mean_omega": (
                    round(sum(r["omega"] for r in v5_valid) / len(v5_valid), 4)
                    if v5_valid
                    else None
                ),
                "n_errors": len(errors),
                "error_type": dict(collections.Counter(e["type"] for e in errors)),
                # A verdict of user_error with an empty errors list breaks the
                # prompt's own rule, so it is counted rather than averaged away.
                "n_user_error_without_errors": sum(
                    1 for r in v5_valid if r["user_error"] and not r["errors"]
                ),
                "mean_reward_user_error": _mean_reward(flagged),
                "mean_reward_clean": _mean_reward(
                    [r for r in v5_valid if not r["user_error"]]
                ),
            }
        return summary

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
    for pattern in args.input or ():
        matched = sorted(glob.glob(pattern))
        if not matched:
            logger.warning("no files matched %s", pattern)
        paths.extend(matched)
    if not paths and not args.areal_run:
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
    for root in args.areal_run or ():
        loaded = load_areal_run(root)
        trajectories.extend(loaded)
        logger.info("%s: %d completed episodes", root, len(loaded))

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
        help="results.json paths or globs (tau2 or AgentNoiseBench shape)",
    )
    parser.add_argument(
        "--areal-run",
        nargs="+",
        help="--output-root directories of scripts/tau2/evaluate.py runs; "
        "reads their trajectories/ attempt records instead of a results.json "
        "and recovers each task's user script from the tau2 registry",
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
            "source file to carry a 'tasks' list. 5.0 replaces the event "
            "triplet with one binary user-error verdict plus typed errors, and "
            "exists for the 'full' variant only."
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
    args = parser.parse_args(argv)
    if not args.input and not args.areal_run:
        parser.error("pass --input, --areal-run, or both")
    # schema_version() refuses a lite 5.0 record, so the request would fail per
    # trajectory rather than once. 5.0 locates every error at a [#n] user turn,
    # which only the numbered full transcript shows.
    if args.prompt_version in V5_VERSIONS and args.variant != "full":
        parser.error(f"prompt version {args.prompt_version} has no lite variant")
    return args


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
