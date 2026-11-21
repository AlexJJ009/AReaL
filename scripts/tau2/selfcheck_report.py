# SPDX-License-Identifier: Apache-2.0

"""Score the self-check itself: validity, discrimination and localization.

AgentNoiseBench labels noise **per episode**, not per message: the condition is
baked into the user scenario and `noise_injections` is null in our runs.  So
the only ground truth available is the condition a trajectory came from, and
this report uses it in the one way it supports:

* `user_*` conditions are positives -- the simulated user really is unreliable,
  so a self-check with discriminative power should fire there.
* `clean` is a negative -- nothing was injected.
* `tool_*` conditions are the sharper negative: something *is* wrong in the
  episode, but it is the tool, not the user.  Firing there is an attribution
  error, which a raw "does it fire" rate would score as success.

Localization is measured only against what is checkable without per-message
labels: whether `start_message_id` lands on a user message at all.  Whether it
lands on the *right* user message needs the case study, so the report also
dumps the flagged excerpts.

Usage::

    python scripts/tau2/selfcheck_report.py \\
        --records ../.scratch/selfcheck/run-full/records.jsonl \\
        --input '../.scratch/selfcheck/real/*.json' \\
        --output-dir ../.scratch/selfcheck/report-full
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from examples.tau2.selfcheck import load_simulations

from areal.utils import logging

logger = logging.getLogger("SelfCheckReport")

# How many flagged trajectories to quote in the case-study dump per condition.
CASES_PER_CONDITION = 3


def condition_class(condition: str) -> str:
    """Positives are user-side noise; both negatives are kept apart."""
    if condition.startswith("user_"):
        return "user_noise"
    if condition.startswith("tool_"):
        return "tool_noise"
    return "clean"


def confirmed(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in record["events"] if e.get("certainty") == "confirmed"]


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarise(records: list[dict[str, Any]], key) -> dict[str, Any]:
    """Aggregate records under an arbitrary grouping key."""
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for record in records:
        groups[key(record)].append(record)

    out: dict[str, Any] = {}
    for name, group in sorted(groups.items()):
        valid = [r for r in group if r["failure"] == "ok"]
        fired = [r for r in valid if confirmed(r)]
        suspected_only = [r for r in valid if not confirmed(r) and r["events"]]
        rewards = [r["reward"] for r in group if r["reward"] is not None]
        q_valid = [r["q"] for r in valid]
        out[name] = {
            "n": len(group),
            "json_valid_rate": _rate(len(valid), len(group)),
            # Before any retry: the honest "does this prompt work" number, and
            # the one comparable with a run that had no rejection sampling.
            "json_valid_rate_first_attempt": _rate(
                sum(
                    1
                    for r in group
                    if r.get("first_attempt_failure", r["failure"]) == "ok"
                ),
                len(group),
            ),
            "mean_attempts": (
                round(statistics.mean([r.get("attempts", 1) for r in group]), 3)
                if group
                else None
            ),
            "failures": dict(collections.Counter(r["failure"] for r in group)),
            # Prompt rules broken without invalidating the record. These used to be
            # validity failures; they are measured here so demoting them cannot hide a
            # drift in how well the model follows the prompt.
            "compliance_violation_rate": _rate(
                sum(1 for r in group if r.get("compliance")), len(group)
            ),
            "first_attempt_failures": dict(
                collections.Counter(
                    r.get("first_attempt_failure", r["failure"]) for r in group
                )
            ),
            # Detection rate counts an episode once, however many events it has.
            "fire_rate": _rate(len(fired), len(valid)),
            "suspected_only_rate": _rate(len(suspected_only), len(valid)),
            "mean_q": round(statistics.mean(q_valid), 4) if q_valid else None,
            "q_distribution": dict(sorted(collections.Counter(q_valid).items())),
            "events_per_fired_episode": (
                round(sum(len(confirmed(r)) for r in fired) / len(fired), 2)
                if fired
                else None
            ),
            "verifiability": dict(
                collections.Counter(
                    e["verifiability"] for r in valid for e in confirmed(r)
                )
            ),
            # Watched on purpose: the reworded verifiable/non_verifiable pair
            # does not literally cover "the agent never asked at all", so a
            # jump in `unclear` here is the sign that the gap is being used.
            "unclear_share": _rate(
                sum(
                    1
                    for r in valid
                    for e in confirmed(r)
                    if e["verifiability"] == "unclear"
                ),
                sum(len(confirmed(r)) for r in valid),
            ),
            "effect": dict(
                collections.Counter(e["effect"] for r in valid for e in confirmed(r))
            ),
            "mean_reward": round(statistics.mean(rewards), 4) if rewards else None,
        }
    return out


def localization(
    records: list[dict[str, Any]], messages_by_id: dict[str, list]
) -> dict[str, Any]:
    """Where do the flagged ids land, and are they inside the transcript?"""
    roles: collections.Counter[str] = collections.Counter()
    missing_transcript = 0
    spans: list[int] = []
    unresolved_end = 0
    for record in records:
        if record["failure"] != "ok":
            continue
        messages = messages_by_id.get(record["source_id"])
        if messages is None:
            missing_transcript += 1
            continue
        by_id = {m.message_id: m for m in messages}
        for event in confirmed(record):
            start = event.get("start_message_id")
            if start is None:
                roles["no_id_reported"] += 1
                continue
            message = by_id.get(start)
            roles[message.role if message else "out_of_range"] += 1
            end = event.get("end_message_id")
            if end is None:
                unresolved_end += 1
            else:
                spans.append(end - start)
    total = sum(roles.values())
    return {
        "n_confirmed_events": total,
        "start_id_role": dict(roles),
        # The instruction asks for the *user* message where the issue appears.
        "start_on_user_rate": _rate(roles.get("user", 0), total),
        "unresolved_end_rate": _rate(unresolved_end, total),
        "median_span": statistics.median(spans) if spans else None,
        "records_without_transcript": missing_transcript,
    }


def cases(
    records: list[dict[str, Any]], messages_by_id: dict[str, list]
) -> list[dict[str, Any]]:
    """Quote the flagged messages so the events can be judged by hand."""
    per_condition: collections.Counter[str] = collections.Counter()
    out: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda r: r["source_id"]):
        events = confirmed(record) if record["failure"] == "ok" else []
        if not events:
            continue
        condition = record["meta"].get("condition", "unknown")
        if per_condition[condition] >= CASES_PER_CONDITION:
            continue
        per_condition[condition] += 1
        messages = messages_by_id.get(record["source_id"], [])
        by_id = {m.message_id: m for m in messages}
        out.append(
            {
                "source_id": record["source_id"],
                "condition": condition,
                "reward": record["reward"],
                "q": record["q"],
                "events": [
                    {
                        **event,
                        "quoted": [
                            {
                                "message_id": mid,
                                "role": by_id[mid].role,
                                "content": (by_id[mid].content or "")[:600],
                            }
                            for mid in sorted(
                                set(event.get("evidence_message_ids") or [])
                                | (
                                    {event["start_message_id"]}
                                    if event.get("start_message_id")
                                    else set()
                                )
                            )
                            if mid in by_id
                        ],
                    }
                    for event in events
                ],
            }
        )
    return out


def run(args: argparse.Namespace) -> int:
    records = [
        json.loads(line)
        for path in args.records
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]
    if not records:
        logger.error("no records")
        return 2

    messages_by_id: dict[str, list] = {}
    for pattern in args.input:
        for path in sorted(glob.glob(pattern)):
            for trajectory in load_simulations(path):
                messages_by_id[trajectory.source_id] = trajectory.messages
    # load_simulations keys source_id off the file stem, which is what the
    # scorer recorded, so the two sides join without a separate index.
    logger.info("%d records, %d transcripts", len(records), len(messages_by_id))

    report = {
        "n_records": len(records),
        "by_condition": summarise(
            records, lambda r: r["meta"].get("condition", "unknown")
        ),
        "by_class": summarise(
            records,
            lambda r: condition_class(r["meta"].get("condition", "unknown")),
        ),
        "by_domain": summarise(records, lambda r: str(r["meta"].get("domain"))),
        "localization": localization(records, messages_by_id),
    }
    by_class = report["by_class"]
    user_rate = by_class.get("user_noise", {}).get("fire_rate")
    clean_rate = by_class.get("clean", {}).get("fire_rate")
    tool_rate = by_class.get("tool_noise", {}).get("fire_rate")
    report["discrimination"] = {
        "fire_rate_user_noise": user_rate,
        "fire_rate_clean": clean_rate,
        "fire_rate_tool_noise": tool_rate,
        # Positive means the self-check fires more on real user noise than on
        # episodes with no user noise. Near zero means no discriminative power.
        "gap_user_minus_clean": (
            round(user_rate - clean_rate, 4)
            if user_rate is not None and clean_rate is not None
            else None
        ),
        "gap_user_minus_tool": (
            round(user_rate - tool_rate, 4)
            if user_rate is not None and tool_rate is not None
            else None
        ),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    (output_dir / "cases.json").write_text(
        json.dumps(cases(records, messages_by_id), ensure_ascii=False, indent=2)
    )

    print(json.dumps(report["discrimination"], indent=2))
    print(json.dumps(report["localization"], indent=2))
    print(f"-> {output_dir}/report.json, {output_dir}/cases.json")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="the same trajectory files the records were scored from",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
