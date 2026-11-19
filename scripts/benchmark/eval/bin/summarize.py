#!/usr/bin/env python3
"""Summarise this run's τ²-bench and AgentNoiseBench results into two Markdown tables.

Usage: summarize.py [RUN_DIR]
Reads <run>/taubench/*.json and <run>/noisebench/*.json; prints to stdout.
"""

from __future__ import annotations

import json
import pathlib
import statistics
import sys


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.fmean(xs) if xs else float("nan")


def load(path):
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # a truncated or absent file is a result too
        print(f"<!-- {path.name}: unreadable: {exc} -->")
        return None


def rows_for(path):
    doc = load(path)
    if not doc:
        return None
    sims = doc.get("simulations") or []
    if not sims:
        return {"name": path.stem, "sims": 0}
    ri = [s.get("reward_info") or {} for s in sims]
    return {
        "name": path.stem,
        "sims": len(sims),
        "reward": mean(r.get("reward") for r in ri),
        "perfect": sum(1 for r in ri if r.get("reward") == 1.0) / len(sims),
        "task_success": mean(r.get("task_success") for r in ri),
        "nl": mean(r.get("average_nl_reward") for r in ri),
        "nl_checks": sum(len(r.get("nl_assertions") or []) for r in ri),
        "traj_ok": mean(1.0 if r.get("traj_ok") else 0.0 for r in ri),
        "sga": mean(r.get("sga") for r in ri),
        "deviations": sum(
            1 for r in ri for d in (r.get("step_deviations") or []) if d.get("deviated")
        ),
        "audited": sum(len(r.get("step_deviations") or []) for r in ri),
        "injections": sum(len(s.get("noise_injections") or []) for s in sims),
        "steps": mean(len(s.get("messages") or []) for s in sims),
        "terminations": {
            t: sum(1 for s in sims if s.get("termination_reason") == t)
            for t in {s.get("termination_reason") for s in sims}
        },
    }


def main() -> None:
    run = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")

    tau2 = sorted((run / "taubench").glob("*.json"))
    if tau2:
        print("### τ²-bench\n")
        print(
            "| run | sims | mean reward | all-pass share | mean messages | terminations |"
        )
        print("| --- | ---: | ---: | ---: | ---: | --- |")
        for p in tau2:
            r = rows_for(p)
            if not r or not r["sims"]:
                print(f"| {p.stem} | 0 | – | – | – | no simulations |")
                continue
            term = ", ".join(f"{k}:{v}" for k, v in sorted(r["terminations"].items()))
            print(
                f"| {r['name']} | {r['sims']} | {r['reward']:.3f} | {r['perfect']:.3f} "
                f"| {r['steps']:.1f} | {term} |"
            )
        print()

    nb = sorted((run / "noisebench").glob("*.json"))
    if nb:
        print("### AgentNoiseBench\n")
        print(
            "| condition | sims | mean reward | all-pass | NL judge | NL checks "
            "| traj_ok | SGA | deviated/audited | injections |"
        )
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in nb:
            r = rows_for(p)
            if not r or not r["sims"]:
                print(f"| {p.stem} | 0 | – | – | – | – | – | – | – | – |")
                continue
            print(
                f"| {r['name']} | {r['sims']} | {r['reward']:.3f} | {r['perfect']:.3f} "
                f"| {r['nl']:.3f} | {r['nl_checks']} | {r['traj_ok']:.3f} | {r['sga']:.3f} "
                f"| {r['deviations']}/{r['audited']} | {r['injections']} |"
            )


if __name__ == "__main__":
    main()
