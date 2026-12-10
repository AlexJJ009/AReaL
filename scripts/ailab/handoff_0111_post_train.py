#!/usr/bin/env python3
"""Zero-GPU post-training handoff trigger for host 0111 (6-GPU RL -> 2+4+2 eval split).

Runs periodically via cron on `zhangzhixia`. Once ALL 6-GPU AReaL training RJobs pinned
to `0111` (`lgx-*-6gpu-0111*`) have exited, it triggers strictly once:
  1. Submits a 2-GPU AReaL unseen-user evaluation job (`EVAL_MODE=pending`, pinned to
     `0111`, priority=2) to finish any remaining unseen cross-family evaluations.
  2. Starts the `PhAI-27B-sle-v6` 3-checkpoint (`step205`, `step410`, `step615`) Relay
     evaluation launcher on `0111` with strictly `--max-pods 4` (leaving 2 GPUs for
     AReaL eval + 2 GPUs for permanent `gpu-27b-bf16` = 8/8 GPUs).

Writes a `.done` marker file after firing so it never triggers twice.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

D = Path("/root/phai-data/lgx")
REPO = D / "Areal"
STATE_DIR = D / "eval-runs/_auto_eval_watcher"
DONE_FLAG = STATE_DIR / "handoff_0111_post_train.done"

HOST_0111 = "gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn"
NODE_TAG_0111 = f"node/{HOST_0111}"
V6_EVAL_SCRIPT = Path(
    "/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs/lgx/eval-qwen38-27b/run_eval_27b.sh"
)
V6_CKPTS_JSON = Path(
    "/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs/lgx/eval-qwen38-27b/sle-v6-checkpoints.json"
)

TERMINAL_STATES = {
    "Succeeded",
    "Failed",
    "Stopped",
    "Cancelled",
    "Canceled",
    "Terminated",
}


def is_0111_6gpu_train_job(name: str, gpu: int, tag_str: str) -> bool:
    """Return True if a job is one of our 6-GPU training jobs pinned to 0111."""
    return (
        name.startswith("lgx-")
        and gpu >= 6
        and ("0111" in tag_str or "-0111-" in name or name.endswith("-0111"))
    )


def find_active_0111_train_jobs() -> list[tuple[str, str]]:
    """Return list of `(job_name, status)` for active/queued 6-GPU training jobs on 0111."""
    from brainpp.rjob.client import RJobClient

    c = RJobClient()
    jobs = c.list_v2(
        page=1, page_size=80, self_only=False, quotagroups=["llmagent_sle_gpu"]
    )
    active: list[tuple[str, str]] = []
    for j in jobs:
        cur = j.status.current.name
        if cur in TERMINAL_STATES:
            continue
        name = j.metadata.name
        t0 = (
            next(iter(j.spec.tasks.values()))
            if isinstance(j.spec.tasks, dict)
            else j.spec.tasks[0]
        )
        gpu = int(getattr(t0.template.resources, "gpu", 0) or 0)
        aff = getattr(t0.template, "affinity", None)
        ptags = getattr(aff, "positiveTags", None) or [] if aff else []
        tag_str = ",".join(ptags)
        if is_0111_6gpu_train_job(name, gpu, tag_str):
            active.append((name, cur))
    return sorted(active)


def build_handoff_commands(
    dry_run: bool = False,
    areal_priority: int = 2,
    v6_max_pods: int = 4,
    v6_run_tag: str = "sle-v6",
    v6_idle_ttl: int = 3600,
) -> tuple[list[str], dict[str, str], list[str], dict[str, str]]:
    """Build (areal_2gpu_cmd, areal_2gpu_env, v6_4gpu_cmd, v6_4gpu_env)."""
    areal_script = str(REPO / "scripts/benchmark/eval/submit_eval_2gpu_rjob.sh")
    areal_cmd = ["bash", areal_script, "--dry-run" if dry_run else "--submit"]
    areal_env = {
        "JOB_NAME": "lgx-eval-unseen-2gpu-0111",
        "NODE_TAG": NODE_TAG_0111,
        "PRIORITY": str(areal_priority),
        "EVAL_MODE": "pending",
    }
    v6_env = {
        "COLOCATE_POD_CPU": "22",
        "COLOCATE_POD_MEM_GIB": "268",
        "COLOCATE_HICACHE_GB": "32",
        "CLUSTER_PRIORITY": "7",
        "IDLE_TTL_SECONDS": str(v6_idle_ttl),
    }
    v6_cmd = [
        str(V6_EVAL_SCRIPT),
        "--dry-run" if dry_run else "--start",
        "--colocate",
        "--host",
        HOST_0111,
        "--checkpoints-file",
        str(V6_CKPTS_JSON),
        "--run-tag",
        v6_run_tag,
        "--max-pods",
        str(v6_max_pods),
    ]
    return areal_cmd, areal_env, v6_cmd, v6_env


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="Ignore existing .done flag.")
    ap.add_argument("--areal-priority", type=int, default=2)
    ap.add_argument("--v6-max-pods", type=int, default=4)
    ap.add_argument("--v6-run-tag", default="sle-v6")
    ap.add_argument("--v6-idle-ttl", type=int, default=3600)
    args = ap.parse_args()

    ts = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    if DONE_FLAG.exists() and not args.force and not args.dry_run:
        return

    active_train = find_active_0111_train_jobs()
    if active_train:
        print(
            f"[{ts}] Waiting: {len(active_train)} active 0111 6-GPU train job(s): {active_train}"
        )
        return

    areal_cmd, areal_env_updates, v6_cmd, v6_env_updates = build_handoff_commands(
        dry_run=args.dry_run,
        areal_priority=args.areal_priority,
        v6_max_pods=args.v6_max_pods,
        v6_run_tag=args.v6_run_tag,
        v6_idle_ttl=args.v6_idle_ttl,
    )
    print(
        f"[{ts}] TRIGGERED (dry_run={args.dry_run}): 0 active 0111 6-GPU train jobs "
        f"-> launching 2-GPU AReaL unseen eval + {args.v6_max_pods}-GPU v6 eval on 0111"
    )

    env = os.environ.copy()
    env.update(areal_env_updates)
    r_areal = subprocess.run(areal_cmd, env=env, text=True, capture_output=True)
    print(f"[{ts}] AReaL 2-GPU eval rc={r_areal.returncode}:")
    if r_areal.stdout:
        print(r_areal.stdout.strip())
    if r_areal.stderr:
        print(r_areal.stderr.strip())
    if r_areal.returncode != 0:
        raise SystemExit(r_areal.returncode)

    v6_env = os.environ.copy()
    v6_env.update(v6_env_updates)
    r_v6 = subprocess.run(v6_cmd, env=v6_env, text=True, capture_output=True)
    print(f"[{ts}] v6 {args.v6_max_pods}-GPU eval rc={r_v6.returncode}:")
    if r_v6.stdout:
        print(r_v6.stdout.strip())
    if r_v6.stderr:
        print(r_v6.stderr.strip())
    if r_v6.returncode != 0:
        raise SystemExit(r_v6.returncode)

    if not args.dry_run:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        DONE_FLAG.write_text(
            json.dumps(
                {
                    "triggered_at": ts,
                    "areal_cmd": areal_cmd,
                    "areal_env": areal_env_updates,
                    "v6_cmd": v6_cmd,
                    "v6_env": v6_env_updates,
                    "areal_stdout": r_areal.stdout.strip(),
                    "v6_stdout": r_v6.stdout.strip(),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
