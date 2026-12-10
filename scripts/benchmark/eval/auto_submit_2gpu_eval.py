#!/usr/bin/env python3
"""Zero-GPU automatic 2-GPU evaluation trigger for completed Step-120 checkpoints.

Designed to run periodically on the thin dev machine (`zhangzhixia`, <=30 MiB RSS,
zero GPU usage, zero heavy imports):
  1. Scans `/root/phai-data/lgx/ppo-runs/user-aware-ppo/*/checkpoints/**/default/*globalstep119`
     for completed checkpoints matching eligible arm prefixes (new Retail w30mem arms,
     Dual-Domain `mixed-*` arms, plus any explicitly requested `--extra-arm`).
  2. Verifies the checkpoint directory is fully written (`config.json` + model weights,
     mtime >= `min_age_sec` old so it never triggers mid-save).
  3. Checks completion across:
     - Seen 3-user τ² + AgentNoiseBench ms200 (`qwen3-4b`, `qwen35-4b`, `qwen38-27b`)
     - Unseen 4-user τ² + AgentNoiseBench ms200 (`ministral-3-3b`, `gemma-4-e4b`,
       `gemma-4-12b`, `glm-4.7-flash` mt512)
  4. Queries live RJobs via `brainpp.rjob.client.RJobClient` (no unfiltered `rjob list`):
     - Prevents duplicate submissions while an auto-eval RJob is already Running/Inqueue.
     - Chooses the pinned host (`1745` or `0111`) with >=2 free GPUs (or fewer queued jobs).
  5. Submits `scripts/benchmark/eval/submit_eval_2gpu_rjob.sh --submit` with `EVAL_MODE=ckpt`,
     `PRIORITY=2`, and explicit `NODE_TAG` pinning.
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
STUDY_ROOT = D / "ppo-runs/user-aware-ppo"
SEEN_OUT = D / "eval-runs/20261129-unified-tau2-noisebench"
BATCH1_OUT = D / "eval-runs/20261208-unseen-crossfamily"
EXTRA3_OUT = D / "eval-runs/20261209-unseen-extra3"
GLM_OUT = D / "eval-runs/20261210-glm47-mt512"
STATE_DIR = D / "eval-runs/_auto_eval_watcher"

DEFAULT_ELIGIBLE_PREFIXES = (
    "retail-m1-uacritic-userseq",
    "retail-m1-uacritic-bal-w30",
    "mixed-m1-",
    "mixed-base-",
    "mixed-grpo-",
)
DEFAULT_EXCLUDED_SUBSTRINGS = ("warmup",)

HOST_TAGS = {
    "1745": "node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn",
    "0111": "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
}
HOST_TOTAL_GPUS = {"1745": 8, "0111": 8}

SEEN_USERS = ("qwen3-4b", "qwen35-4b", "qwen38-27b")
BATCH1_USERS = ("ministral-3-3b", "gemma-4-e4b")
EXTRA3_USERS = ("gemma-4-12b",)
GLM_USERS = ("glm-4.7-flash",)
NB_EXPECTED_PER_USER = 24  # 2 domains (airline, retail) x 12 conditions


def is_arm_eligible(
    arm_name: str,
    prefixes: tuple[str, ...] = DEFAULT_ELIGIBLE_PREFIXES,
    extra_arms: set[str] | None = None,
) -> bool:
    if any(ex in arm_name for ex in DEFAULT_EXCLUDED_SUBSTRINGS):
        return False
    if extra_arms and arm_name in extra_arms:
        return True
    return any(arm_name.startswith(p) for p in prefixes)


def is_checkpoint_complete(
    ckpt_dir: Path, now: float | None = None, min_age_sec: float = 90.0
) -> bool:
    if not ckpt_dir.is_dir():
        return False
    cfg = ckpt_dir / "config.json"
    if not cfg.is_file():
        return False
    has_weights = any(ckpt_dir.glob("*.safetensors")) or any(ckpt_dir.glob("*.bin"))
    if not has_weights:
        return False
    cur = time.time() if now is None else now
    newest_mtime = max(p.stat().st_mtime for p in ckpt_dir.iterdir() if p.is_file())
    return (cur - newest_mtime) >= min_age_sec


def discover_completed_step120_ckpts(
    study_root: Path = STUDY_ROOT,
    prefixes: tuple[str, ...] = DEFAULT_ELIGIBLE_PREFIXES,
    extra_arms: set[str] | None = None,
    now: float | None = None,
    min_age_sec: float = 90.0,
) -> list[str]:
    """Return sorted `<arm>-step120` names for completed eligible checkpoints."""
    if not study_root.is_dir():
        return []
    found: list[str] = []
    for arm_dir in sorted(study_root.iterdir()):
        if not arm_dir.is_dir():
            continue
        arm_name = arm_dir.name
        if not is_arm_eligible(arm_name, prefixes=prefixes, extra_arms=extra_arms):
            continue
        ckpts_root = arm_dir / "checkpoints"
        if not ckpts_root.is_dir():
            continue
        matches = sorted(ckpts_root.rglob("default/*globalstep119"))
        if any(
            is_checkpoint_complete(m, now=now, min_age_sec=min_age_sec) for m in matches
        ):
            found.append(f"{arm_name}-step120")
    return found


def _tau2_cell_done(out_root: Path, ckpt_name: str, user_name: str) -> bool:
    summary = out_root / "tau2" / f"{ckpt_name}__{user_name}" / "summary.json"
    if not summary.is_file():
        return False
    try:
        data = json.loads(summary.read_text())
    except Exception:
        return False
    return data.get("status") == "complete"


def _nb_user_done(
    out_root: Path, ckpt_name: str, user_name: str, max_steps: int = 200
) -> bool:
    u_dir = out_root / f"noisebench-ms{max_steps}" / ckpt_name / user_name
    if not u_dir.is_dir():
        return False
    done_files = [
        p for p in u_dir.glob("*.json") if p.is_file() and p.stat().st_size > 100
    ]
    return len(done_files) >= NB_EXPECTED_PER_USER


def missing_eval_stages(
    ckpt_name: str,
    seen_out: Path = SEEN_OUT,
    batch1_out: Path = BATCH1_OUT,
    extra3_out: Path = EXTRA3_OUT,
    glm_out: Path = GLM_OUT,
) -> list[str]:
    """Return list of incomplete `(group, user, kind)` tags for `ckpt_name`."""
    missing: list[str] = []
    checks = [
        ("seen", seen_out, SEEN_USERS),
        ("batch1", batch1_out, BATCH1_USERS),
        ("extra3", extra3_out, EXTRA3_USERS),
        ("glm47_mt512", glm_out, GLM_USERS),
    ]
    for grp, root, users in checks:
        for u in users:
            if not _tau2_cell_done(root, ckpt_name, u):
                missing.append(f"{grp}:{u}:tau2")
            if not _nb_user_done(root, ckpt_name, u):
                missing.append(f"{grp}:{u}:nb")
    return missing


def choose_target_host(
    running_gpus_by_host: dict[str, int],
    queued_jobs_by_host: dict[str, int],
    prefer_order: tuple[str, ...] = ("1745", "0111"),
) -> str:
    """Pick pinned host with >=2 free GPUs first; otherwise fewest queued jobs."""
    free_by_host = {
        h: HOST_TOTAL_GPUS[h] - running_gpus_by_host.get(h, 0) for h in prefer_order
    }
    ready = [h for h in prefer_order if free_by_host[h] >= 2]
    if ready:
        return max(
            ready, key=lambda h: (free_by_host[h], -queued_jobs_by_host.get(h, 0))
        )
    return min(
        prefer_order,
        key=lambda h: (queued_jobs_by_host.get(h, 0), -free_by_host[h]),
    )


def inspect_cluster_rjobs() -> tuple[dict[str, int], dict[str, int], list[str]]:
    """Query active/queued RJobs via brainpp SDK. Returns (running_gpus, queued_cnt, active_auto_names)."""
    from brainpp.rjob.client import RJobClient

    c = RJobClient()
    jobs = c.list_v2(
        page=1, page_size=80, self_only=False, quotagroups=["llmagent_sle_gpu"]
    )
    running_gpus = {"1745": 0, "0111": 0}
    queued_cnt = {"1745": 0, "0111": 0}
    active_auto: list[str] = []
    terminal = {"Succeeded", "Failed", "Stopped", "Cancelled", "Canceled", "Terminated"}
    for j in jobs:
        cur = j.status.current.name
        if cur in terminal:
            continue
        name = j.metadata.name
        if name.startswith("lgx-eval-auto-"):
            active_auto.append(name)
        t0 = (
            next(iter(j.spec.tasks.values()))
            if isinstance(j.spec.tasks, dict)
            else j.spec.tasks[0]
        )
        gpu = int(getattr(t0.template.resources, "gpu", 0) or 0)
        aff = getattr(t0.template, "affinity", None)
        ptags = getattr(aff, "positiveTags", None) or [] if aff else []
        tag_str = ",".join(ptags)
        host = "1745" if "1745" in tag_str else ("0111" if "0111" in tag_str else None)
        if host is None:
            continue
        if cur == "Running":
            running_gpus[host] += gpu
        else:
            queued_cnt[host] += 1
    return running_gpus, queued_cnt, active_auto


def filter_cooldown_ckpts(
    pending_ckpts: list[str],
    state_dir: Path = STATE_DIR,
    now: float | None = None,
    window_sec: float = 6 * 3600.0,
    max_attempts: int = 2,
) -> tuple[list[str], list[str]]:
    """Split pending ckpts into (allowed, throttled) based on recent submission history."""
    hist_path = state_dir / "history.json"
    cur = time.time() if now is None else now
    history: dict[str, list[float]] = {}
    if hist_path.is_file():
        try:
            raw = json.loads(hist_path.read_text())
            if isinstance(raw, dict):
                history = {
                    str(k): [float(x) for x in v if cur - float(x) <= window_sec]
                    for k, v in raw.items()
                    if isinstance(v, list)
                }
        except Exception:
            history = {}
    allowed: list[str] = []
    throttled: list[str] = []
    for ckpt in pending_ckpts:
        if len(history.get(ckpt, [])) >= max_attempts:
            throttled.append(ckpt)
        else:
            allowed.append(ckpt)
    return allowed, throttled


def record_submission_history(
    submitted_ckpts: list[str],
    state_dir: Path = STATE_DIR,
    now: float | None = None,
    window_sec: float = 24 * 3600.0,
) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    hist_path = state_dir / "history.json"
    cur = time.time() if now is None else now
    history: dict[str, list[float]] = {}
    if hist_path.is_file():
        try:
            raw = json.loads(hist_path.read_text())
            if isinstance(raw, dict):
                history = {
                    str(k): [float(x) for x in v if cur - float(x) <= window_sec]
                    for k, v in raw.items()
                    if isinstance(v, list)
                }
        except Exception:
            history = {}
    for ckpt in submitted_ckpts:
        history.setdefault(ckpt, []).append(cur)
    hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--priority", type=int, default=2)
    ap.add_argument("--min-age-sec", type=float, default=90.0)
    ap.add_argument("--max-batch-ckpts", type=int, default=4)
    ap.add_argument(
        "--extra-arm",
        action="append",
        default=[],
        help="Additional arm directory name to treat as eligible.",
    )
    ap.add_argument(
        "--force-host",
        choices=("1745", "0111"),
        default=None,
        help="Optional override pinning auto-eval to one specific host.",
    )
    args = ap.parse_args()

    ts = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    extra_arms = set(args.extra_arm)
    completed = discover_completed_step120_ckpts(
        extra_arms=extra_arms, min_age_sec=args.min_age_sec
    )
    pending: list[tuple[str, list[str]]] = []
    for ckpt in completed:
        miss = missing_eval_stages(ckpt)
        if miss:
            pending.append((ckpt, miss))

    print(
        f"[{ts}] Scanned eligible completed step120 ckpts={len(completed)}, "
        f"needing eval={len(pending)}"
    )
    for ckpt, miss in pending:
        print(f"  - {ckpt}: {len(miss)} incomplete stages (e.g. {miss[:4]})")

    if not pending:
        return

    running_gpus, queued_cnt, active_auto = inspect_cluster_rjobs()
    print(
        f"[{ts}] Cluster state: running_gpus={running_gpus}, "
        f"queued={queued_cnt}, active_auto_eval={active_auto}"
    )
    if active_auto:
        print(
            f"[{ts}] Skip submit: active auto-eval job(s) already present ({active_auto})."
        )
        return

    allowed_ckpts, throttled_ckpts = filter_cooldown_ckpts(
        [ckpt for ckpt, _ in pending]
    )
    if throttled_ckpts:
        print(
            f"[{ts}] Cooldown-throttled ckpts (>=2 attempts in 6h): {throttled_ckpts}"
        )
    if not allowed_ckpts:
        return

    batch = allowed_ckpts[: args.max_batch_ckpts]
    target_host = args.force_host or choose_target_host(running_gpus, queued_cnt)
    node_tag = HOST_TAGS[target_host]
    job_name = f"lgx-eval-auto-2gpu-{target_host}"
    ckpts_csv = ",".join(batch)
    env = os.environ.copy()
    env.update(
        {
            "JOB_NAME": job_name,
            "NODE_TAG": node_tag,
            "PRIORITY": str(args.priority),
            "EVAL_MODE": "ckpt",
            "CKPTS": ckpts_csv,
        }
    )
    script = REPO / "scripts/benchmark/eval/submit_eval_2gpu_rjob.sh"
    cmd = ["bash", str(script), "--dry-run" if args.dry_run else "--submit"]
    print(
        f"[{ts}] Triggering 2-GPU eval on {target_host} (P{args.priority}): "
        f"CKPTS={ckpts_csv}"
    )
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip())
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    if not args.dry_run:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        rec = {
            "submitted_at": ts,
            "host": target_host,
            "node_tag": node_tag,
            "priority": args.priority,
            "ckpts": batch,
            "stdout": res.stdout.strip(),
        }
        (STATE_DIR / "last_submission.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False) + "\n"
        )
        record_submission_history(batch)


if __name__ == "__main__":
    main()
