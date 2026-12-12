#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parallel multi-GPU ColBench-Backend checkpoint-curve evaluator.

Evaluates every saved Actor checkpoint (`epoch*globalstep*`) of a ColBench PPO
training run across all 3 Seen Qwen user simulators (`GPU 0`) using multiple
full-GPU Policy SGLang servers (`GPUs 1..3`, e.g. `:30091,:30092,:30093`) via
``POST /update_weights_from_disk`` hot-reload.

Writes standard ``<run_root>/evidence/online-eval/globalstepXXXXX.json`` records
compatible with ``checkpoint_stage_sweeper.sh`` and ``ppo_gdrive_stage_daemon.sh``,
plus ``<run_root>/eval_curve_summary.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from examples.colbench.async_eval import (
    DEFAULT_SEEN_EVAL_USER_POOL,
    evaluate_seen_users_on_dedicated_server,
)
from examples.colbench.config import ColBenchEnvConfig
from examples.colbench.env import HUMAN_RESPONSE_CHAR_LIMIT
from examples.colbench.train import load_colbench_jsonl
from examples.tau2.user_memory import UserPoolEntry, normalize_user_pool

STEP_RE = re.compile(r"^epoch(\d+)epochstep(\d+)globalstep(\d+)$")


def parse_ckpt_dirname(name: str) -> tuple[int, int, int] | None:
    m = STEP_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def is_ckpt_complete(ckpt_dir: Path) -> bool:
    if not ckpt_dir.is_dir():
        return False
    if not (ckpt_dir / "config.json").is_file():
        return False
    return (
        any(
            p.is_file() and p.stat().st_size > 0 for p in ckpt_dir.glob("*.safetensors")
        )
        or (ckpt_dir / "model.safetensors.index.json").is_file()
    )


def discover_actor_checkpoints(run_root: Path) -> list[dict[str, Any]]:
    ckpt_root = run_root / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    found: dict[int, dict[str, Any]] = {}
    for default_dir in sorted(ckpt_root.rglob("default")):
        if not default_dir.is_dir():
            continue
        critic_parent = default_dir.parent / "critic"
        for child in default_dir.iterdir():
            parsed = parse_ckpt_dirname(child.name)
            if parsed is None or not is_ckpt_complete(child):
                continue
            epoch, epoch_step, global_step = parsed
            critic_dir = critic_parent / child.name
            found[global_step] = {
                "checkpoint_name": child.name,
                "checkpoint_path": str(child.resolve()),
                "critic_checkpoint_path": (
                    str(critic_dir.resolve()) if critic_dir.is_dir() else None
                ),
                "epoch": epoch,
                "epoch_step": epoch_step,
                "global_step": global_step,
                "step_num": global_step + 1,
            }
    return [found[k] for k in sorted(found)]


def load_completed_evidence(run_root: Path, global_step: int) -> dict[str, Any] | None:
    ev_file = (
        run_root / "evidence" / "online-eval" / f"globalstep{global_step:05d}.json"
    )
    if not ev_file.is_file():
        return None
    try:
        rec = json.loads(ev_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if rec.get("status") != "completed" or not rec.get("online_eval_ran"):
        return None
    metrics = rec.get("metrics") or {}
    val = metrics.get("eval/reward_mean")
    if not isinstance(val, int | float) or isinstance(val, bool):
        return None
    return rec


def write_evidence_atomic(
    run_root: Path,
    *,
    meta: dict[str, Any],
    metrics: dict[str, float],
    num_critic_only_steps: int = 0,
) -> Path:
    ev_dir = run_root / "evidence" / "online-eval"
    ev_dir.mkdir(parents=True, exist_ok=True)
    gs = int(meta["global_step"])
    existing_train: dict[str, float] = {}
    target = ev_dir / f"globalstep{gs:05d}.json"
    if target.is_file():
        try:
            old = json.loads(target.read_text(encoding="utf-8"))
            for k, v in (old.get("metrics") or {}).items():
                if k.startswith("train/") and isinstance(v, int | float):
                    existing_train[k] = float(v)
        except Exception:
            pass

    merged_metrics = {**existing_train, **metrics}
    policy_version = max(0, gs + 1 - int(num_critic_only_steps))
    payload = {
        "status": "completed",
        "global_step": gs,
        "step_num": int(gs + 1),
        "version": int(policy_version),
        "epoch": int(meta["epoch"]),
        "epoch_step": int(meta["epoch_step"]),
        "online_eval_enabled": True,
        "online_eval_ran": True,
        "checkpoint_name": str(meta["checkpoint_name"]),
        "checkpoint_path": str(meta["checkpoint_path"]),
        "critic_checkpoint_path": meta["critic_checkpoint_path"],
        "metrics": merged_metrics,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    tmp = ev_dir / f".globalstep{gs:05d}.json.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def resolve_run_eval_settings(run_root: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "test_file": ColBenchEnvConfig().test_file,
        "num_eval_tasks": 1000,
        "reward_mode": "pass_frac",
        "prompt_format": "chat",
        "max_steps": 10,
        "max_completion_tokens": 1024,
        "temperature": 0.0,
        "human_response_char_limit": HUMAN_RESPONSE_CHAR_LIMIT,
        "unit_test_timeout": 5.0,
        "request_timeout": 120.0,
        "num_critic_only_steps": 0,
        "user_pool": list(DEFAULT_SEEN_EVAL_USER_POOL),
    }
    cfg_candidates = (
        sorted((run_root / "logs").rglob("config.yaml"))
        if (run_root / "logs").is_dir()
        else []
    )
    if not cfg_candidates:
        return defaults
    try:
        cfg = OmegaConf.to_container(OmegaConf.load(cfg_candidates[-1]), resolve=True)
    except Exception:
        return defaults
    if not isinstance(cfg, dict):
        return defaults
    ecfg = cfg.get("econfig") or {}
    egcfg = cfg.get("eval_gconfig") or cfg.get("gconfig") or {}
    if isinstance(ecfg, dict):
        for k in (
            "test_file",
            "num_eval_tasks",
            "reward_mode",
            "prompt_format",
            "max_steps",
            "human_response_char_limit",
            "unit_test_timeout",
        ):
            if ecfg.get(k) is not None:
                defaults[k] = ecfg[k]
        if ecfg.get("user_llm_request_timeout") is not None:
            defaults["request_timeout"] = float(ecfg["user_llm_request_timeout"])
        if ecfg.get("user_pool"):
            defaults["user_pool"] = list(ecfg["user_pool"])
    if isinstance(egcfg, dict):
        if egcfg.get("max_new_tokens") is not None:
            defaults["max_completion_tokens"] = int(egcfg["max_new_tokens"])
        if egcfg.get("temperature") is not None:
            defaults["temperature"] = float(egcfg["temperature"])
    if cfg.get("num_critic_only_steps") is not None:
        defaults["num_critic_only_steps"] = int(cfg["num_critic_only_steps"])
    if cfg.get("async_eval_user_pool"):
        defaults["user_pool"] = list(cfg["async_eval_user_pool"])
    return defaults


def write_curve_summary(
    run_root: Path, *, best_metric: str = "eval/reward_mean"
) -> dict[str, Any]:
    ev_dir = run_root / "evidence" / "online-eval"
    records: list[dict[str, Any]] = []
    if ev_dir.is_dir():
        for jf in sorted(ev_dir.glob("globalstep*.json")):
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("status") == "completed" and rec.get("online_eval_ran"):
                records.append(rec)
    records.sort(key=lambda r: int(r.get("global_step", -1)))

    best_rec: dict[str, Any] | None = None
    best_score = -1.0
    for rec in records:
        score = float((rec.get("metrics") or {}).get(best_metric, -1.0))
        if best_rec is None or score >= best_score:
            best_score = score
            best_rec = rec
    latest_rec = records[-1] if records else None

    summary = {
        "run_root": str(run_root),
        "arm": run_root.name,
        "num_evaluated_checkpoints": len(records),
        "best_checkpoint": (
            {
                "step_num": best_rec["step_num"],
                "global_step": best_rec["global_step"],
                "checkpoint_name": best_rec["checkpoint_name"],
                "eval/reward_mean": (best_rec.get("metrics") or {}).get(
                    "eval/reward_mean"
                ),
                "eval/strict_pass": (best_rec.get("metrics") or {}).get(
                    "eval/strict_pass"
                ),
                "eval/pass_frac": (best_rec.get("metrics") or {}).get("eval/pass_frac"),
            }
            if best_rec
            else None
        ),
        "latest_checkpoint": (
            {
                "step_num": latest_rec["step_num"],
                "global_step": latest_rec["global_step"],
                "checkpoint_name": latest_rec["checkpoint_name"],
                "eval/reward_mean": (latest_rec.get("metrics") or {}).get(
                    "eval/reward_mean"
                ),
                "eval/strict_pass": (latest_rec.get("metrics") or {}).get(
                    "eval/strict_pass"
                ),
                "eval/pass_frac": (latest_rec.get("metrics") or {}).get(
                    "eval/pass_frac"
                ),
            }
            if latest_rec
            else None
        ),
        "curve": [
            {
                "step_num": r["step_num"],
                "global_step": r["global_step"],
                "checkpoint_name": r["checkpoint_name"],
                "metrics": r.get("metrics") or {},
            }
            for r in records
        ],
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    (run_root / "eval_curve_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        f"# ColBench Online Seen-3 Checkpoint Curve: `{run_root.name}`",
        "",
        f"- Evaluated checkpoints: **{len(records)}**",
    ]
    if best_rec:
        bm = best_rec.get("metrics") or {}
        lines.append(
            f"- **Best checkpoint**: Step `{best_rec['step_num']}` (`{best_rec['checkpoint_name']}`) "
            f"— `strict_pass={bm.get('eval/strict_pass', 0.0):.4f}`, `pass_frac={bm.get('eval/pass_frac', 0.0):.4f}`"
        )
    if latest_rec:
        lm = latest_rec.get("metrics") or {}
        lines.append(
            f"- **Latest checkpoint**: Step `{latest_rec['step_num']}` (`{latest_rec['checkpoint_name']}`) "
            f"— `strict_pass={lm.get('eval/strict_pass', 0.0):.4f}`, `pass_frac={lm.get('eval/pass_frac', 0.0):.4f}`"
        )
    lines.extend(
        [
            "",
            "| Step | Checkpoint | Macro `strict_pass` | Macro `pass_frac` | `qwen3-4b` strict | `qwen35-4b` strict | `qwen38-27b` strict | Tags |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in records:
        m = r.get("metrics") or {}
        tags = []
        if best_rec and r["global_step"] == best_rec["global_step"]:
            tags.append("BEST")
        if latest_rec and r["global_step"] == latest_rec["global_step"]:
            tags.append("LATEST")
        lines.append(
            f"| {r['step_num']} | `{r['checkpoint_name']}` "
            f"| {m.get('eval/strict_pass', 0.0):.4f} "
            f"| {m.get('eval/pass_frac', 0.0):.4f} "
            f"| {m.get('eval/qwen3-4b/strict_pass', 0.0):.4f} "
            f"| {m.get('eval/qwen35-4b/strict_pass', 0.0):.4f} "
            f"| {m.get('eval/qwen38-27b/strict_pass', 0.0):.4f} "
            f"| {', '.join(tags)} |"
        )
    (run_root / "eval_curve_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return summary


def prune_non_best_latest_checkpoints(
    run_root: Path, summary: dict[str, Any]
) -> list[str]:
    """Delete all step checkpoints except 3-Seen-user macro best and latest (both Actor & Critic)."""
    keep_names: set[str] = set()
    for key in ("best_checkpoint", "latest_checkpoint"):
        item = summary.get(key)
        if isinstance(item, dict) and item.get("checkpoint_name"):
            keep_names.add(str(item["checkpoint_name"]))
    if not keep_names:
        return []
    ckpt_root = run_root / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    removed: list[str] = []
    for engine_dir in sorted(ckpt_root.rglob("*")):
        if not engine_dir.is_dir() or engine_dir.name not in ("default", "critic"):
            continue
        for child in sorted(engine_dir.iterdir()):
            if not child.is_dir() or parse_ckpt_dirname(child.name) is None:
                continue
            if child.name in keep_names:
                continue
            shutil.rmtree(child, ignore_errors=True)
            removed.append(f"{engine_dir.name}/{child.name}")
            print(
                f"[4GPU-CkptEval] Pruned non-best/latest checkpoint: {child}",
                flush=True,
            )
    return removed


def evaluate_all_checkpoints(
    *,
    run_root: Path,
    policy_urls: list[str],
    policy_model_name: str = "colbench-eval-policy",
    per_gpu_concurrency: int = 48,
    wait_final_globalstep: int | None = None,
    poll_interval_sec: float = 15.0,
    test_file_override: str | None = None,
    num_eval_tasks_override: int | None = None,
    best_metric: str = "eval/reward_mean",
    sweeper_script: Path | None = None,
    finalize_staging: bool = False,
    prune_non_best_latest: bool = False,
    prune_recover: bool = False,
) -> dict[str, Any]:
    if not policy_urls:
        raise ValueError("policy_urls must contain at least one SGLang server URL")

    settings = resolve_run_eval_settings(run_root)
    test_file = test_file_override or str(settings["test_file"])
    num_eval_tasks = int(num_eval_tasks_override or settings["num_eval_tasks"])
    tasks, _ = load_colbench_jsonl(
        test_file,
        limit=num_eval_tasks,
        split_name="test",
        allow_placeholder=False,
    )
    eval_users: list[UserPoolEntry] = normalize_user_pool(settings["user_pool"])
    (run_root / "evidence" / "online-eval").mkdir(parents=True, exist_ok=True)

    url_pool: queue.Queue[str] = queue.Queue()
    for u in policy_urls:
        url_pool.put(u.rstrip("/"))

    in_progress: set[int] = set()
    lock = threading.Lock()

    def _eval_worker(meta: dict[str, Any]) -> dict[str, Any] | None:
        gs = int(meta["global_step"])
        if load_completed_evidence(run_root, gs) is not None:
            return None
        purl = url_pool.get()
        try:
            if load_completed_evidence(run_root, gs) is not None:
                return None
            print(
                f"[4GPU-CkptEval] START step={meta['step_num']} ({meta['checkpoint_name']}) on {purl}",
                flush=True,
            )
            res = evaluate_seen_users_on_dedicated_server(
                checkpoint_path=meta["checkpoint_path"],
                policy_base_url=purl,
                policy_model_name=policy_model_name,
                tasks=tasks,
                eval_users=eval_users,
                reward_mode=str(settings["reward_mode"]),
                prompt_format=str(settings["prompt_format"]),
                max_steps=int(settings["max_steps"]),
                max_completion_tokens=int(settings["max_completion_tokens"]),
                temperature=float(settings["temperature"]),
                concurrency=int(per_gpu_concurrency),
                human_char_limit=int(settings["human_response_char_limit"]),
                unit_test_timeout=float(settings["unit_test_timeout"]),
                request_timeout=float(settings["request_timeout"]),
            )
            write_evidence_atomic(
                run_root,
                meta=meta,
                metrics=res["metrics"],
                num_critic_only_steps=int(settings["num_critic_only_steps"]),
            )
            print(
                f"[4GPU-CkptEval] DONE  step={meta['step_num']} ({meta['checkpoint_name']}) on {purl} "
                f"in {res['wall_sec']:.1f}s | strict_pass={res['metrics']['eval/strict_pass']:.4f} "
                f"pass_frac={res['metrics']['eval/pass_frac']:.4f}",
                flush=True,
            )
            return res
        finally:
            url_pool.put(purl)
            with lock:
                in_progress.discard(gs)

    with ThreadPoolExecutor(max_workers=len(policy_urls)) as executor:
        active_futures = []
        while True:
            # Reap finished futures and surface any exception promptly.
            still_running = []
            for fut in active_futures:
                if fut.done():
                    fut.result()
                else:
                    still_running.append(fut)
            active_futures = still_running

            ckpts = discover_actor_checkpoints(run_root)
            # Evaluate newest -> oldest to avoid overlapping an ascending online eval if still alive.
            pending_metas: list[dict[str, Any]] = []
            for meta in reversed(ckpts):
                gs = int(meta["global_step"])
                with lock:
                    busy = gs in in_progress
                if busy or load_completed_evidence(run_root, gs) is not None:
                    continue
                pending_metas.append(meta)

            for meta in pending_metas:
                gs = int(meta["global_step"])
                with lock:
                    in_progress.add(gs)
                active_futures.append(executor.submit(_eval_worker, meta))

            final_ready = True
            if wait_final_globalstep is not None:
                has_final = any(
                    int(m["global_step"]) >= wait_final_globalstep for m in ckpts
                )
                final_ready = has_final and (
                    load_completed_evidence(run_root, wait_final_globalstep) is not None
                )

            if not active_futures and not pending_metas and final_ready:
                break

            if active_futures:
                try:
                    for fut in as_completed(active_futures, timeout=poll_interval_sec):
                        fut.result()
                        break
                except TimeoutError:
                    pass
            else:
                print(
                    f"[4GPU-CkptEval] Waiting for globalstep{wait_final_globalstep} under {run_root}...",
                    flush=True,
                )
                time.sleep(poll_interval_sec)

    summary = write_curve_summary(run_root, best_metric=best_metric)

    if prune_non_best_latest:
        prune_non_best_latest_checkpoints(run_root, summary)

    if finalize_staging and sweeper_script and sweeper_script.is_file():
        ppo_runs_root = run_root.parent.parent
        env = {
            **os.environ,
            "PPO_RUNS_ROOT": str(ppo_runs_root),
            "STAGING_ROOT": str(ppo_runs_root / "_gdrive_staging"),
            "CHECKPOINT_KEEP": os.environ.get("CHECKPOINT_KEEP", "2"),
            "CHECKPOINT_KEEP_MODE": "best_latest",
            "BEST_METRIC": best_metric,
            "REQUIRE_EVAL_EVIDENCE": "1",
        }
        subprocess.run(
            ["bash", str(sweeper_script), "finalize", str(run_root)],
            env=env,
            check=True,
        )

    if prune_recover and (run_root / "checkpoints").is_dir():
        for rdir in list((run_root / "checkpoints").rglob("recover_checkpoint")):
            if rdir.is_dir():
                shutil.rmtree(rdir, ignore_errors=True)
                print(f"[4GPU-CkptEval] Removed recover_checkpoint: {rdir}", flush=True)

    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root", required=True, help="ColBench arm run_root directory."
    )
    parser.add_argument(
        "--policy-urls",
        default="http://127.0.0.1:30091,http://127.0.0.1:30092,http://127.0.0.1:30093",
        help="Comma-separated dedicated policy SGLang base URLs.",
    )
    parser.add_argument("--policy-model-name", default="colbench-eval-policy")
    parser.add_argument("--per-gpu-concurrency", type=int, default=48)
    parser.add_argument(
        "--wait-final-globalstep",
        type=int,
        default=None,
        help="Wait until this globalstep (e.g. 159 for 160 steps) is saved and evaluated.",
    )
    parser.add_argument("--poll-interval-sec", type=float, default=15.0)
    parser.add_argument("--test-file", default=None)
    parser.add_argument("--num-eval-tasks", type=int, default=None)
    parser.add_argument(
        "--best-metric",
        default="eval/reward_mean",
        help="3-Seen-user macro metric used to pick best checkpoint (default: eval/reward_mean).",
    )
    parser.add_argument("--finalize-staging", action="store_true")
    parser.add_argument(
        "--prune-non-best-latest",
        action="store_true",
        help="Delete all step checkpoints except 3-Seen-user best and latest before finalizing Drive backup.",
    )
    parser.add_argument("--prune-recover", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    sweeper = repo_root / "scripts" / "ailab" / "checkpoint_stage_sweeper.sh"
    urls = [u.strip() for u in args.policy_urls.split(",") if u.strip()]

    summary = evaluate_all_checkpoints(
        run_root=Path(args.run_root).resolve(),
        policy_urls=urls,
        policy_model_name=args.policy_model_name,
        per_gpu_concurrency=args.per_gpu_concurrency,
        wait_final_globalstep=args.wait_final_globalstep,
        poll_interval_sec=args.poll_interval_sec,
        test_file_override=args.test_file,
        num_eval_tasks_override=args.num_eval_tasks,
        best_metric=args.best_metric,
        sweeper_script=sweeper,
        finalize_staging=args.finalize_staging,
        prune_non_best_latest=args.prune_non_best_latest,
        prune_recover=args.prune_recover,
    )
    print(
        f"[4GPU-CkptEval] Completed {summary['num_evaluated_checkpoints']} checkpoints "
        f"for {summary['arm']}. Best={summary['best_checkpoint']} Latest={summary['latest_checkpoint']}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
