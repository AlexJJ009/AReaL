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
from examples.colbench.env import HUMAN_RESPONSE_CHAR_LIMIT, check_scoring_protocol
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


def load_completed_evidence(
    run_root: Path, global_step: int, *, require_answer_format: bool = True
) -> dict[str, Any] | None:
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
    check_scoring_protocol(rec, require_answer_format, ev_file)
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
    require_answer_format: bool = True,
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
        "require_answer_format": require_answer_format,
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


def _infer_single_user_pool_entry(ecfg: dict[str, Any]) -> dict[str, Any] | None:
    """Infer a 1-entry user_pool when a single-user run has `econfig.user_pool: []`."""
    user_llm = str(ecfg.get("user_llm") or "").strip()
    base_url = str(ecfg.get("user_llm_base_url") or "").strip()
    if not user_llm or not base_url:
        return None
    by_name = {u["name"]: dict(u) for u in DEFAULT_SEEN_EVAL_USER_POOL}
    low = user_llm.lower()
    if "27b" in low or ":23000" in base_url:
        entry = by_name["qwen38-27b"]
    elif "3.5-4b" in low or "35-4b" in low or ":23002" in base_url:
        entry = by_name["qwen35-4b"]
    elif "3-4b" in low or ":23001" in base_url:
        entry = by_name["qwen3-4b"]
    else:
        name_slug = user_llm.rsplit("/", 1)[-1].lower().replace(".", "-")
        entry = {"name": name_slug}
    entry["user_llm"] = user_llm
    entry["user_llm_base_url"] = base_url
    if ecfg.get("user_llm_api_key_env"):
        entry["user_llm_api_key_env"] = str(ecfg["user_llm_api_key_env"])
    if isinstance(ecfg.get("user_llm_args"), dict):
        entry["user_llm_args"] = dict(ecfg["user_llm_args"])
    return entry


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
        elif "user_pool" in ecfg:
            single_entry = _infer_single_user_pool_entry(ecfg)
            if single_entry is not None:
                defaults["user_pool"] = [single_entry]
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
    run_root: Path,
    *,
    best_metric: str = "eval/reward_mean",
    seen_user_names: list[str] | None = None,
    require_answer_format: bool = True,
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
                check_scoring_protocol(rec, require_answer_format, jf)
                records.append(rec)
    records.sort(key=lambda r: int(r.get("global_step", -1)))

    if seen_user_names:
        resolved_seen = list(seen_user_names)
    else:
        discovered_users: list[str] = []
        for rec in records:
            for mk in rec.get("metrics") or {}:
                m_u = re.match(r"^eval/([^/]+)/strict_pass$", mk)
                if m_u and m_u.group(1) not in discovered_users:
                    discovered_users.append(m_u.group(1))
        resolved_seen = discovered_users or [
            u["name"] for u in DEFAULT_SEEN_EVAL_USER_POOL
        ]

    best_rec: dict[str, Any] | None = None
    best_score = -1.0
    for rec in records:
        metrics_map = rec.get("metrics") or {}
        raw_val = metrics_map.get(best_metric)
        if raw_val is None:
            raw_val = metrics_map.get("eval/reward_mean", -1.0)
        score = float(raw_val)
        if best_rec is None or score >= best_score:
            best_score = score
            best_rec = rec
    latest_rec = records[-1] if records else None

    def _pack_ckpt_info(rec: dict[str, Any] | None) -> dict[str, Any] | None:
        if not rec:
            return None
        mm = rec.get("metrics") or {}
        per_u: dict[str, dict[str, float]] = {}
        for uname in resolved_seen:
            sp_v = mm.get(f"eval/{uname}/strict_pass")
            pf_v = mm.get(f"eval/{uname}/pass_frac")
            if isinstance(sp_v, int | float) or isinstance(pf_v, int | float):
                per_u[uname] = {
                    "strict_pass": float(sp_v or 0.0),
                    "pass_frac": float(pf_v or 0.0),
                }
        return {
            "step_num": rec["step_num"],
            "global_step": rec["global_step"],
            "checkpoint_name": rec["checkpoint_name"],
            "best_metric": best_metric,
            "best_metric_value": mm.get(best_metric, mm.get("eval/reward_mean")),
            "eval/reward_mean": mm.get("eval/reward_mean"),
            "eval/raw_strict_pass": mm.get("eval/raw_strict_pass"),
            "eval/format_valid": mm.get("eval/format_valid"),
            "eval/strict_pass": mm.get("eval/strict_pass"),
            "eval/pass_frac": mm.get("eval/pass_frac"),
            "per_user": per_u,
        }

    summary = {
        "run_root": str(run_root),
        "arm": run_root.name,
        "best_metric": best_metric,
        "require_answer_format": require_answer_format,
        "seen_users": resolved_seen,
        "num_evaluated_checkpoints": len(records),
        "best_checkpoint": _pack_ckpt_info(best_rec),
        "latest_checkpoint": _pack_ckpt_info(latest_rec),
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

    seen_label = f"Seen-{len(resolved_seen)}"
    lines = [
        f"# ColBench Online {seen_label} Checkpoint Curve: `{run_root.name}`",
        "",
        f"- Seen users: `{', '.join(resolved_seen)}` (selection metric: `{best_metric}`)",
        f"- Explicit submission required: {require_answer_format}",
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
    u_hdr = " | ".join(f"`{u}` strict" for u in resolved_seen)
    u_sep = " | ".join("---:" for _ in resolved_seen)
    lines.extend(
        [
            "",
            f"| Step | Checkpoint | {seen_label} `strict_pass` | {seen_label} `pass_frac` | {u_hdr} | Tags |",
            f"| ---: | :--- | ---: | ---: | {u_sep} | :--- |",
        ]
    )
    for r in records:
        m = r.get("metrics") or {}
        tags = []
        if best_rec and r["global_step"] == best_rec["global_step"]:
            tags.append("BEST")
        if latest_rec and r["global_step"] == latest_rec["global_step"]:
            tags.append("LATEST")
        u_vals = " | ".join(
            f"{m.get(f'eval/{u}/strict_pass', 0.0):.4f}" for u in resolved_seen
        )
        lines.append(
            f"| {r['step_num']} | `{r['checkpoint_name']}` "
            f"| {m.get('eval/strict_pass', 0.0):.4f} "
            f"| {m.get('eval/pass_frac', 0.0):.4f} "
            f"| {u_vals} "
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
    seen_users_override: list[str] | None = None,
    best_metric: str = "eval/reward_mean",
    sweeper_script: Path | None = None,
    finalize_staging: bool = False,
    prune_non_best_latest: bool = False,
    prune_recover: bool = False,
    require_answer_format: bool = True,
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
    raw_pool = list(settings["user_pool"])
    if seen_users_override:
        by_name = {u["name"]: dict(u) for u in DEFAULT_SEEN_EVAL_USER_POOL}
        for u in raw_pool:
            if isinstance(u, dict) and u.get("name"):
                by_name[str(u["name"])] = dict(u)
        missing_u = [u for u in seen_users_override if u not in by_name]
        if missing_u:
            raise ValueError(
                f"Unknown --seen-users {missing_u}; available: {sorted(by_name)}"
            )
        raw_pool = [by_name[u] for u in seen_users_override]
    eval_users: list[UserPoolEntry] = normalize_user_pool(raw_pool)
    seen_user_names = [u.name for u in eval_users]
    (run_root / "evidence" / "online-eval").mkdir(parents=True, exist_ok=True)

    url_pool: queue.Queue[str] = queue.Queue()
    for u in policy_urls:
        url_pool.put(u.rstrip("/"))

    in_progress: set[int] = set()
    lock = threading.Lock()

    def _completed(step: int) -> bool:
        return (
            load_completed_evidence(
                run_root, step, require_answer_format=require_answer_format
            )
            is not None
        )

    def _eval_worker(meta: dict[str, Any]) -> dict[str, Any] | None:
        gs = int(meta["global_step"])
        if _completed(gs):
            return None
        purl = url_pool.get()
        try:
            if _completed(gs):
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
                require_answer_format=require_answer_format,
            )
            write_evidence_atomic(
                run_root,
                meta=meta,
                metrics=res["metrics"],
                num_critic_only_steps=int(settings["num_critic_only_steps"]),
                require_answer_format=require_answer_format,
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
                if busy or _completed(gs):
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
                final_ready = has_final and (_completed(wait_final_globalstep))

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

    summary = write_curve_summary(
        run_root,
        best_metric=best_metric,
        seen_user_names=seen_user_names,
        require_answer_format=require_answer_format,
    )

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
        "--seen-users",
        default=None,
        help="Optional comma-separated Seen user names override (e.g. `qwen38-27b` for 1-user runs).",
    )
    parser.add_argument(
        "--best-metric",
        default="eval/reward_mean",
        help="Seen-user metric used to pick best checkpoint (default: eval/reward_mean).",
    )
    parser.add_argument("--finalize-staging", action="store_true")
    parser.add_argument(
        "--prune-non-best-latest",
        action="store_true",
        help="Delete all step checkpoints except 3-Seen-user best and latest before finalizing Drive backup.",
    )
    parser.add_argument("--prune-recover", action="store_true")
    parser.add_argument(
        "--require-answer-format",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require explicit 'I WANT TO ANSWER:' tag in offline Seen eval (0.0 if missing).",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    sweeper = repo_root / "scripts" / "ailab" / "checkpoint_stage_sweeper.sh"
    urls = [u.strip() for u in args.policy_urls.split(",") if u.strip()]

    seen_override = (
        [u.strip() for u in args.seen_users.split(",") if u.strip()]
        if args.seen_users
        else None
    )

    summary = evaluate_all_checkpoints(
        run_root=Path(args.run_root).resolve(),
        policy_urls=urls,
        policy_model_name=args.policy_model_name,
        per_gpu_concurrency=args.per_gpu_concurrency,
        wait_final_globalstep=args.wait_final_globalstep,
        poll_interval_sec=args.poll_interval_sec,
        test_file_override=args.test_file,
        num_eval_tasks_override=args.num_eval_tasks,
        seen_users_override=seen_override,
        best_metric=args.best_metric,
        sweeper_script=sweeper,
        finalize_staging=args.finalize_staging,
        prune_non_best_latest=args.prune_non_best_latest,
        prune_recover=args.prune_recover,
        require_answer_format=args.require_answer_format,
    )
    print(
        f"[4GPU-CkptEval] Completed {summary['num_evaluated_checkpoints']} checkpoints "
        f"for {summary['arm']}. Best={summary['best_checkpoint']} Latest={summary['latest_checkpoint']}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
