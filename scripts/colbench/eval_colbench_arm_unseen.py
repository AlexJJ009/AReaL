#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage-2 ColBench-Backend evaluator: evaluate Seen-3 `best` + `latest` checkpoints on Unseen users.

Designed to run immediately after Stage-1 (`eval_colbench_arm_ckpts_4gpu.py`) on the
same 4-GPU pod (or standalone on 2-4 GPUs):
  - Reads `<run_root>/eval_curve_summary.json` to select `best_checkpoint` and
    `latest_checkpoint` (strictly chosen by Stage-1 Seen-3 macro metric; never uses
    Unseen scores for checkpoint selection).
  - Deduplicates `best` and `latest` (if identical, evaluates once and tags both).
  - Boots each Unseen user sequentially on `--user-gpu` (full dedicated H200) and
    evaluates `[best, latest]` concurrently across `--policy-urls` (1-2 full-GPU
    Policy SGLang servers hot-reloaded via `/update_weights_from_disk`).
  - Writes per-episode resumable JSONLs under `<run_root>/evidence/unseen-eval/` and
    writes `<run_root>/unseen_eval_summary.{json,md}`.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EVAL_BENCH_DIR = REPO_ROOT / "scripts" / "benchmark" / "eval"
if str(EVAL_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_BENCH_DIR))

from examples.colbench.async_eval import update_sglang_weights_from_disk  # noqa: E402
from examples.colbench.env import check_scoring_protocol  # noqa: E402
from examples.colbench.train import load_colbench_jsonl  # noqa: E402
from scripts.colbench.eval_colbench_arm_ckpts_4gpu import (  # noqa: E402
    discover_actor_checkpoints,
    resolve_run_eval_settings,
)

DEFAULT_UNSEEN_POOL = "unseen4"


def plan_unseen_user_gpu_slots(
    user_order: tuple[str, ...],
    user_gpus: list[int],
) -> dict[int, list[tuple[str, float, int]]]:
    """Assign Unseen users onto >=3 dedicated H200 GPUs for parallel saturation."""
    if not user_gpus:
        raise ValueError("user_gpus must be non-empty")
    if len(user_gpus) < 3:
        return {}
    g0, g1, g2 = user_gpus[0], user_gpus[1], user_gpus[2]
    slots: dict[int, list[tuple[str, float, int]]] = {g0: [], g1: [], g2: []}
    explicit: dict[str, tuple[int, float, int]] = {
        "glm-4.7-flash": (g0, 0.82, 64),
        "gemma-4-12b": (g1, 0.46, 96),
        "glm-4.6v-flash": (g1, 0.36, 96),
        "gemma-4-e4b": (g2, 0.45, 96),
        "ministral-3-3b": (g2, 0.35, 96),
    }
    for uname in user_order:
        if uname in explicit:
            g, mem, bs = explicit[uname]
            slots[g].append((uname, mem, bs))
    for g, items in list(slots.items()):
        if len(items) == 1:
            uname, _, bs = items[0]
            slots[g] = [(uname, 0.82, max(bs, 64))]
    return {g: items for g, items in slots.items() if items}


def plan_unseen_user_gpu_waves(
    user_order: tuple[str, ...],
    user_gpus: list[int],
) -> list[dict[int, list[tuple[str, float, int]]]]:
    """Plan parallel Unseen-user boot waves across 2 or >=3 dedicated H200 GPUs.

    - >=3 user GPUs (4-GPU eval: 3 User + 1 Policy): 1 wave, all 5 Unseen users
      co-resident simultaneously (`glm-4.7` solo, `gemma-12b + glm-4.6v`, `gemma-e4b + ministral`).
    - 2 user GPUs (3-GPU eval: 2 User + 1 Policy): 2 waves (`glm-4.7` + `gemma-12b + glm-4.6v`,
      then `gemma-e4b` solo + `ministral` solo) — 2.5x faster than 5 serial waves with zero KV crunch.
    - 1 user GPU (2-GPU eval: 1 User + 1 Policy): returns [] to use the 1-GPU serial path.
    """
    if not user_gpus:
        raise ValueError("user_gpus must be non-empty")
    known_5 = {
        "glm-4.7-flash",
        "gemma-4-12b",
        "glm-4.6v-flash",
        "gemma-4-e4b",
        "ministral-3-3b",
    }
    extra_users = [u for u in user_order if u not in known_5]
    if len(user_gpus) >= 3:
        waves_3g: list[dict[int, list[tuple[str, float, int]]]] = []
        slot = plan_unseen_user_gpu_slots(user_order, user_gpus)
        if slot:
            waves_3g.append(slot)
        for start in range(0, len(extra_users), 3):
            chunk = extra_users[start : start + 3]
            waves_3g.append(
                {user_gpus[idx]: [(u, 0.82, 128)] for idx, u in enumerate(chunk)}
            )
        return waves_3g
    if len(user_gpus) < 2:
        return []

    g0, g1 = user_gpus[0], user_gpus[1]
    wave1_map: dict[str, tuple[int, float, int]] = {
        "glm-4.7-flash": (g0, 0.82, 64),
        "gemma-4-12b": (g1, 0.46, 96),
        "glm-4.6v-flash": (g1, 0.36, 96),
    }
    wave2_map: dict[str, tuple[int, float, int]] = {
        "gemma-4-e4b": (g0, 0.82, 128),
        "ministral-3-3b": (g1, 0.82, 128),
    }
    w1: dict[int, list[tuple[str, float, int]]] = {g0: [], g1: []}
    w2: dict[int, list[tuple[str, float, int]]] = {g0: [], g1: []}
    for uname in user_order:
        if uname in wave1_map:
            g, mem, bs = wave1_map[uname]
            w1[g].append((uname, mem, bs))
        elif uname in wave2_map:
            g, mem, bs = wave2_map[uname]
            w2[g].append((uname, mem, bs))

    waves: list[dict[int, list[tuple[str, float, int]]]] = []
    for raw in (w1, w2):
        cleaned: dict[int, list[tuple[str, float, int]]] = {}
        for g, items in raw.items():
            if not items:
                continue
            if len(items) == 1:
                u, _, bs = items[0]
                cleaned[g] = [(u, 0.82, max(bs, 64))]
            else:
                cleaned[g] = items
        if cleaned:
            waves.append(cleaned)
    for start in range(0, len(extra_users), 2):
        chunk = extra_users[start : start + 2]
        waves.append({user_gpus[idx]: [(u, 0.82, 128)] for idx, u in enumerate(chunk)})
    return waves


def select_best_and_latest_targets(
    run_root: Path, *, require_answer_format: bool = True
) -> list[dict[str, Any]]:
    """Resolve deduplicated `best` and `latest` Actor checkpoints from Stage-1 summary."""
    summary_path = run_root / "eval_curve_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Stage-1 summary not found: {summary_path}. Run Seen-3 eval first."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    check_scoring_protocol(summary, require_answer_format, summary_path)
    by_name = {c["checkpoint_name"]: c for c in discover_actor_checkpoints(run_root)}

    targets: list[dict[str, Any]] = []
    seen_idx: dict[str, int] = {}
    for key, tag in (("best_checkpoint", "BEST"), ("latest_checkpoint", "LATEST")):
        item = summary.get(key)
        if not isinstance(item, dict) or not item.get("checkpoint_name"):
            continue
        cname = str(item["checkpoint_name"])
        if cname in seen_idx:
            targets[seen_idx[cname]]["tags"].append(tag)
            continue
        meta = by_name.get(cname)
        if meta is None:
            raise FileNotFoundError(
                f"Selected {tag} checkpoint {cname!r} not found under {run_root / 'checkpoints'}"
            )
        seen_idx[cname] = len(targets)
        targets.append(
            {
                "checkpoint_name": cname,
                "checkpoint_path": str(meta["checkpoint_path"]),
                "global_step": int(meta["global_step"]),
                "step_num": int(meta["step_num"]),
                "tags": [tag],
                "seen3_metrics": {
                    "eval/reward_mean": item.get("eval/reward_mean"),
                    "eval/strict_pass": item.get("eval/strict_pass"),
                    "eval/pass_frac": item.get("eval/pass_frac"),
                },
                "seen_users": list(summary.get("seen_users") or []),
                "seen_per_user": dict(item.get("per_user") or {}),
            }
        )
    if not targets:
        raise ValueError(
            f"No best_checkpoint or latest_checkpoint found in {summary_path}"
        )
    return targets


def _load_done_task_ids(
    jsonl_path: Path, *, require_answer_format: bool = True
) -> set[int]:
    done: set[int] = set()
    if not jsonl_path.is_file():
        return done
    for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
            task_idx = int(row["task_idx"])
        except (ValueError, KeyError, TypeError):
            continue
        check_scoring_protocol(row, require_answer_format, jsonl_path)
        done.add(task_idx)
    return done


def write_unseen_summary(
    run_root: Path,
    *,
    targets: list[dict[str, Any]],
    user_order: tuple[str, ...],
    num_tasks: int,
    user_pool: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate per-checkpoint, per-user JSONLs into `unseen_eval_summary.{json,md}`."""
    import eval_colbench_backend as cb  # noqa: PLC0415

    out_dir = run_root / "evidence" / "unseen-eval"
    require_answer_format = settings.get("require_answer_format", True)
    results_by_ckpt: list[dict[str, Any]] = []
    all_complete = True

    for tgt in targets:
        cname = tgt["checkpoint_name"]
        per_user: dict[str, dict[str, float]] = {}
        for u in user_order:
            jp = out_dir / f"{cname}__{u}.jsonl"
            recs = []
            if jp.is_file():
                for ln in jp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.strip():
                        try:
                            recs.append(json.loads(ln))
                        except Exception:
                            continue
            for row in recs:
                check_scoring_protocol(row, require_answer_format, jp)
            st = cb.summarize_records(recs)
            if not st or int(st.get("n", 0)) < num_tasks:
                all_complete = False
            per_user[u] = st

        valid_users = [
            u for u in user_order if int(per_user[u].get("n", 0)) >= num_tasks
        ]
        macro = {}
        if valid_users:
            for metric_k in (
                "strict_pass",
                "pass_frac",
                "avg_steps",
                "asst_tok_mean",
                "hit_max_steps_pct",
                "format_valid_pct",
                "raw_strict_pass",
                "raw_pass_frac",
            ):
                macro[metric_k] = sum(per_user[u][metric_k] for u in valid_users) / len(
                    valid_users
                )
        results_by_ckpt.append(
            {
                "checkpoint_name": cname,
                "step_num": tgt["step_num"],
                "global_step": tgt["global_step"],
                "tags": list(tgt["tags"]),
                "seen3_metrics": tgt.get("seen3_metrics") or {},
                "seen_users": tgt.get("seen_users") or [],
                "seen_per_user": tgt.get("seen_per_user") or {},
                "completed_users": len(valid_users),
                "total_users": len(user_order),
                "unseen_macro": macro,
                "per_user": per_user,
            }
        )
        # Attach comparable Qwen-3 / Cross-Family Unseen-5 / All-8 slices when available
        combined_u: dict[str, dict[str, float]] = {}
        for su, sm in (tgt.get("seen_per_user") or {}).items():
            if isinstance(sm, dict) and "strict_pass" in sm and "pass_frac" in sm:
                combined_u[su] = {
                    "strict_pass": float(sm["strict_pass"]),
                    "pass_frac": float(sm["pass_frac"]),
                }
        for uu in valid_users:
            combined_u[uu] = {
                "strict_pass": float(per_user[uu]["strict_pass"]),
                "pass_frac": float(per_user[uu]["pass_frac"]),
            }
        qwen3_names = ("qwen3-4b", "qwen35-4b", "qwen38-27b")
        cf4_names = tuple(cb.UNSEEN4_USER_ORDER)
        all7_names = (*qwen3_names, *cf4_names)
        cf5_names = tuple(cb.UNSEEN5_USER_ORDER)
        all8_names = (*qwen3_names, *cf5_names)
        for slice_key, names in (
            ("qwen3_macro", qwen3_names),
            ("unseen4_crossfamily_macro", cf4_names),
            ("all7_macro", all7_names),
            ("unseen5_crossfamily_macro", cf5_names),
            ("all8_macro", all8_names),
        ):
            if all(n in combined_u for n in names):
                results_by_ckpt[-1][slice_key] = {
                    "strict_pass": sum(combined_u[n]["strict_pass"] for n in names)
                    / len(names),
                    "pass_frac": sum(combined_u[n]["pass_frac"] for n in names)
                    / len(names),
                }

    summary = {
        "run_root": str(run_root),
        "arm": run_root.name,
        "user_pool": user_pool,
        "require_answer_format": require_answer_format,
        "user_order": list(user_order),
        "num_tasks": num_tasks,
        "temperature": float(settings["temperature"]),
        "max_steps": int(settings["max_steps"]),
        "max_completion_tokens": int(settings["max_completion_tokens"]),
        "prompt_format": str(settings["prompt_format"]),
        "complete": all_complete,
        "checkpoints": results_by_ckpt,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }

    summary_json = run_root / "unseen_eval_summary.json"
    tmp_json = run_root / ".unseen_eval_summary.json.tmp"
    tmp_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp_json.replace(summary_json)

    lines = [
        f"# ColBench Stage-2 Unseen Evaluation: `{run_root.name}`",
        "",
        f"- User pool: `{user_pool}` ({', '.join(user_order)})",
        f"- Eval settings: `n={num_tasks}`, `T={settings['temperature']}`, "
        f"`max_steps={settings['max_steps']}`, `max_tokens={settings['max_completion_tokens']}`, "
        f"`prompt_format={settings['prompt_format']}`",
        f"- Explicit submission required: {require_answer_format}",
        f"- Complete: **{all_complete}**",
        "",
        "| Checkpoint (Tags) | User | Done | Strict Pass@1 | Avg Test Frac | Avg Steps | Asst Tok | HitMax% | Raw Pass@1 | Submitted% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results_by_ckpt:
        label = f"Step `{item['step_num']}` (`{','.join(item['tags'])}`)"
        for u in user_order:
            st = item["per_user"].get(u) or {}
            if not st:
                lines.append(
                    f"| {label} | `{u}` | 0/{num_tasks} | - | - | - | - | - | - | - |"
                )
                continue
            lines.append(
                f"| {label} | `{u}` | {int(st['n'])}/{num_tasks} "
                f"| {st['strict_pass']:.4f} | {st['pass_frac']:.4f} "
                f"| {st['avg_steps']:.2f} | {st['asst_tok_mean']:.0f} "
                f"| {st['hit_max_steps_pct']:.1f}% | {st['raw_strict_pass']:.4f} | {st['format_valid_pct']:.1f}% |"
            )
        m = item["unseen_macro"]
        if m:
            lines.append(
                f"| **{label}** | **Unseen Macro ({item['completed_users']}/{item['total_users']})** "
                f"| {num_tasks}/{num_tasks} | **{m['strict_pass']:.4f}** | **{m['pass_frac']:.4f}** "
                f"| {m['avg_steps']:.2f} | {m['asst_tok_mean']:.0f} | {m['hit_max_steps_pct']:.1f}% | "
                f"{m['raw_strict_pass']:.4f} | {m['format_valid_pct']:.1f}% |"
            )
        for slice_key, slice_title in (
            ("qwen3_macro", "Qwen-3 Macro (3-4B + 3.5-4B + 27B)"),
            ("unseen4_crossfamily_macro", "Cross-Family Unseen-4 Macro"),
            ("all7_macro", "All-7 Paper Users Macro"),
            ("unseen5_crossfamily_macro", "Cross-Family Unseen-5 Macro"),
            ("all8_macro", "All-8 Users Macro"),
        ):
            sm = item.get(slice_key)
            if isinstance(sm, dict):
                lines.append(
                    f"| **{label}** | **{slice_title}** | - | **{sm['strict_pass']:.4f}** | **{sm['pass_frac']:.4f}** | - | - | - | - | - |"
                )
    (run_root / "unseen_eval_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return summary


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def evaluate_unseen_best_latest(
    *,
    run_root: Path,
    user_gpu: int | None = None,
    user_gpus: list[int] | None = None,
    policy_urls: list[str],
    policy_model_name: str = "colbench-eval-policy",
    user_pool: str = DEFAULT_UNSEEN_POOL,
    per_gpu_concurrency: int = 192,
    test_file_override: str | None = None,
    num_eval_tasks_override: int | None = None,
    require_answer_format: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Stage-2 Unseen evaluation on Stage-1 `best` and `latest` Actor checkpoints."""
    import eval_colbench_backend as cb  # noqa: PLC0415

    if not policy_urls:
        raise ValueError("policy_urls must contain at least one Policy SGLang URL")
    resolved_user_gpus = (
        list(user_gpus)
        if user_gpus
        else ([int(user_gpu)] if user_gpu is not None else [])
    )
    if not resolved_user_gpus:
        raise ValueError(
            "At least one user GPU (--user-gpu or --user-gpus) is required"
        )

    targets = select_best_and_latest_targets(
        run_root, require_answer_format=require_answer_format
    )
    settings = resolve_run_eval_settings(run_root)
    settings["require_answer_format"] = require_answer_format
    test_file = test_file_override or str(settings["test_file"])
    num_eval_tasks = int(num_eval_tasks_override or settings["num_eval_tasks"])
    user_order, user_specs = cb.get_user_pool_specs(user_pool)
    parallel_waves = plan_unseen_user_gpu_waves(user_order, resolved_user_gpus)
    parallel_slots = parallel_waves[0] if len(parallel_waves) == 1 else {}
    mode_label = (
        f"{len(resolved_user_gpus)}gpu-parallel-{len(parallel_waves)}wave"
        if parallel_waves
        else "1gpu-serial"
    )

    print(
        f"[Stage2-Unseen] arm={run_root.name} targets={[t['checkpoint_name'] + ':' + '+'.join(t['tags']) for t in targets]} "
        f"pool={user_pool} ({len(user_order)} users) user_gpus={resolved_user_gpus} "
        f"mode={mode_label} "
        f"policy_urls={policy_urls} n={num_eval_tasks} T={settings['temperature']} "
        f"max_tokens={settings['max_completion_tokens']} conc={per_gpu_concurrency}",
        flush=True,
    )
    if dry_run:
        return {
            "dry_run": True,
            "targets": targets,
            "user_order": list(user_order),
            "parallel_slots": {str(k): v for k, v in parallel_slots.items()},
            "parallel_waves": [
                {str(k): v for k, v in w.items()} for w in parallel_waves
            ],
            "settings": settings,
        }

    tasks, _ = load_colbench_jsonl(
        test_file,
        limit=num_eval_tasks,
        split_name="test",
        allow_placeholder=False,
    )
    out_dir = run_root / "evidence" / "unseen-eval"
    logs_dir = out_dir / "_server_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if parallel_waves:
        purl = policy_urls[0].rstrip("/")
        for wave_idx, wave_slots in enumerate(parallel_waves, 1):
            wave_users = tuple(
                u for g in sorted(wave_slots) for u, _, _ in wave_slots[g]
            )
            pending_users: set[str] = set()
            for tgt in targets:
                for uname in wave_users:
                    jp = out_dir / f"{tgt['checkpoint_name']}__{uname}.jsonl"
                    if len(
                        _load_done_task_ids(
                            jp, require_answer_format=require_answer_format
                        )
                    ) < len(tasks):
                        pending_users.add(uname)
            if not pending_users:
                print(
                    f"[Stage2-Unseen] SKIP wave {wave_idx}/{len(parallel_waves)} ({wave_users}): all done",
                    flush=True,
                )
                continue

            active_slots = {
                g: [(u, mem, bs) for u, mem, bs in items if u in pending_users]
                for g, items in wave_slots.items()
            }
            active_slots = {g: items for g, items in active_slots.items() if items}
            spawned_procs: list[subprocess.Popen] = []
            proc_lock = threading.Lock()

            def _boot_gpu(g: int) -> None:
                for uname, mem, bs in active_slots[g]:
                    sp = user_specs[uname]
                    print(
                        f"[Stage2-Unseen] Wave {wave_idx}/{len(parallel_waves)} booting user={uname} on GPU {g} "
                        f"(port={sp['port']}, mem={mem}, bs={bs})...",
                        flush=True,
                    )
                    p = cb._start_colbench_user(
                        uname,
                        sp,
                        g,
                        mem,
                        bs,
                        logs_dir / f"user_{uname}_gpu{g}.log",
                    )
                    with proc_lock:
                        spawned_procs.append(p)

            try:
                with ThreadPoolExecutor(max_workers=len(active_slots)) as boot_ex:
                    bfuts = [boot_ex.submit(_boot_gpu, g) for g in sorted(active_slots)]
                    for bf in as_completed(bfuts):
                        bf.result()

                for tgt in targets:
                    work_items: list[tuple[int, dict, str]] = []
                    done_counts: dict[str, int] = {}
                    files_by_user: dict[str, Any] = {}
                    locks_by_user: dict[str, threading.Lock] = {}
                    todo_by_user: dict[str, list[tuple[int, dict]]] = {}
                    for uname in wave_users:
                        if uname not in pending_users:
                            continue
                        jp = out_dir / f"{tgt['checkpoint_name']}__{uname}.jsonl"
                        done_ids = _load_done_task_ids(
                            jp, require_answer_format=require_answer_format
                        )
                        done_counts[uname] = len(done_ids)
                        todo = [
                            (idx, t)
                            for idx, t in enumerate(tasks)
                            if idx not in done_ids
                        ]
                        if todo:
                            todo_by_user[uname] = todo
                            locks_by_user[uname] = threading.Lock()
                    if not todo_by_user:
                        continue

                    max_len = max(len(v) for v in todo_by_user.values())
                    for pos in range(max_len):
                        for uname in wave_users:
                            u_todo = todo_by_user.get(uname)
                            if u_todo and pos < len(u_todo):
                                idx, t = u_todo[pos]
                                work_items.append((idx, t, uname))

                    t0 = time.time()
                    update_sglang_weights_from_disk(purl, tgt["checkpoint_path"])
                    print(
                        f"[Stage2-Unseen] Wave {wave_idx}/{len(parallel_waves)} START {tgt['checkpoint_name']} "
                        f"({'+'.join(tgt['tags'])}) across {len(todo_by_user)} Unseen users in parallel "
                        f"({len(work_items)} episodes, conc={per_gpu_concurrency})",
                        flush=True,
                    )
                    try:
                        for uname in todo_by_user:
                            jp = out_dir / f"{tgt['checkpoint_name']}__{uname}.jsonl"
                            files_by_user[uname] = open(jp, "a", encoding="utf-8")

                        completed_total = 0
                        total_lock = threading.Lock()

                        def _run_item(item: tuple[int, dict, str]) -> str:
                            idx, t, uname = item
                            sp = user_specs[uname]
                            rec = cb.run_single_episode(
                                idx,
                                t,
                                agent_url=purl,
                                agent_model=policy_model_name,
                                user_url=f"http://127.0.0.1:{sp['port']}",
                                user_model=sp["served_name"],
                                user_api_key="EMPTY",
                                user_disable_thinking=sp["disable_thinking"],
                                user_reasoning_effort=sp.get("reasoning_effort"),
                                max_steps=int(settings["max_steps"]),
                                temperature=float(settings["temperature"]),
                                prompt_format=str(settings["prompt_format"]),
                                agent_max_tokens=int(settings["max_completion_tokens"]),
                                require_answer_format=require_answer_format,
                            )
                            with locks_by_user[uname]:
                                wf = files_by_user[uname]
                                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                wf.flush()
                                done_counts[uname] += 1
                            return uname

                        with ThreadPoolExecutor(max_workers=per_gpu_concurrency) as ex:
                            futs = [ex.submit(_run_item, it) for it in work_items]
                            for fut in as_completed(futs):
                                fut.result()
                                with total_lock:
                                    completed_total += 1
                                    c_now = completed_total
                                if c_now % 500 == 0 or c_now == len(work_items):
                                    print(
                                        f"[Stage2-Unseen] Wave {wave_idx}/{len(parallel_waves)} "
                                        f"{tgt['checkpoint_name']}: {c_now}/{len(work_items)} episodes "
                                        f"({(time.time() - t0) / 60:.1f}m)",
                                        flush=True,
                                    )
                    finally:
                        for wf in files_by_user.values():
                            try:
                                wf.close()
                            except Exception:
                                pass

                    print(
                        f"[Stage2-Unseen] Wave {wave_idx}/{len(parallel_waves)} DONE  {tgt['checkpoint_name']} "
                        f"across {len(todo_by_user)} Unseen users in {(time.time() - t0) / 60:.1f}m",
                        flush=True,
                    )
                    write_unseen_summary(
                        run_root,
                        targets=targets,
                        user_order=user_order,
                        num_tasks=len(tasks),
                        user_pool=user_pool,
                        settings=settings,
                    )
            finally:
                for p in spawned_procs:
                    _stop_proc(p)
                time.sleep(5)

        return write_unseen_summary(
            run_root,
            targets=targets,
            user_order=user_order,
            num_tasks=len(tasks),
            user_pool=user_pool,
            settings=settings,
        )

    single_user_gpu = resolved_user_gpus[0]
    url_pool: queue.Queue[str] = queue.Queue()
    for u_url in policy_urls:
        url_pool.put(u_url.rstrip("/"))

    for uname in user_order:
        pending_ckpts: list[
            tuple[dict[str, Any], list[tuple[int, dict]], set[int], Path]
        ] = []
        for tgt in targets:
            jp = out_dir / f"{tgt['checkpoint_name']}__{uname}.jsonl"
            done_ids = _load_done_task_ids(
                jp, require_answer_format=require_answer_format
            )
            todo = [(idx, t) for idx, t in enumerate(tasks) if idx not in done_ids]
            if todo:
                pending_ckpts.append((tgt, todo, done_ids, jp))
            else:
                print(
                    f"[Stage2-Unseen] SKIP {tgt['checkpoint_name']} x {uname} (all {len(tasks)} done)",
                    flush=True,
                )
        if not pending_ckpts:
            continue

        sp = user_specs[uname]
        u_mem = 0.78
        u_bs = 48 if uname in ("glm-4.7-flash", "qwen38-27b") else 96
        print(
            f"[Stage2-Unseen] Booting user={uname} on GPU {single_user_gpu} "
            f"(port={sp['port']}, mem={u_mem}, bs={u_bs}) for {len(pending_ckpts)} checkpoint(s)...",
            flush=True,
        )
        u_proc = cb._start_colbench_user(
            uname,
            sp,
            single_user_gpu,
            u_mem,
            u_bs,
            logs_dir / f"user_{uname}_gpu{single_user_gpu}.log",
        )
        u_url = f"http://127.0.0.1:{sp['port']}"

        def _eval_one_ckpt(
            item: tuple[dict[str, Any], list[tuple[int, dict]], set[int], Path],
        ) -> None:
            tgt, todo, done_ids, jp = item
            purl = url_pool.get()
            try:
                t0 = time.time()
                update_sglang_weights_from_disk(purl, tgt["checkpoint_path"])
                print(
                    f"[Stage2-Unseen] START {tgt['checkpoint_name']} ({'+'.join(tgt['tags'])}) "
                    f"x {uname} on {purl} ({len(todo)}/{len(tasks)} pending)",
                    flush=True,
                )
                write_lock = threading.Lock()
                completed = 0
                with (
                    open(jp, "a", encoding="utf-8") as wf,
                    ThreadPoolExecutor(max_workers=per_gpu_concurrency) as ex,
                ):
                    futs = {
                        ex.submit(
                            cb.run_single_episode,
                            idx,
                            t,
                            agent_url=purl,
                            agent_model=policy_model_name,
                            user_url=u_url,
                            user_model=sp["served_name"],
                            user_api_key="EMPTY",
                            user_disable_thinking=sp["disable_thinking"],
                            user_reasoning_effort=sp.get("reasoning_effort"),
                            max_steps=int(settings["max_steps"]),
                            temperature=float(settings["temperature"]),
                            prompt_format=str(settings["prompt_format"]),
                            agent_max_tokens=int(settings["max_completion_tokens"]),
                            require_answer_format=require_answer_format,
                        ): idx
                        for idx, t in todo
                    }
                    for fut in as_completed(futs):
                        rec = fut.result()
                        with write_lock:
                            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            wf.flush()
                            completed += 1
                        if completed % 200 == 0 or completed == len(todo):
                            print(
                                f"[Stage2-Unseen] {tgt['checkpoint_name']} x {uname}: "
                                f"{len(done_ids) + completed}/{len(tasks)} "
                                f"({(time.time() - t0) / 60:.1f}m)",
                                flush=True,
                            )
                print(
                    f"[Stage2-Unseen] DONE  {tgt['checkpoint_name']} x {uname} "
                    f"in {(time.time() - t0) / 60:.1f}m",
                    flush=True,
                )
            finally:
                url_pool.put(purl)

        try:
            with ThreadPoolExecutor(
                max_workers=min(len(policy_urls), len(pending_ckpts))
            ) as ckpt_ex:
                cfuts = [ckpt_ex.submit(_eval_one_ckpt, item) for item in pending_ckpts]
                for cfut in as_completed(cfuts):
                    cfut.result()
            write_unseen_summary(
                run_root,
                targets=targets,
                user_order=user_order,
                num_tasks=len(tasks),
                user_pool=user_pool,
                settings=settings,
            )
        finally:
            _stop_proc(u_proc)
            time.sleep(5)

    return write_unseen_summary(
        run_root,
        targets=targets,
        user_order=user_order,
        num_tasks=len(tasks),
        user_pool=user_pool,
        settings=settings,
    )


def queue_post_eval_archive(
    run_root: Path,
    archive_mode: str,
    *,
    sweeper_script: Path | None = None,
) -> bool:
    """Queue post-eval Google Drive archive (`move` -> finalize-move, `copy_only` -> finalize)."""
    if archive_mode == "none":
        return False
    if archive_mode not in ("move", "copy_only"):
        raise ValueError(f"Unsupported archive_mode: {archive_mode!r}")
    if run_root.name.startswith(("warmup-", "mixed-warmup-")):
        print(
            f"[Stage2-Unseen] SKIP post-eval archive for warmup arm: {run_root.name}",
            flush=True,
        )
        return False
    sweeper = sweeper_script or (
        Path(__file__).resolve().parents[1] / "ailab/checkpoint_stage_sweeper.sh"
    )
    if not sweeper.is_file():
        print(
            f"[Stage2-Unseen] WARN sweeper not found at {sweeper}; skipping archive ({archive_mode})",
            flush=True,
        )
        return False
    action = "finalize-move" if archive_mode == "move" else "finalize"
    env = {**os.environ, "REQUIRE_EVAL_EVIDENCE": "0"}
    res = subprocess.run(
        ["bash", str(sweeper), action, str(run_root)],
        env=env,
        check=False,
    )
    if res.returncode != 0:
        print(
            f"[Stage2-Unseen] WARN sweeper {action} exited rc={res.returncode} for {run_root}",
            flush=True,
        )
        return False
    print(
        f"[Stage2-Unseen] Queued post-eval archive ({archive_mode} -> {action}) for {run_root}",
        flush=True,
    )
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root", required=True, help="ColBench arm run_root directory."
    )
    parser.add_argument(
        "--user-gpu",
        type=int,
        default=None,
        help="Single dedicated GPU index for serial Unseen user hosting.",
    )
    parser.add_argument(
        "--user-gpus",
        default=None,
        help="Comma-separated GPU indices (e.g. `0,1,2`) for 3-GPU parallel Unseen user hosting.",
    )
    parser.add_argument(
        "--policy-urls",
        required=True,
        help="Comma-separated Policy SGLang URLs (1 server for 3+1 layout, or 1-2 for serial).",
    )
    parser.add_argument("--policy-model-name", default="colbench-eval-policy")
    parser.add_argument("--user-pool", default=DEFAULT_UNSEEN_POOL)
    parser.add_argument("--per-gpu-concurrency", type=int, default=192)
    parser.add_argument("--test-file", default=None)
    parser.add_argument("--num-eval-tasks", type=int, default=None)
    parser.add_argument(
        "--require-answer-format",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require explicit 'I WANT TO ANSWER:' tag in Stage-2 Unseen eval (0.0 if missing).",
    )
    parser.add_argument(
        "--archive-mode",
        choices=("move", "copy_only", "none"),
        default=os.environ.get("POST_EVAL_ARCHIVE_MODE", "move"),
        help="Post-eval Google Drive archive mode once complete=True (default: env POST_EVAL_ARCHIVE_MODE or move).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    urls = [u.strip() for u in args.policy_urls.split(",") if u.strip()]
    ugpus = (
        [int(x) for x in args.user_gpus.split(",") if x.strip()]
        if args.user_gpus
        else ([args.user_gpu] if args.user_gpu is not None else None)
    )
    run_root = Path(args.run_root).resolve()
    summary = evaluate_unseen_best_latest(
        run_root=run_root,
        user_gpus=ugpus,
        policy_urls=urls,
        policy_model_name=args.policy_model_name,
        user_pool=args.user_pool,
        per_gpu_concurrency=args.per_gpu_concurrency,
        test_file_override=args.test_file,
        num_eval_tasks_override=args.num_eval_tasks,
        require_answer_format=args.require_answer_format,
        dry_run=args.dry_run,
    )
    if not args.dry_run and summary.get("complete") is True:
        queue_post_eval_archive(run_root, args.archive_mode)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
