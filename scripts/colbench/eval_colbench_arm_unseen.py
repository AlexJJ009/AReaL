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
from examples.colbench.train import load_colbench_jsonl  # noqa: E402
from scripts.colbench.eval_colbench_arm_ckpts_4gpu import (  # noqa: E402
    discover_actor_checkpoints,
    resolve_run_eval_settings,
)

DEFAULT_UNSEEN_POOL = "unseen5"


def select_best_and_latest_targets(run_root: Path) -> list[dict[str, Any]]:
    """Resolve deduplicated `best` and `latest` Actor checkpoints from Stage-1 summary."""
    summary_path = run_root / "eval_curve_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Stage-1 summary not found: {summary_path}. Run Seen-3 eval first."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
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
            }
        )
    if not targets:
        raise ValueError(
            f"No best_checkpoint or latest_checkpoint found in {summary_path}"
        )
    return targets


def _load_done_task_ids(jsonl_path: Path) -> set[int]:
    done: set[int] = set()
    if not jsonl_path.is_file():
        return done
    for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            done.add(int(json.loads(ln)["task_idx"]))
        except Exception:
            continue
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
                "completed_users": len(valid_users),
                "total_users": len(user_order),
                "unseen_macro": macro,
                "per_user": per_user,
            }
        )

    summary = {
        "run_root": str(run_root),
        "arm": run_root.name,
        "user_pool": user_pool,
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
        f"- Complete: **{all_complete}**",
        "",
        "| Checkpoint (Tags) | User | Done | Strict Pass@1 | Avg Test Frac | Avg Steps | Asst Tok | HitMax% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results_by_ckpt:
        label = f"Step `{item['step_num']}` (`{','.join(item['tags'])}`)"
        for u in user_order:
            st = item["per_user"].get(u) or {}
            if not st:
                lines.append(f"| {label} | `{u}` | 0/{num_tasks} | - | - | - | - | - |")
                continue
            lines.append(
                f"| {label} | `{u}` | {int(st['n'])}/{num_tasks} "
                f"| {st['strict_pass']:.4f} | {st['pass_frac']:.4f} "
                f"| {st['avg_steps']:.2f} | {st['asst_tok_mean']:.0f} "
                f"| {st['hit_max_steps_pct']:.1f}% |"
            )
        m = item["unseen_macro"]
        if m:
            lines.append(
                f"| **{label}** | **Unseen Macro ({item['completed_users']}/{item['total_users']})** "
                f"| {num_tasks}/{num_tasks} | **{m['strict_pass']:.4f}** | **{m['pass_frac']:.4f}** "
                f"| {m['avg_steps']:.2f} | {m['asst_tok_mean']:.0f} | {m['hit_max_steps_pct']:.1f}% |"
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
    user_gpu: int,
    policy_urls: list[str],
    policy_model_name: str = "colbench-eval-policy",
    user_pool: str = DEFAULT_UNSEEN_POOL,
    per_gpu_concurrency: int = 64,
    test_file_override: str | None = None,
    num_eval_tasks_override: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Stage-2 Unseen evaluation on Stage-1 `best` and `latest` Actor checkpoints."""
    import eval_colbench_backend as cb  # noqa: PLC0415

    if not policy_urls:
        raise ValueError("policy_urls must contain at least one Policy SGLang URL")

    targets = select_best_and_latest_targets(run_root)
    settings = resolve_run_eval_settings(run_root)
    test_file = test_file_override or str(settings["test_file"])
    num_eval_tasks = int(num_eval_tasks_override or settings["num_eval_tasks"])
    user_order, user_specs = cb.get_user_pool_specs(user_pool)

    print(
        f"[Stage2-Unseen] arm={run_root.name} targets={[t['checkpoint_name'] + ':' + '+'.join(t['tags']) for t in targets]} "
        f"pool={user_pool} ({len(user_order)} users) user_gpu={user_gpu} policy_urls={policy_urls} "
        f"n={num_eval_tasks} T={settings['temperature']} max_tokens={settings['max_completion_tokens']} "
        f"conc={per_gpu_concurrency}",
        flush=True,
    )
    if dry_run:
        return {
            "dry_run": True,
            "targets": targets,
            "user_order": list(user_order),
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

    url_pool: queue.Queue[str] = queue.Queue()
    for u_url in policy_urls:
        url_pool.put(u_url.rstrip("/"))

    for uname in user_order:
        pending_ckpts: list[
            tuple[dict[str, Any], list[tuple[int, dict]], set[int], Path]
        ] = []
        for tgt in targets:
            jp = out_dir / f"{tgt['checkpoint_name']}__{uname}.jsonl"
            done_ids = _load_done_task_ids(jp)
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
            f"[Stage2-Unseen] Booting user={uname} on GPU {user_gpu} "
            f"(port={sp['port']}, mem={u_mem}, bs={u_bs}) for {len(pending_ckpts)} checkpoint(s)...",
            flush=True,
        )
        u_proc = cb._start_colbench_user(
            uname,
            sp,
            user_gpu,
            u_mem,
            u_bs,
            logs_dir / f"user_{uname}_gpu{user_gpu}.log",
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root", required=True, help="ColBench arm run_root directory."
    )
    parser.add_argument(
        "--user-gpu",
        type=int,
        required=True,
        help="Dedicated GPU index for hosting each Unseen user simulator sequentially.",
    )
    parser.add_argument(
        "--policy-urls",
        required=True,
        help="Comma-separated Policy SGLang URLs (1 or 2 servers for best/latest).",
    )
    parser.add_argument("--policy-model-name", default="colbench-eval-policy")
    parser.add_argument("--user-pool", default=DEFAULT_UNSEEN_POOL)
    parser.add_argument("--per-gpu-concurrency", type=int, default=64)
    parser.add_argument("--test-file", default=None)
    parser.add_argument("--num-eval-tasks", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    urls = [u.strip() for u in args.policy_urls.split(",") if u.strip()]
    summary = evaluate_unseen_best_latest(
        run_root=Path(args.run_root).resolve(),
        user_gpu=args.user_gpu,
        policy_urls=urls,
        policy_model_name=args.policy_model_name,
        user_pool=args.user_pool,
        per_gpu_concurrency=args.per_gpu_concurrency,
        test_file_override=args.test_file,
        num_eval_tasks_override=args.num_eval_tasks,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
