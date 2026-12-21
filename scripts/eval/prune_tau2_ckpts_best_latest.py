#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""τ²-bench post-train checkpoint selector & pruner (ColBench-aligned Primitive).

Scans all saved Actor checkpoints (`default/epoch*globalstep*`) under a τ² training
`--run-root`, reads their completed Seen-3 τ² evaluation results from `--tau2-out`,
selects `best` (strictly by 3-Seen-user macro overall reward) and `latest` (highest
step), writes `<run-root>/eval_curve_summary.{json,md}`, and optionally:
  - deletes all non-best / non-latest Actor (`default/`) and Critic (`critic/`)
    checkpoints (`--prune-non-best-latest`)
  - deletes `recover_checkpoint` (`--prune-recover`)
  - triggers `checkpoint_stage_sweeper.sh finalize` so ONLY retained `best` + `latest`
    are archived to Google Drive (`--finalize-staging`).

Safety guard: pruning refuses to delete checkpoints unless every discovered step has
completed Seen-3 `summary.json` results (override with `--allow-partial` if needed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEN_USERS = ("qwen3-4b", "qwen35-4b", "qwen38-27b")
DEFAULT_TAU2_OUT = Path(
    "/root/phai-data/lgx/eval-runs/20261129-unified-tau2-noisebench/tau2"
)


def parse_step_num(ckpt_dir_name: str) -> int:
    m = re.search(r"globalstep(\d+)$", ckpt_dir_name)
    return int(m.group(1)) + 1 if m else 0


def parse_global_step(ckpt_dir_name: str) -> int:
    m = re.search(r"globalstep(\d+)$", ckpt_dir_name)
    return int(m.group(1)) if m else -1


def discover_arm_actor_ckpts(run_root: Path) -> list[dict[str, Any]]:
    """Return all saved Actor checkpoints sorted ascending by step_num."""
    arm = run_root.name
    ckpt_dirs = sorted(
        (
            p
            for p in run_root.glob("checkpoints/root/*/*/default/epoch*globalstep*")
            if p.is_dir() and (p / "config.json").exists()
        ),
        key=lambda p: parse_step_num(p.name),
    )
    return [
        {
            "arm": arm,
            "checkpoint_name": cdir.name,
            "checkpoint_path": str(cdir),
            "global_step": parse_global_step(cdir.name),
            "step_num": parse_step_num(cdir.name),
            "eval_ckpt_name": f"{arm}-step{parse_step_num(cdir.name)}",
        }
        for cdir in ckpt_dirs
    ]


def _read_tau2_cell_metrics(
    summary_path: Path, *, required_metric: str = "all"
) -> dict[str, float | None] | None:
    if not summary_path.is_file():
        return None
    try:
        d = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if d.get("status") != "complete":
        return None
    bd = d.get("by_domain") or {}
    off = d.get("official") or {}
    off_bd = off.get("by_domain") or {}
    a = bd.get("airline", {}).get("pass1_mean")
    if a is None:
        a = off_bd.get("airline", {}).get("avg_reward")
    r = bd.get("retail", {}).get("pass1_mean")
    if r is None:
        r = off_bd.get("retail", {}).get("avg_reward")
    all_v = off.get("overall", {}).get("avg_reward")
    if all_v is None:
        all_v = off.get("pass1_mean")
    if all_v is None:
        return None
    if required_metric == "retail" and r is None:
        return None
    if required_metric == "airline" and a is None:
        return None
    if required_metric == "all" and (a is None or r is None):
        return None
    return {
        "airline": float(a) if a is not None else None,
        "retail": float(r) if r is not None else None,
        "all": float(all_v),
    }


VALID_BEST_METRICS = ("retail", "airline", "all")


def resolve_best_metric(run_root: Path, requested: str) -> str:
    """Resolve `auto` to `retail` for Retail-only runs and `all` otherwise."""
    req = requested.strip().lower()
    if req in VALID_BEST_METRICS:
        return req
    if req != "auto":
        raise ValueError(
            f"Unsupported --best-metric {requested!r}; expected auto|retail|airline|all"
        )
    cfg_path = run_root / "config.yaml"
    if cfg_path.is_file():
        try:
            import yaml

            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            doms = cfg.get("domains")
            if isinstance(doms, list) and [str(d).lower() for d in doms] == ["retail"]:
                return "retail"
            if isinstance(doms, list) and [str(d).lower() for d in doms] == ["airline"]:
                return "airline"
        except Exception:
            pass
    if run_root.name.startswith("retail-"):
        return "retail"
    return "all"


def build_tau2_curve_summary(
    run_root: Path,
    tau2_out: Path,
    seen_users: tuple[str, ...] = DEFAULT_SEEN_USERS,
    *,
    best_metric: str = "all",
) -> dict[str, Any]:
    """Summarize Seen-3 τ² scores across all checkpoints and pick `best` + `latest`."""
    resolved_metric = resolve_best_metric(run_root, best_metric)
    ckpts = discover_arm_actor_ckpts(run_root)
    if not ckpts:
        raise FileNotFoundError(
            f"No saved Actor checkpoints found under {run_root / 'checkpoints'}"
        )

    rows: list[dict[str, Any]] = []
    complete_rows: list[dict[str, Any]] = []
    for c in ckpts:
        per_user: dict[str, dict[str, float | None]] = {}
        for u in seen_users:
            sp = tau2_out / f"{c['eval_ckpt_name']}__{u}" / "summary.json"
            m = _read_tau2_cell_metrics(sp, required_metric=resolved_metric)
            if m is not None:
                per_user[u] = m
        is_complete = len(per_user) == len(seen_users) and len(seen_users) > 0
        macro: dict[str, float | None] | None = None
        if is_complete:
            nu = len(seen_users)
            macro = {
                "airline": (
                    sum(float(per_user[u]["airline"]) for u in seen_users) / nu
                    if all(per_user[u]["airline"] is not None for u in seen_users)
                    else None
                ),
                "retail": (
                    sum(float(per_user[u]["retail"]) for u in seen_users) / nu
                    if all(per_user[u]["retail"] is not None for u in seen_users)
                    else None
                ),
                "all": sum(float(per_user[u]["all"]) for u in seen_users) / nu,
            }
        row = {
            "checkpoint_name": c["checkpoint_name"],
            "eval_ckpt_name": c["eval_ckpt_name"],
            "checkpoint_path": c["checkpoint_path"],
            "global_step": c["global_step"],
            "step_num": c["step_num"],
            "complete": is_complete,
            "completed_users": len(per_user),
            "total_users": len(seen_users),
            "per_user": per_user,
            "seen_macro": macro,
        }
        rows.append(row)
        if is_complete:
            complete_rows.append(row)

    latest_row = max(rows, key=lambda r: r["step_num"])
    best_row = (
        max(
            complete_rows,
            key=lambda r: (r["seen_macro"][resolved_metric], r["step_num"]),
        )
        if complete_rows
        else None
    )

    selected_names: list[str] = []
    for cand in (best_row, latest_row):
        if cand is not None and cand["eval_ckpt_name"] not in selected_names:
            selected_names.append(cand["eval_ckpt_name"])

    return {
        "arm": run_root.name,
        "run_root": str(run_root),
        "tau2_out": str(tau2_out),
        "seen_users": list(seen_users),
        "best_metric": resolved_metric,
        "all_steps_complete": len(complete_rows) == len(rows),
        "best_checkpoint": best_row,
        "latest_checkpoint": latest_row,
        "selected_ckpt_names": selected_names,
        "steps": rows,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }


def write_curve_summary_files(run_root: Path, summary: dict[str, Any]) -> None:
    """Atomically write `eval_curve_summary.json` and `eval_curve_summary.md`."""
    json_path = run_root / "eval_curve_summary.json"
    tmp = run_root / ".eval_curve_summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.replace(json_path)

    seen_users = summary["seen_users"]
    best_name = (summary.get("best_checkpoint") or {}).get("checkpoint_name")
    latest_name = (summary.get("latest_checkpoint") or {}).get("checkpoint_name")

    best_metric_label = str(summary.get("best_metric") or "all").capitalize()
    hdr = " | ".join(f"`{u}` (A/R/All)" for u in seen_users)
    sep = " | ".join("---:" for _ in seen_users)
    lines = [
        f"# τ²-bench Seen-3 Checkpoint Selection: `{summary['arm']}`",
        "",
        f"- Seen users: {', '.join(f'`{u}`' for u in seen_users)}",
        f"- All steps complete: **{summary['all_steps_complete']}**",
        f"- Best checkpoint (Seen-3 Macro {best_metric_label}): `{(summary.get('best_checkpoint') or {}).get('eval_ckpt_name', 'N/A')}`",
        f"- Latest checkpoint: `{(summary.get('latest_checkpoint') or {}).get('eval_ckpt_name', 'N/A')}`",
        f"- Selected for Stage-2 (Seen NB + Unseen τ²/NB): `{','.join(summary['selected_ckpt_names'])}`",
        "",
        f"| Step | Checkpoint | {hdr} | Seen-3 Macro (A/R/All) | Tags |",
        f"| ---: | :--- | {sep} | ---: | :--- |",
    ]

    def _fmt_opt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "-"

    for r in summary["steps"]:
        cells = []
        for u in seen_users:
            m = r["per_user"].get(u)
            cells.append(
                f"{_fmt_opt(m['airline'])} / {_fmt_opt(m['retail'])} / {_fmt_opt(m['all'])}"
                if m
                else "-"
            )
        macro = r.get("seen_macro")
        macro_s = (
            f"**{_fmt_opt(macro['airline'])} / {_fmt_opt(macro['retail'])} / {_fmt_opt(macro['all'])}**"
            if macro
            else f"pending ({r['completed_users']}/{r['total_users']})"
        )
        tags = []
        if r["checkpoint_name"] == best_name:
            tags.append("BEST")
        if r["checkpoint_name"] == latest_name:
            tags.append("LATEST")
        lines.append(
            f"| {r['step_num']} | `{r['eval_ckpt_name']}` | {' | '.join(cells)} | {macro_s} | {','.join(tags) or '-'} |"
        )
    (run_root / "eval_curve_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def prune_non_best_latest_checkpoints(
    run_root: Path,
    summary: dict[str, Any],
    *,
    allow_partial: bool = False,
    prune_recover: bool = False,
) -> dict[str, Any]:
    """Delete all Actor (`default/`) & Critic (`critic/`) checkpoints not in `{best, latest}`."""
    if not summary["all_steps_complete"] and not allow_partial:
        raise RuntimeError(
            "Refusing to prune: not all saved steps have completed Seen-3 τ² eval. "
            "Pass --allow-partial to override."
        )
    best = summary.get("best_checkpoint")
    latest = summary.get("latest_checkpoint")
    keep_names: set[str] = set()
    if best and best.get("checkpoint_name"):
        keep_names.add(str(best["checkpoint_name"]))
    if latest and latest.get("checkpoint_name"):
        keep_names.add(str(latest["checkpoint_name"]))
    if not keep_names:
        raise RuntimeError("Refusing to prune: keep_names is empty.")

    deleted: list[str] = []
    kept: list[str] = []
    ckpt_base = run_root / "checkpoints"
    if ckpt_base.is_dir():
        for engine_name in ("default", "critic"):
            for engine_dir in sorted(ckpt_base.rglob(engine_name)):
                if not engine_dir.is_dir():
                    continue
                for cdir in sorted(engine_dir.glob("epoch*globalstep*")):
                    if not cdir.is_dir():
                        continue
                    if cdir.name in keep_names:
                        kept.append(str(cdir))
                    else:
                        shutil.rmtree(cdir)
                        deleted.append(str(cdir))
        if prune_recover:
            for rdir in sorted(ckpt_base.rglob("recover_checkpoint")):
                if rdir.is_dir():
                    shutil.rmtree(rdir)
                    deleted.append(str(rdir))
    return {"kept": kept, "deleted": deleted}


def finalize_gdrive_staging(run_root: Path) -> None:
    sweeper = REPO_ROOT / "scripts" / "ailab" / "checkpoint_stage_sweeper.sh"
    if not sweeper.is_file():
        return
    env = os.environ.copy()
    env.setdefault("PPO_RUNS_ROOT", str(run_root.parents[1]))
    env.setdefault("STAGING_ROOT", str(run_root.parents[1] / "_gdrive_staging"))
    env.setdefault("CHECKPOINT_KEEP", "2")
    env.setdefault("CHECKPOINT_KEEP_MODE", "best_latest")
    env.setdefault("REQUIRE_EVAL_EVIDENCE", "0")
    subprocess.run(
        ["bash", str(sweeper), "finalize", str(run_root)],
        env=env,
        stdout=sys.stderr,
        check=False,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--tau2-out", type=Path, default=DEFAULT_TAU2_OUT)
    ap.add_argument("--seen-users", default=",".join(DEFAULT_SEEN_USERS))
    ap.add_argument(
        "--best-metric",
        default="auto",
        choices=("auto", "retail", "airline", "all"),
        help="Seen-3 macro domain metric used to rank BEST checkpoint (default: auto -> retail for Retail-only runs, else all).",
    )
    ap.add_argument("--prune-non-best-latest", action="store_true")
    ap.add_argument("--prune-recover", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--finalize-staging", action="store_true")
    ap.add_argument(
        "--print-selected-ckpts",
        action="store_true",
        help="Print only comma-separated selected checkpoint names (`best,latest`) to stdout.",
    )
    args = ap.parse_args(argv)

    run_root = args.run_root.resolve()
    seen_users = tuple(u.strip() for u in args.seen_users.split(",") if u.strip())
    summary = build_tau2_curve_summary(
        run_root,
        args.tau2_out,
        seen_users=seen_users,
        best_metric=args.best_metric,
    )
    write_curve_summary_files(run_root, summary)

    prune_info = None
    if args.prune_non_best_latest:
        prune_info = prune_non_best_latest_checkpoints(
            run_root,
            summary,
            allow_partial=args.allow_partial,
            prune_recover=args.prune_recover,
        )
        summary["prune_result"] = prune_info
        write_curve_summary_files(run_root, summary)

    if args.finalize_staging:
        finalize_gdrive_staging(run_root)

    if args.print_selected_ckpts:
        print(",".join(summary["selected_ckpt_names"]), flush=True)
    else:
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
