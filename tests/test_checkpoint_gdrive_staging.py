# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for checkpoint staging, failure gates, Google Drive offload, and restore."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def _write_fake_gd(bin_path: Path, cloud_root: Path) -> None:
    """Create a local filesystem-backed mock `gd` binary supporting put/get/rclone check."""
    script = f"""#!/usr/bin/env python3
import os, shutil, sys
from pathlib import Path

CLOUD = Path({str(cloud_root)!r})
args = sys.argv[1:]
cmd = args[0]

def strip_flags(items):
    out = []
    i = 0
    while i < len(items):
        tok = items[i]
        if tok in ("--drive-chunk-size", "--transfers", "--stats", "--checkers"):
            i += 2
        elif tok.startswith("--"):
            i += 1
        else:
            out.append(tok)
            i += 1
    return out

if cmd == "put":
    pos = strip_flags(args[1:])
    src = Path(pos[0])
    dst_rel = pos[1].lstrip("/")
    dst = CLOUD / dst_rel
    if src.is_dir():
        if os.environ.get("FAKE_GD_FAIL_DIR_PUT") == "1":
            print("Unexpected dir re-upload:", src, file=sys.stderr)
            sys.exit(1)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / src.name)
    sys.exit(0)

if cmd == "get":
    pos = strip_flags(args[1:])
    src_rel = pos[0].lstrip("/")
    dst = Path(pos[1])
    src = CLOUD / src_rel
    if not src.exists():
        sys.exit(1)
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for item in src.rglob("*"):
            rel = item.relative_to(src)
            target = dst / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
    else:
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / src.name)
    sys.exit(0)

if cmd == "rclone":
    sub = args[1]
    if sub == "check":
        if os.environ.get("FAKE_GD_FAIL_CHECK") == "1":
            print("Simulated rclone check mismatch!", file=sys.stderr)
            sys.exit(1)
        pos = strip_flags(args[2:])
        local_dir = Path(pos[0])
        remote_spec = pos[1].split("gdrive:", 1)[-1].lstrip("/")
        remote_dir = CLOUD / remote_spec
        if not remote_dir.is_dir():
            sys.exit(1)
        for f in local_dir.rglob("*"):
            if f.is_file():
                rf = remote_dir / f.relative_to(local_dir)
                if not rf.is_file() or rf.read_bytes() != f.read_bytes():
                    sys.exit(1)
        sys.exit(0)
    if sub == "cat":
        remote_spec = args[2].split("gdrive:", 1)[-1].lstrip("/")
        sys.stdout.write((CLOUD / remote_spec).read_text(encoding="utf-8"))
        sys.exit(0)

sys.exit(2)
"""
    bin_path.write_text(script, encoding="utf-8")
    bin_path.chmod(0o755)


def _make_ckpt(
    engine_dir: Path, name: str, payload: str, *, complete: bool = True
) -> Path:
    cdir = engine_dir / name
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "model.safetensors").write_text(payload, encoding="utf-8")
    if complete:
        (cdir / "config.json").write_text(
            '{"architectures": ["Qwen3"]}', encoding="utf-8"
        )
    return cdir


def _write_eval_json(ev_dir: Path, gs: int, cname: str, score: float) -> None:
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / f"globalstep{gs:05d}.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "online_eval_ran": True,
                "global_step": gs,
                "step_num": gs + 1,
                "checkpoint_name": cname,
                "metrics": {
                    "eval/reward_mean": score,
                    "eval/pass_frac": score,
                    "eval/strict_pass": round(score - 0.1, 4),
                    "train/reward_mean": round(score - 0.05, 4),
                },
            }
        ),
        encoding="utf-8",
    )


def test_checkpoint_staging_eval_gate_failure_guard_and_restore_roundtrip(
    tmp_path: Path,
):
    repo_root = Path(__file__).resolve().parents[1]
    sweeper = repo_root / "scripts/ailab/checkpoint_stage_sweeper.sh"
    daemon = repo_root / "scripts/ailab/ppo_gdrive_stage_daemon.sh"
    restore = repo_root / "scripts/ailab/ppo_gdrive_restore.sh"

    ppo_runs = tmp_path / "ppo-runs"
    staging = ppo_runs / "_gdrive_staging"
    state_dir = ppo_runs / "_gdrive_archive"
    cloud = tmp_path / "fake_gdrive_cloud"
    fake_gd = tmp_path / "gd"
    _write_fake_gd(fake_gd, cloud)

    study = "colbench-user-aware-ppo"
    arm = "colbench-m1-uacritic-userseq128-w20mem"
    run_root = ppo_runs / study / arm
    default_dir = run_root / "checkpoints" / "user" / study / arm / "default"
    critic_dir = run_root / "checkpoints" / "user" / study / arm / "critic"
    ev_dir = run_root / "evidence" / "online-eval"

    c10 = "epoch0epochstep9globalstep9"
    c20 = "epoch0epochstep19globalstep19"  # BEST (0.65)
    c30 = "epoch0epochstep29globalstep29"  # LATEST (0.60)
    c40_incomplete = "epoch0epochstep39globalstep39"  # Missing config.json!

    for role_dir, tag in ((default_dir, "actor"), (critic_dir, "critic")):
        _make_ckpt(role_dir, c10, f"{tag}-step10")
        _make_ckpt(role_dir, c20, f"{tag}-step20-best")
        _make_ckpt(role_dir, c30, f"{tag}-step30-latest")
        _make_ckpt(role_dir, c40_incomplete, f"{tag}-writing", complete=False)

    # --- Guard Check 0: Before ANY eval finishes (0 JSONs, even before ev_dir exists
    # when REQUIRE_EVAL_EVIDENCE=1, or when ev_dir is created empty at Step 0),
    # sweep-once MUST NOT stage c10/c20/c30! ---
    subprocess.run(
        ["bash", str(sweeper), "sweep-once", str(run_root)],
        env={
            **os.environ,
            "PPO_RUNS_ROOT": str(ppo_runs),
            "STAGING_ROOT": str(staging),
            "CHECKPOINT_KEEP": "2",
            "CHECKPOINT_KEEP_MODE": "best_latest",
            "BEST_METRIC": "eval/reward_mean",
            "REQUIRE_EVAL_EVIDENCE": "1",
        },
        check=True,
    )
    assert (default_dir / c10).is_dir(), (
        "Race regression: staged c10 before first async eval created evidence/online-eval!"
    )
    ev_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["bash", str(sweeper), "sweep-once", str(run_root)],
        env={
            **os.environ,
            "PPO_RUNS_ROOT": str(ppo_runs),
            "STAGING_ROOT": str(staging),
            "CHECKPOINT_KEEP": "2",
            "CHECKPOINT_KEEP_MODE": "best_latest",
            "BEST_METRIC": "eval/reward_mean",
        },
        check=True,
    )
    assert (default_dir / c10).is_dir(), (
        "Race regression: staged c10 when empty evidence/online-eval dir existed!"
    )

    # Write eval evidence ONLY for step 20 and step 30 first (step 10 eval NOT finished!).
    _write_eval_json(ev_dir, 19, c20, 0.65)
    _write_eval_json(ev_dir, 29, c30, 0.60)

    common_env = {
        **os.environ,
        "GD_BIN": str(fake_gd),
        "PPO_RUNS_ROOT": str(ppo_runs),
        "LOCAL_ROOT": str(ppo_runs),
        "STAGING_ROOT": str(staging),
        "STATE_DIR": str(state_dir),
        "REMOTE_ROOT": "research/multi-user-ppo/runs",
        "RESTORE_CMD_PATH": str(restore),
        "CHECKPOINT_KEEP": "2",
        "CHECKPOINT_KEEP_MODE": "best_latest",
        "BEST_METRIC": "eval/reward_mean",
    }

    # --- Guard Check 1: Un-evaluated step 10 and incomplete step 40 MUST NOT be staged! ---
    subprocess.run(
        ["bash", str(sweeper), "sweep-once", str(run_root)],
        env=common_env,
        check=True,
    )
    assert (default_dir / c10).is_dir(), (
        "Online-eval gate failed: moved step 10 before eval JSON!"
    )
    assert (critic_dir / c10).is_dir()
    assert (default_dir / c40_incomplete).is_dir(), (
        "Touched incomplete checkpoint without config.json!"
    )

    # Remove incomplete c40 and complete step 10's online eval JSON -> now step 10 must stage,
    # while step 20 (BEST=0.65) and step 30 (LATEST=0.60) stay on GPFS!
    for role_dir in (default_dir, critic_dir):
        for p in (role_dir / c40_incomplete).iterdir():
            p.unlink()
        (role_dir / c40_incomplete).rmdir()
    _write_eval_json(ev_dir, 9, c10, 0.48)

    subprocess.run(
        ["bash", str(sweeper), "sweep-once", str(run_root)],
        env=common_env,
        check=True,
    )
    assert not (default_dir / c10).exists()
    assert not (critic_dir / c10).exists()
    assert (default_dir / c20).is_dir() and (critic_dir / c20).is_dir()
    assert (default_dir / c30).is_dir() and (critic_dir / c30).is_dir()

    staged_def_10 = (
        staging / study / arm / "checkpoints" / "user" / study / arm / "default" / c10
    )
    staged_cri_10 = (
        staging / study / arm / "checkpoints" / "user" / study / arm / "critic" / c10
    )
    assert staged_def_10.is_dir() and staged_cri_10.is_dir()

    # --- Guard Check 2: Simulated rclone check failure MUST refuse local deletion! ---
    fail_res = subprocess.run(
        ["bash", str(daemon), "--once"],
        env={**common_env, "FAKE_GD_FAIL_CHECK": "1"},
        check=False,
    )
    assert fail_res.returncode != 0
    assert staged_def_10.is_dir(), (
        "Daemon deleted staged Actor ckpt despite failed rclone check!"
    )
    assert staged_cri_10.is_dir(), (
        "Daemon deleted staged Critic ckpt despite failed rclone check!"
    )

    # --- Normal Pass + Finalize: Uploads staged step 10 AND backs up in-place best/latest ---
    subprocess.run(
        ["bash", str(sweeper), "finalize", str(run_root)],
        env=common_env,
        check=True,
    )
    subprocess.run(
        ["bash", str(daemon), "--once"],
        env=common_env,
        check=True,
    )

    # Staged step 10 is freed from GPFS and replaced by .ARCHIVED breadcrumbs;
    # best (step 20) & latest (step 30) remain on GPFS AND exist in cloud!
    assert not staged_def_10.exists() and not staged_cri_10.exists()
    assert (default_dir / f".ARCHIVED_{c10}.txt").is_file()
    assert (critic_dir / f".ARCHIVED_{c10}.txt").is_file()
    assert (default_dir / c20).is_dir() and (default_dir / c30).is_dir()
    assert (critic_dir / c20).is_dir() and (critic_dir / c30).is_dir()

    readme = (run_root / "README.md").read_text(encoding="utf-8")
    assert "BEST" in readme and "LATEST" in readme
    assert "ON_GDRIVE" in readme and "ON_GPFS+GDRIVE" in readme
    assert "0.6500" in readme

    # --- Restore Round-Trip: Restore both Actor & Critic for step 10 from Drive ---
    subprocess.run(
        [
            "bash",
            str(restore),
            "--arm",
            f"{study}/{arm}",
            "--step",
            "10",
            "--with-critic",
        ],
        env=common_env,
        check=True,
    )
    assert (default_dir / c10 / "model.safetensors").read_text(
        encoding="utf-8"
    ) == "actor-step10"
    assert (critic_dir / c10 / "model.safetensors").read_text(
        encoding="utf-8"
    ) == "critic-step10"
    assert not (default_dir / f".ARCHIVED_{c10}.txt").exists()
    assert not (critic_dir / f".ARCHIVED_{c10}.txt").exists()


def test_asymmetric_critic_first_offload_and_actor_eval_hold(tmp_path: Path):
    """Offline-eval mode: Critics stage immediately as newer steps land, Actors wait for eval."""
    repo_root = Path(__file__).resolve().parents[1]
    sweeper = repo_root / "scripts/ailab/checkpoint_stage_sweeper.sh"
    daemon = repo_root / "scripts/ailab/ppo_gdrive_stage_daemon.sh"

    ppo_runs = tmp_path / "ppo-runs"
    staging = ppo_runs / "_gdrive_staging"
    state_dir = ppo_runs / "_gdrive_archive"
    cloud = tmp_path / "fake_gdrive_cloud"
    fake_gd = tmp_path / "gd"
    _write_fake_gd(fake_gd, cloud)

    study = "colbench-user-aware-ppo"
    arm = "colbench-m1-uacritic-emalen-w20mem"
    run_root = ppo_runs / study / arm
    default_dir = run_root / "checkpoints" / "root" / study / arm / "default"
    critic_dir = run_root / "checkpoints" / "root" / study / arm / "critic"

    c20 = "epoch0epochstep19globalstep19"
    c40 = "epoch0epochstep39globalstep39"
    for role_dir, tag in ((default_dir, "actor"), (critic_dir, "critic")):
        _make_ckpt(role_dir, c20, f"{tag}-step20")
        _make_ckpt(role_dir, c40, f"{tag}-step40")

    # Configure per-run .sweeper.env (same mechanism used to hot-patch live runs).
    (run_root / ".sweeper.env").write_text(
        "ACTOR_REQUIRE_EVAL_EVIDENCE=1\n"
        "CRITIC_REQUIRE_EVAL_EVIDENCE=0\n"
        "CRITIC_CHECKPOINT_KEEP=1\n",
        encoding="utf-8",
    )

    env = {
        **os.environ,
        "GD_BIN": str(fake_gd),
        "PPO_RUNS_ROOT": str(ppo_runs),
        "LOCAL_ROOT": str(ppo_runs),
        "STAGING_ROOT": str(staging),
        "STATE_DIR": str(state_dir),
        "REMOTE_ROOT": "research/multi-user-ppo/runs",
        "CHECKPOINT_KEEP": "2",
        "REQUIRE_EVAL_EVIDENCE": "0",
    }

    # During training (no eval JSONs yet): Critic c20 stages immediately, both Actors stay on GPFS!
    subprocess.run(
        ["bash", str(sweeper), "sweep-once", str(run_root)], env=env, check=True
    )
    assert (default_dir / c20).is_dir() and (default_dir / c40).is_dir()
    assert not (critic_dir / c20).exists()
    assert (critic_dir / c40).is_dir()

    # Finalize with CRITIC_CHECKPOINT_KEEP=0 moves remaining Critic c40 too, without COPY_ONLY on unevaluated Actors.
    (run_root / ".sweeper.env").write_text(
        "ACTOR_REQUIRE_EVAL_EVIDENCE=1\n"
        "CRITIC_REQUIRE_EVAL_EVIDENCE=0\n"
        "CRITIC_CHECKPOINT_KEEP=0\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["bash", str(sweeper), "finalize", str(run_root)], env=env, check=True
    )
    assert not (critic_dir / c40).exists()
    assert (default_dir / c20).is_dir() and (default_dir / c40).is_dir()
    assert list(staging.rglob("*.COPY_ONLY.json")) == []

    # Parallel daemon (--workers 2) uploads both Critic checkpoints and frees staging cleanly.
    subprocess.run(
        ["bash", str(daemon), "--once", "--workers", "2"], env=env, check=True
    )
    assert (critic_dir / f".ARCHIVED_{c20}.txt").is_file()
    assert (critic_dir / f".ARCHIVED_{c40}.txt").is_file()
    assert (default_dir / c20).is_dir() and (default_dir / c40).is_dir()


def test_prune_non_best_latest_keeps_only_seen3_best_and_latest(tmp_path: Path):
    """Post-eval pruning deletes non-best/latest steps and only queues best+latest to Drive."""
    from scripts.colbench.eval_colbench_arm_ckpts_4gpu import (
        prune_non_best_latest_checkpoints,
        write_curve_summary,
    )

    study = "colbench-user-aware-ppo"
    arm = "colbench-m1-uacritic-emalen-w20mem"
    run_root = tmp_path / study / arm
    default_dir = run_root / "checkpoints" / "root" / study / arm / "default"
    critic_dir = run_root / "checkpoints" / "root" / study / arm / "critic"
    ev_dir = run_root / "evidence" / "online-eval"

    c20 = "epoch0epochstep19globalstep19"
    c40 = "epoch0epochstep39globalstep39"  # BEST by 3-Seen macro (0.68)
    c60 = "epoch0epochstep59globalstep59"
    c80 = "epoch0epochstep79globalstep79"  # LATEST (0.62)
    for role_dir, tag in ((default_dir, "actor"), (critic_dir, "critic")):
        for cname in (c20, c40, c60, c80):
            _make_ckpt(role_dir, cname, f"{tag}-{cname}")

    _write_eval_json(ev_dir, 19, c20, 0.55)
    _write_eval_json(ev_dir, 39, c40, 0.68)
    _write_eval_json(ev_dir, 59, c60, 0.61)
    _write_eval_json(ev_dir, 79, c80, 0.62)

    summary = write_curve_summary(
        run_root, best_metric="eval/reward_mean", require_answer_format=False
    )
    assert summary["best_checkpoint"]["checkpoint_name"] == c40
    assert summary["latest_checkpoint"]["checkpoint_name"] == c80

    removed = prune_non_best_latest_checkpoints(run_root, summary)
    assert sorted(removed) == sorted(
        [f"default/{c20}", f"default/{c60}", f"critic/{c20}", f"critic/{c60}"]
    )
    for role_dir in (default_dir, critic_dir):
        assert not (role_dir / c20).exists()
        assert not (role_dir / c60).exists()
        assert (role_dir / c40).is_dir()
        assert (role_dir / c80).is_dir()


def test_evaluate_all_checkpoints_survives_poll_timeout_and_prunes(
    tmp_path: Path, monkeypatch
):
    """evaluate_all_checkpoints must not crash when a worker runs longer than poll_interval_sec."""
    import time

    from scripts.colbench import eval_colbench_arm_ckpts_4gpu as mod

    study = "colbench-user-aware-ppo"
    arm = "colbench-m1-uacritic-bal-w20mem"
    run_root = tmp_path / study / arm
    default_dir = run_root / "checkpoints" / "root" / study / arm / "default"
    critic_dir = run_root / "checkpoints" / "root" / study / arm / "critic"

    c20 = "epoch0epochstep19globalstep19"
    c40 = "epoch0epochstep39globalstep39"
    c60 = "epoch0epochstep59globalstep59"
    for role_dir, tag in ((default_dir, "actor"), (critic_dir, "critic")):
        for cname in (c20, c40, c60):
            _make_ckpt(role_dir, cname, f"{tag}-{cname}")

    scores = {c20: 0.50, c40: 0.72, c60: 0.65}

    monkeypatch.setattr(mod, "load_colbench_jsonl", lambda *a, **k: ([{"id": 0}], {}))

    def _fake_eval(**kwargs):
        time.sleep(0.08)  # > poll_interval_sec=0.02 -> exercises TimeoutError catch
        cname = Path(kwargs["checkpoint_path"]).name
        s = scores[cname]
        return {
            "wall_sec": 0.08,
            "metrics": {
                "eval/reward_mean": s,
                "eval/pass_frac": s,
                "eval/strict_pass": s - 0.1,
            },
        }

    monkeypatch.setattr(mod, "evaluate_seen_users_on_dedicated_server", _fake_eval)

    summary = mod.evaluate_all_checkpoints(
        run_root=run_root,
        policy_urls=["http://127.0.0.1:30091"],
        wait_final_globalstep=59,
        poll_interval_sec=0.02,
        best_metric="eval/reward_mean",
        prune_non_best_latest=True,
    )
    assert summary["best_checkpoint"]["checkpoint_name"] == c40
    assert summary["latest_checkpoint"]["checkpoint_name"] == c60
    assert not (default_dir / c20).exists()
    assert not (critic_dir / c20).exists()
    assert (default_dir / c40).is_dir() and (default_dir / c60).is_dir()
    assert (critic_dir / c40).is_dir() and (critic_dir / c60).is_dir()


def test_sweeper_ignores_online_eval_ran_false_stub(tmp_path: Path):
    """Save-stub JSON with status=completed & online_eval_ran=False must NOT satisfy eval gate."""
    repo_root = Path(__file__).resolve().parents[1]
    sweeper = repo_root / "scripts/ailab/checkpoint_stage_sweeper.sh"

    ppo_runs = tmp_path / "ppo-runs"
    staging = ppo_runs / "_gdrive_staging"
    study = "colbench-user-aware-ppo"
    arm = "colbench-m1-uacritic-emalen-w20mem"
    run_root = ppo_runs / study / arm
    default_dir = run_root / "checkpoints" / "root" / study / arm / "default"
    critic_dir = run_root / "checkpoints" / "root" / study / arm / "critic"
    ev_dir = run_root / "evidence" / "online-eval"
    ev_dir.mkdir(parents=True, exist_ok=True)

    ckpts = [
        (19, "epoch0epochstep19globalstep19"),
        (39, "epoch0epochstep39globalstep39"),
        (59, "epoch0epochstep59globalstep59"),
    ]
    for gs, cname in ckpts:
        _make_ckpt(default_dir, cname, f"actor-{gs}")
        _make_ckpt(critic_dir, cname, f"critic-{gs}")
        (ev_dir / f"globalstep{gs:05d}.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "online_eval_enabled": False,
                    "online_eval_ran": False,
                    "global_step": gs,
                    "step_num": gs + 1,
                    "checkpoint_name": cname,
                    "metrics": {"train/reward_mean": 0.5},
                }
            ),
            encoding="utf-8",
        )

    subprocess.run(
        ["bash", str(sweeper), "sweep-once", str(run_root)],
        env={
            **os.environ,
            "PPO_RUNS_ROOT": str(ppo_runs),
            "STAGING_ROOT": str(staging),
            "CHECKPOINT_KEEP": "2",
            "REQUIRE_EVAL_EVIDENCE": "1",
        },
        check=True,
    )
    for _, cname in ckpts:
        assert (default_dir / cname).is_dir(), (
            f"Sweeper staged {cname} despite online_eval_ran=False!"
        )
        assert (critic_dir / cname).is_dir()
    assert not list(staging.rglob("*.READY.json"))


def test_finalize_move_inplace_fast_path_dedup_failure_guard_and_restore(
    tmp_path: Path,
):
    """End-to-end test for race-free post-eval finalize-move (fast path, dedup, failure guard, restore)."""
    repo_root = Path(__file__).resolve().parents[1]
    sweeper = repo_root / "scripts/ailab/checkpoint_stage_sweeper.sh"
    daemon = repo_root / "scripts/ailab/ppo_gdrive_stage_daemon.sh"
    restore = repo_root / "scripts/ailab/ppo_gdrive_restore.sh"

    ppo_runs = tmp_path / "ppo-runs"
    staging = ppo_runs / "_gdrive_staging"
    state_dir = ppo_runs / "_gdrive_archive"
    cloud = tmp_path / "fake_gdrive_cloud"
    fake_gd = tmp_path / "gd"
    _write_fake_gd(fake_gd, cloud)

    study = "colbench-user-aware-ppo"
    arm = "colbench-vapo-3user-w30-fmt"
    run_root = ppo_runs / study / arm
    default_dir = run_root / "checkpoints" / "root" / study / arm / "default"
    critic_dir = run_root / "checkpoints" / "root" / study / arm / "critic"

    c140 = "epoch1epochstep61globalstep139"  # already synced via Stage-1 COPY_ONLY
    c160 = "epoch2epochstep3globalstep159"  # still pending COPY_ONLY when Stage-2 ends
    _make_ckpt(default_dir, c140, "actor-140-best")
    _make_ckpt(default_dir, c160, "actor-160-latest")
    _make_ckpt(critic_dir, c160, "critic-160-latest")

    common_env = {
        **os.environ,
        "GD_BIN": str(fake_gd),
        "PPO_RUNS_ROOT": str(ppo_runs),
        "LOCAL_ROOT": str(ppo_runs),
        "STAGING_ROOT": str(staging),
        "STATE_DIR": str(state_dir),
        "REMOTE_ROOT": "research/multi-user-ppo/runs",
        "RESTORE_CMD_PATH": str(restore),
        "REQUIRE_EVAL_EVIDENCE": "0",
    }

    # 1. Stage-1 emits COPY_ONLY and daemon uploads ONLY c140 first (simulate partial overlap)
    subprocess.run(
        ["bash", str(sweeper), "finalize", str(run_root)], env=common_env, check=True
    )
    # Remove c160 manifests temporarily so daemon only syncs c140 in this pass
    c160_manifests = [p for p in staging.rglob("*.COPY_ONLY.json") if c160 in p.name]
    assert len(c160_manifests) == 2
    saved_c160 = [(p, p.read_text(encoding="utf-8")) for p in c160_manifests]
    for p, _ in saved_c160:
        p.unlink()

    subprocess.run(["bash", str(daemon), "--once"], env=common_env, check=True)
    assert (default_dir / f".SYNCED_GDRIVE_{c140}.txt").is_file()
    assert (default_dir / c140).is_dir()

    # Re-create c160 COPY_ONLY manifests (simulating Stage-1 COPY_ONLY still in queue when Stage-2 ends)
    for p, txt in saved_c160:
        p.write_text(txt, encoding="utf-8")

    # 2. Stage-2 finishes -> finalize-move queues MOVE_INPLACE for all 3 retained checkpoints
    subprocess.run(
        ["bash", str(sweeper), "finalize-move", str(run_root)],
        env=common_env,
        check=True,
    )
    move_manifests = sorted(staging.rglob("*.MOVE_INPLACE.json"))
    assert len(move_manifests) == 3

    # 3. Failure guard: simulated rclone check failure MUST refuse to delete any local dir
    fail_res = subprocess.run(
        ["bash", str(daemon), "--once"],
        env={**common_env, "FAKE_GD_FAIL_CHECK": "1"},
        check=False,
    )
    assert fail_res.returncode != 0
    assert (default_dir / c140).is_dir()
    assert (default_dir / c160).is_dir()
    assert (critic_dir / c160).is_dir()

    # 4. Fast path test on c140: forbid directory re-upload (FAKE_GD_FAIL_DIR_PUT=1);
    # keep only c140 MOVE_INPLACE manifest to prove fast-check deletes without re-uploading!
    c160_move = [p for p in staging.rglob("*.MOVE_INPLACE.json") if c160 in p.name]
    saved_c160_move = [(p, p.read_text(encoding="utf-8")) for p in c160_move]
    for p, _ in saved_c160_move:
        p.unlink()
    subprocess.run(
        ["bash", str(daemon), "--once"],
        env={**common_env, "FAKE_GD_FAIL_DIR_PUT": "1"},
        check=True,
    )
    assert not (default_dir / c140).exists()
    assert not (default_dir / f".SYNCED_GDRIVE_{c140}.txt").exists()
    assert (default_dir / f".ARCHIVED_{c140}.txt").is_file()

    # 5. Dedup + full upload path on c160 (both COPY_ONLY and MOVE_INPLACE present)
    for p, txt in saved_c160_move:
        p.write_text(txt, encoding="utf-8")
    subprocess.run(["bash", str(daemon), "--once"], env=common_env, check=True)
    assert not (default_dir / c160).exists()
    assert not (critic_dir / c160).exists()
    assert (default_dir / f".ARCHIVED_{c160}.txt").is_file()
    assert (critic_dir / f".ARCHIVED_{c160}.txt").is_file()
    assert not list(staging.rglob("*.json"))

    # 6. Restore roundtrip verifies MD5 + SHA256 and clears breadcrumbs
    subprocess.run(
        [
            "bash",
            str(restore),
            "--arm",
            f"{study}/{arm}",
            "--step",
            "160",
            "--with-critic",
        ],
        env=common_env,
        check=True,
    )
    assert (default_dir / c160 / "model.safetensors").read_text(
        encoding="utf-8"
    ) == "actor-160-latest"
    assert (critic_dir / c160 / "model.safetensors").read_text(
        encoding="utf-8"
    ) == "critic-160-latest"
    assert not (default_dir / f".ARCHIVED_{c160}.txt").exists()
    assert not (critic_dir / f".ARCHIVED_{c160}.txt").exists()


def test_finalize_move_skips_warmup_arms(tmp_path: Path):
    """finalize-move must never queue deletion for warmup-* or mixed-warmup-* runs."""
    repo_root = Path(__file__).resolve().parents[1]
    sweeper = repo_root / "scripts/ailab/checkpoint_stage_sweeper.sh"
    ppo_runs = tmp_path / "ppo-runs"
    staging = ppo_runs / "_gdrive_staging"

    for study, arm in (
        ("colbench-user-aware-ppo", "warmup-vapo-3user-colbench-s30-fmt"),
        ("user-aware-ppo", "mixed-warmup-uacritic-3user-s30"),
    ):
        run_root = ppo_runs / study / arm
        critic_dir = run_root / "checkpoints" / "root" / study / arm / "critic"
        _make_ckpt(critic_dir, "epoch0epochstep29globalstep29", "warmup-critic")
        subprocess.run(
            ["bash", str(sweeper), "finalize-move", str(run_root)],
            env={
                **os.environ,
                "PPO_RUNS_ROOT": str(ppo_runs),
                "STAGING_ROOT": str(staging),
                "REQUIRE_EVAL_EVIDENCE": "0",
            },
            check=True,
        )
        assert (critic_dir / "epoch0epochstep29globalstep29").is_dir()
    assert not list(staging.rglob("*.MOVE_INPLACE.json"))


def test_post_eval_archive_mode_in_submit_scripts():
    """Submit scripts validate --post-eval-archive-mode and pass --archive-mode to unseen eval."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel_sh in (
        "scripts/colbench/submit_colbench_vapo_4gpu_rjob.sh",
        "scripts/colbench/submit_colbench_4gpu_rjob.sh",
        "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh",
    ):
        subprocess.run(["bash", "-n", str(repo_root / rel_sh)], check=True)

    # Verify default move and explicit copy_only / none in dry-run output
    for mode in ("move", "copy_only", "none"):
        out_vapo = subprocess.check_output(
            [
                "bash",
                str(repo_root / "scripts/colbench/submit_colbench_vapo_4gpu_rjob.sh"),
                "--arm",
                "3user_ensemble",
                "--post-eval-archive-mode",
                mode,
                "--dry-run",
            ],
            text=True,
        )
        assert f"archive_mode={mode}" in out_vapo

        out_tau2 = subprocess.check_output(
            [
                "bash",
                str(repo_root / "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh"),
                "--domain",
                "retail",
                "--post-eval-archive-mode",
                mode,
                "--dry-run",
            ],
            text=True,
        )
        assert f"archive_mode={mode}" in out_tau2

    bad = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/colbench/submit_colbench_vapo_4gpu_rjob.sh"),
            "--arm",
            "3user_ensemble",
            "--post-eval-archive-mode",
            "bogus",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
