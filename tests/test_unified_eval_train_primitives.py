# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified eval/train primitives (1/2/3/4/8 GPUs, selectable Judge, τ² pruning)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.benchmark.eval import eval_unseen_crossfamily as uc
from scripts.colbench import eval_colbench_arm_unseen as cb_unseen
from scripts.eval import prune_tau2_ckpts_best_latest as tau2_prune

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_plan_eval_layout_local_8b_1gpu_and_2gpu():
    all_users = uc.UNSEEN_USER_ORDER + uc.EXTRA3_USER_ORDER + uc.SEEN_USER_ORDER

    lay1 = uc.plan_eval_layout("local-8b", [0], user_order=all_users)
    assert lay1["serial_1gpu"] is True
    assert lay1["judge_slot"]["gpu"] == 0
    for u, plan in lay1["serial_user_plans"].items():
        tot = plan["user_mem"] + plan["judge_mem"] + plan["policy_mem"]
        assert tot <= 0.91, f"1-GPU local-8b VRAM too tight for {u}: {tot}"
        assert plan["judge_mem"] >= 0.18

    lay2 = uc.plan_eval_layout("local-8b", [0, 1], user_order=all_users)
    assert lay2["serial_by_user"] is True
    assert lay2["judge_slot"]["gpu"] == 0
    for u, plan in lay2["serial_user_plans"].items():
        if plan.get("judge_on_policy_gpu"):
            assert u == "glm-4.7-flash"
            assert plan["user_mem"] <= 0.80
            assert plan["judge_mem"] + plan["policy_mem"] <= 0.88
        else:
            assert plan["user_mem"] + plan["judge_mem"] <= 0.88
            assert plan["policy_mem"] == 0.80


def test_plan_eval_layout_3gpu_and_4gpu_with_port_offset():
    seen = uc.SEEN_USER_ORDER
    unseen4 = ("ministral-3-3b", "gemma-4-e4b", "gemma-4-12b", "glm-4.7-flash")

    lay4_ext = uc.plan_eval_layout("external", [0, 1, 2, 3], user_order=seen)
    assert lay4_ext["serial_by_user"] is False
    assert lay4_ext["policy_gpu"] == 1
    assert lay4_ext["policy_gpus"] == [1, 2, 3]
    assert lay4_ext["policy_ports"] == [22020, 22030, 22040]
    assert lay4_ext["judge_slot"] is None
    assert sorted(lay4_ext["user_slots"]) == [0]
    assert sum(frac for _, frac, _ in lay4_ext["user_slots"][0]) <= 0.87
    assert {u for items in lay4_ext["user_slots"].values() for u, _, _ in items} == set(
        seen
    )
    # Verify sequential SGLang free-VRAM conversion gives >=23 GiB to the 3rd 4B server:
    prior = 0.0
    seq_fracs = []
    for _, cfrac, _ in lay4_ext["user_slots"][0]:
        seq_fracs.append(uc.card_to_sequential_sglang_fraction(cfrac, prior))
        prior += cfrac
    assert seq_fracs == [0.45, 0.40, 0.52]

    lay4_seen_fp8 = uc.plan_eval_layout("local-fp8", [0, 1, 2, 3], user_order=seen)
    assert sorted(lay4_seen_fp8["user_slots"]) == [0]
    assert lay4_seen_fp8["judge_slot"]["gpu"] == 1
    assert lay4_seen_fp8["policy_gpus"] == [2, 3]

    lay4_unseen_ext = uc.plan_eval_layout("external", [0, 1, 2, 3], user_order=unseen4)
    assert sorted(lay4_unseen_ext["user_slots"]) == [0, 1]
    assert lay4_unseen_ext["policy_gpus"] == [2, 3]
    assert {
        u for items in lay4_unseen_ext["user_slots"].values() for u, _, _ in items
    } == set(unseen4)
    for g, items in lay4_unseen_ext["user_slots"].items():
        assert sum(frac for _, frac, _ in items) <= 0.87, f"GPU {g} over budget"

    lay4_8b = uc.plan_eval_layout(
        "local-8b", [4, 5, 6, 7], user_order=unseen4, port_offset=4000
    )
    assert lay4_8b["policy_gpu"] == 7
    assert lay4_8b["judge_slot"]["gpu"] == 6
    assert lay4_8b["judge_slot"]["port"] == 35010
    assert lay4_8b["policy_port"] == 26020
    assert lay4_8b["judge_proxy_port"] == 34099
    assert sorted(lay4_8b["user_slots"]) == [4, 5]
    assert {u for items in lay4_8b["user_slots"].values() for u, _, _ in items} == set(
        unseen4
    )
    for g, items in lay4_8b["user_slots"].items():
        assert sum(frac for _, frac, _ in items) <= 0.87, f"GPU {g} over budget"

    lay3_8b = uc.plan_eval_layout("local-8b", [0, 1, 2], user_order=seen)
    assert lay3_8b["judge_slot"]["gpu"] == 0
    assert lay3_8b["policy_gpu"] == 2
    assert {u for items in lay3_8b["user_slots"].values() for u, _, _ in items} == set(
        seen
    )

    with pytest.raises(ValueError, match="Unsupported judge_mode"):
        uc.plan_eval_layout("invalid-judge", [0, 1])


def test_judge_disable_thinking_and_nb_yaml_for_llama_8b(tmp_path):
    assert uc.judge_requires_disable_thinking("local-fp8") is True
    assert (
        uc.judge_requires_disable_thinking("external", "Qwen/Qwen3.8-27B-BF16") is True
    )
    assert uc.judge_requires_disable_thinking("local-8b") is False
    assert (
        uc.judge_requires_disable_thinking(
            "external", "meta-llama/Llama-3.1-8B-Instruct"
        )
        is False
    )

    cfg = tmp_path / "models_llama8b.yaml"
    specs = uc.get_unseen_user_specs()
    uc.write_unseen_nb_models_yaml(
        cfg,
        "test-ckpt",
        22020,
        {"ministral-3-3b": specs["ministral-3-3b"]},
        "http://127.0.0.1:30099",
        uc.LOCAL_8B_JUDGE_MODEL,
        user_order=("ministral-3-3b",),
        judge_disable_thinking=False,
    )
    judge_block = cfg.read_text().split("name: gpt-4o-mini")[1]
    assert uc.LOCAL_8B_JUDGE_MODEL in judge_block
    assert "enable_thinking" not in judge_block


def test_colbench_unseen_waves_for_1_2_3_user_gpus():
    unseen5 = (
        "ministral-3-3b",
        "gemma-4-e4b",
        "glm-4.7-flash",
        "glm-4.6v-flash",
        "gemma-4-12b",
    )
    assert cb_unseen.plan_unseen_user_gpu_waves(unseen5, [0]) == []

    waves2 = cb_unseen.plan_unseen_user_gpu_waves(unseen5, [0, 1])
    assert len(waves2) == 2
    assigned2 = [u for w in waves2 for items in w.values() for u, _, _ in items]
    assert set(assigned2) == set(unseen5)
    for w in waves2:
        for g, items in w.items():
            assert sum(mem for _, mem, _ in items) <= 0.85, f"Wave GPU {g} over budget"

    waves3 = cb_unseen.plan_unseen_user_gpu_waves(unseen5, [0, 1, 2])
    assert len(waves3) == 1
    assigned3 = [u for items in waves3[0].values() for u, _, _ in items]
    assert set(assigned3) == set(unseen5)


def test_prune_tau2_ckpts_best_latest_enforces_completeness_and_prunes(tmp_path):
    arm = "mixed-m1-uacritic-emalen-w30mem"
    run_root = tmp_path / "ppo-runs" / "user-aware-ppo" / arm
    tau2_out = tmp_path / "eval-runs" / "tau2"
    seen_users = ("qwen3-4b", "qwen35-4b", "qwen38-27b")

    steps = [(19, 20, 0.20), (39, 40, 0.45), (59, 60, 0.35), (79, 80, 0.30)]
    for gs, step_num, score in steps:
        cname = f"epoch0epochstep{gs}globalstep{gs}"
        for eng in ("default", "critic"):
            d = run_root / "checkpoints" / "root" / "exp" / arm / eng / cname
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}")
        if step_num != 80:
            for u in seen_users:
                cell = tau2_out / f"{arm}-step{step_num}__{u}"
                cell.mkdir(parents=True)
                (cell / "summary.json").write_text(
                    json.dumps(
                        {
                            "status": "complete",
                            "by_domain": {
                                "airline": {"pass1_mean": score - 0.05},
                                "retail": {"pass1_mean": score + 0.05},
                            },
                            "official": {"overall": {"avg_reward": score}},
                        }
                    )
                )
    rec_dir = run_root / "checkpoints" / "root" / "exp" / arm / "recover_checkpoint"
    rec_dir.mkdir(parents=True)
    (rec_dir / "state.pt").write_text("dummy")

    # Guard must fail before step80 completes!
    incomplete_summary = tau2_prune.build_tau2_curve_summary(
        run_root, tau2_out, seen_users=seen_users
    )
    assert incomplete_summary["all_steps_complete"] is False
    with pytest.raises(RuntimeError, match="Refusing to prune"):
        tau2_prune.prune_non_best_latest_checkpoints(run_root, incomplete_summary)

    # Complete step80 and run prune
    for u in seen_users:
        cell = tau2_out / f"{arm}-step80__{u}"
        cell.mkdir(parents=True)
        (cell / "summary.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "by_domain": {
                        "airline": {"pass1_mean": 0.25},
                        "retail": {"pass1_mean": 0.35},
                    },
                    "official": {"overall": {"avg_reward": 0.30}},
                }
            )
        )

    summary = tau2_prune.build_tau2_curve_summary(
        run_root, tau2_out, seen_users=seen_users
    )
    assert summary["all_steps_complete"] is True
    assert summary["best_checkpoint"]["step_num"] == 40
    assert summary["latest_checkpoint"]["step_num"] == 80
    assert summary["selected_ckpt_names"] == [f"{arm}-step40", f"{arm}-step80"]

    tau2_prune.write_curve_summary_files(run_root, summary)
    res = tau2_prune.prune_non_best_latest_checkpoints(
        run_root, summary, prune_recover=True
    )
    assert len(res["kept"]) == 4  # 2 steps x (default + critic)
    assert len(res["deleted"]) == 5  # 2 pruned steps x 2 engines + recover_checkpoint
    assert not rec_dir.exists()
    assert (run_root / "eval_curve_summary.json").is_file()
    assert (run_root / "eval_curve_summary.md").is_file()


def test_prune_tau2_retail_only_best_metric_ignores_untrained_airline_noise(tmp_path):
    arm = "retail-grpo-3user-groupmixed-qwen3-8b"
    run_root = tmp_path / "ppo-runs" / "user-aware-ppo" / arm
    tau2_out = tmp_path / "eval-runs" / "tau2"
    seen_users = ("qwen3-4b", "qwen35-4b", "qwen38-27b")

    # Step 60 has higher overall score solely from lucky untrained Airline (0.190),
    # whereas Step 80 has higher trained Retail score (0.467 vs 0.448).
    curve = [
        (59, 60, 0.190, 0.448, 0.362),
        (79, 80, 0.150, 0.467, 0.361),
        (119, 120, 0.140, 0.440, 0.340),
    ]
    for gs, step_num, air, ret, overall in curve:
        cname = f"epoch0epochstep{gs}globalstep{gs}"
        d = run_root / "checkpoints" / "root" / "exp" / arm / "default" / cname
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        for u in seen_users:
            cell = tau2_out / f"{arm}-step{step_num}__{u}"
            cell.mkdir(parents=True)
            (cell / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "by_domain": {
                            "airline": {"pass1_mean": air},
                            "retail": {"pass1_mean": ret},
                        },
                        "official": {"overall": {"avg_reward": overall}},
                    }
                )
            )
    (run_root / "config.yaml").write_text("domains:\n  - retail\n", encoding="utf-8")

    s_all = tau2_prune.build_tau2_curve_summary(
        run_root, tau2_out, seen_users=seen_users, best_metric="all"
    )
    assert s_all["best_metric"] == "all"
    assert s_all["best_checkpoint"]["step_num"] == 60

    s_auto = tau2_prune.build_tau2_curve_summary(
        run_root, tau2_out, seen_users=seen_users, best_metric="auto"
    )
    assert s_auto["best_metric"] == "retail"
    assert s_auto["best_checkpoint"]["step_num"] == 80
    assert s_auto["selected_ckpt_names"] == [f"{arm}-step80", f"{arm}-step120"]
    tau2_prune.write_curve_summary_files(run_root, s_auto)
    assert "Best checkpoint (Seen-3 Macro Retail):" in (
        run_root / "eval_curve_summary.md"
    ).read_text(encoding="utf-8")


def test_prune_tau2_print_selected_ckpts_keeps_stdout_clean_during_finalize(
    tmp_path, monkeypatch
):
    arm = "retail-m1-uacritic-turnsqrt64-nowarm"
    run_root = tmp_path / "ppo-runs" / "user-aware-ppo" / arm
    tau2_out = tmp_path / "eval-runs" / "tau2"
    seen_users = ("qwen3-4b", "qwen35-4b", "qwen38-27b")

    for gs, step_num, score in [(59, 60, 0.33), (119, 120, 0.31)]:
        cname = f"epoch0epochstep{gs}globalstep{gs}"
        d = run_root / "checkpoints" / "root" / "exp" / arm / "default" / cname
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        for u in seen_users:
            cell = tau2_out / f"{arm}-step{step_num}__{u}"
            cell.mkdir(parents=True)
            (cell / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "by_domain": {
                            "airline": {"pass1_mean": score - 0.1},
                            "retail": {"pass1_mean": score + 0.1},
                        },
                        "official": {"overall": {"avg_reward": score}},
                    }
                )
            )

    fake_repo = tmp_path / "fake_repo"
    sweeper = fake_repo / "scripts" / "ailab" / "checkpoint_stage_sweeper.sh"
    sweeper.parent.mkdir(parents=True)
    sweeper.write_text(
        "#!/usr/bin/env bash\n"
        "echo '[stage-sweeper] QUEUED COPY_ONLY (critic): epoch23epochstep4globalstep119'\n"
        "echo '[stage-sweeper] finalize done'\n",
        encoding="utf-8",
    )
    sweeper.chmod(0o755)
    monkeypatch.setattr(tau2_prune, "REPO_ROOT", fake_repo)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from scripts.eval import prune_tau2_ckpts_best_latest as m; "
                f"m.REPO_ROOT = Path({str(fake_repo)!r}); "
                f"m.main(['--run-root', {str(run_root)!r}, '--tau2-out', {str(tau2_out)!r}, "
                "'--finalize-staging', '--print-selected-ckpts'])"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == f"{arm}-step60,{arm}-step120"
    assert "[stage-sweeper] QUEUED COPY_ONLY" in proc.stderr


@pytest.mark.parametrize(
    "cmd",
    [
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_tau2_nb_eval.sh"),
            "--gpus",
            "1",
            "--judge-mode",
            "local-8b",
            "--mode",
            "ckpt",
            "--ckpts",
            "base-sft-step0",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_tau2_nb_eval.sh"),
            "--gpus",
            "4",
            "--judge-mode",
            "local-fp8",
            "--mode",
            "custom",
            "--ckpts",
            "base-sft-step0",
            "--users",
            "qwen3-4b,qwen35-4b,qwen38-27b",
            "--out-root",
            "/tmp/test-eval-out",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_tau2_nb_eval.sh"),
            "--gpus",
            "8",
            "--judge-mode",
            "external",
            "--mode",
            "ckpt",
            "--ckpts",
            "base-sft-step0,retail-m1-uacritic-bal-step120",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_colbench_eval.sh"),
            "--gpus",
            "1",
            "--user-pool",
            "unseen5",
            "--ckpts",
            "base-sft-step0",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_colbench_eval.sh"),
            "--gpus",
            "3",
            "--stage",
            "both",
            "--arm",
            "colbench-base-1user-27b-whiten",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_colbench_eval.sh"),
            "--gpus",
            "4",
            "--stage",
            "unseen",
            "--arm",
            "colbench-base-3user-whiten",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/train/submit_colbench_train.sh"),
            "--arm",
            "1user_whiten",
            "--checkpoint-every",
            "20",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
            "--domain",
            "mixed",
            "--arm",
            "uacritic_emalen",
            "--judge-mode",
            "local-8b",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
            "--domain",
            "retail",
            "--arm",
            "grpo_3user_groupmixed",
            "--judge-mode",
            "external",
            "--dry-run",
        ],
    ],
)
def test_unified_submit_scripts_dry_run_succeeds(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"FAILED {cmd}:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "[PLAN]" in proc.stdout


@pytest.mark.parametrize(
    "bad_cmd",
    [
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_tau2_nb_eval.sh"),
            "--gpus",
            "5",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_tau2_nb_eval.sh"),
            "--judge-mode",
            "bogus",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_colbench_eval.sh"),
            "--gpus",
            "5",
            "--dry-run",
        ],
        [
            "bash",
            str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
            "--domain",
            "telecom",
            "--dry-run",
        ],
    ],
)
def test_unified_submit_scripts_reject_invalid_args(bad_cmd):
    proc = subprocess.run(bad_cmd, capture_output=True, text=True, check=False)
    assert proc.returncode != 0


def test_watch_handoff_rjob_unseen_mode_guard_and_trigger(tmp_path):
    run_root = tmp_path / "arm"
    run_root.mkdir()
    fake_rjob = tmp_path / "fake_rjob.sh"
    fake_rjob.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$4" == "old-job" ]]; then\n'
        '  echo "rjob old-job: Running"\n'
        "else\n"
        '  echo "rjob new-job: Inqueue"\n'
        "fi\n",
        encoding="utf-8",
    )
    fake_rjob.chmod(0o755)
    watcher = str(REPO_ROOT / "scripts/colbench/watch_handoff_rjob.sh")
    env = {"PATH": "/usr/bin:/bin", "RJOB_BIN": str(fake_rjob)}

    # Before unseen_eval_summary.json is complete, watcher must wait (not trigger).
    (run_root / "unseen_eval_summary.json").write_text(
        json.dumps({"complete": False, "checkpoints": []}), encoding="utf-8"
    )
    p1 = subprocess.run(
        [
            "bash",
            watcher,
            "--ready-mode",
            "unseen",
            "--run-root",
            str(run_root),
            "--old-job",
            "old-job",
            "--new-job",
            "new-job",
            "--settle-sec",
            "0",
            "--once",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0
    assert "Waiting (ready=0 unseen_complete=0" in p1.stdout

    # Once complete=True, watcher must trigger handoff in dry-run.
    (run_root / "unseen_eval_summary.json").write_text(
        json.dumps(
            {
                "complete": True,
                "checkpoints": [{"completed_users": 5, "total_users": 5}],
            }
        ),
        encoding="utf-8",
    )
    p2 = subprocess.run(
        [
            "bash",
            watcher,
            "--ready-mode",
            "unseen",
            "--run-root",
            str(run_root),
            "--old-job",
            "old-job",
            "--new-job",
            "new-job",
            "--settle-sec",
            "0",
            "--once",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0
    assert "[DRY-RUN] Would stop old-job and hand off to new-job" in p2.stdout


def test_all_unified_launchers_default_non_privileged(tmp_path: Path):
    """All unified train/eval launchers must default to non-privileged Volcano GPU isolation."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rjob_stub = fake_bin / "rjob"
    rjob_stub.write_text(
        "#!/usr/bin/env bash\nprintf '%s\\n' \"$*\"\n", encoding="utf-8"
    )
    rjob_stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")

    cases = [
        [
            str(REPO_ROOT / "scripts/train/submit_colbench_train.sh"),
            "--arm",
            "uacritic_turn_mean_nowarm",
            "--dry-run",
        ],
        [
            str(REPO_ROOT / "scripts/train/submit_colbench_train.sh"),
            "--arm",
            "3user_whiten",
            "--node-tag",
            "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
            "--dry-run",
        ],
        [
            str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
            "--domain",
            "mixed",
            "--arm",
            "uacritic_bal",
            "--dry-run",
        ],
        [
            str(REPO_ROOT / "scripts/eval/submit_colbench_eval.sh"),
            "--gpus",
            "4",
            "--node-tag",
            "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
            "--dry-run",
        ],
        [
            str(REPO_ROOT / "scripts/eval/submit_tau2_nb_eval.sh"),
            "--gpus",
            "2",
            "--node-tag",
            "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
            "--dry-run",
        ],
    ]
    for cmd in cases:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{cmd} failed: {res.stderr}\n{res.stdout}"
        assert "--privileged true" not in res.stdout, (
            f"Unexpected --privileged true in default launch for {cmd}"
        )
        assert (
            'if [[ "0" -eq 0 ]]; then' in res.stdout
            or 'if [[ "0" == "0" ]]; then' in res.stdout
        )

    # Positive control: explicit --privileged 1 must still emit --privileged true.
    opt_in = subprocess.run(
        [
            str(REPO_ROOT / "scripts/train/submit_colbench_train.sh"),
            "--arm",
            "3user_whiten",
            "--privileged",
            "1",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert opt_in.returncode == 0, opt_in.stderr
    assert "--privileged true" in opt_in.stdout


def test_plan_eval_layout_6gpu_multi_policy_and_rejects_5gpu():
    seen3 = uc.SEEN_USER_ORDER
    unseen4 = ("ministral-3-3b", "gemma-4-e4b", "gemma-4-12b", "glm-4.7-flash")

    # 1. Negative check: 5 GPUs is invalid.
    with pytest.raises(ValueError, match="Expected 1, 2, 3, 4, or 6 GPUs"):
        uc.plan_eval_layout("local-fp8", [0, 1, 2, 3, 4], user_order=seen3)

    # 2. Seen-3 on 6 GPUs (external vs local-fp8 vs local-8b) -> 3 concurrent Policy GPUs!
    for jmode in ("external", "local-fp8", "local-8b"):
        lay_seen = uc.plan_eval_layout(jmode, [0, 1, 2, 3, 4, 5], user_order=seen3)
        assert lay_seen["serial_by_user"] is False
        assert lay_seen["policy_gpus"] == [3, 4, 5]
        assert lay_seen["policy_ports"] == [22020, 22030, 22040]
        assert {
            u for items in lay_seen["user_slots"].values() for u, _, _ in items
        } == set(seen3)
        used_gpus = set(lay_seen["user_slots"]) | set(lay_seen["policy_gpus"])
        if lay_seen["judge_slot"] is not None:
            used_gpus.add(lay_seen["judge_slot"]["gpu"])
        assert used_gpus == {0, 1, 2, 3, 4, 5}
        for g, items in lay_seen["user_slots"].items():
            assert sum(frac for _, frac, _ in items) <= 0.87, f"GPU {g} over budget"

    # 3. Unseen-4 on 6 GPUs (external vs local-fp8 vs local-8b) -> 2 concurrent Policy GPUs!
    for jmode in ("external", "local-fp8", "local-8b"):
        lay_unseen = uc.plan_eval_layout(jmode, [2, 3, 4, 5, 6, 7], user_order=unseen4)
        assert lay_unseen["serial_by_user"] is False
        assert lay_unseen["policy_gpus"] == [6, 7]
        assert lay_unseen["policy_ports"] == [22020, 22030]
        assert {
            u for items in lay_unseen["user_slots"].values() for u, _, _ in items
        } == set(unseen4)
        used_gpus = set(lay_unseen["user_slots"]) | set(lay_unseen["policy_gpus"])
        if lay_unseen["judge_slot"] is not None:
            used_gpus.add(lay_unseen["judge_slot"]["gpu"])
        assert used_gpus == {2, 3, 4, 5, 6, 7}
        for g, items in lay_unseen["user_slots"].items():
            assert sum(frac for _, frac, _ in items) <= 0.87, f"GPU {g} over budget"


def test_per_user_out_roots_max_tokens_map_and_summary_json(tmp_path: Path):
    mt_map = uc.parse_user_max_tokens_map("glm-4.7-flash:512, gemma-4-12b=1024")
    assert mt_map == {"glm-4.7-flash": 512, "gemma-4-12b": 1024}
    with pytest.raises(ValueError, match="Invalid --user-max-tokens-map"):
        uc.parse_user_max_tokens_map("glm-4.7-flash:0")

    r_batch1 = tmp_path / "batch1"
    r_extra3 = tmp_path / "extra3"
    r_glm = tmp_path / "glm"
    roots = uc.parse_user_out_roots(
        f"ministral-3-3b={r_batch1},gemma-4-e4b={r_batch1},gemma-4-12b={r_extra3},glm-4.7-flash={r_glm}"
    )
    unseen4 = ("ministral-3-3b", "gemma-4-e4b", "gemma-4-12b", "glm-4.7-flash")
    ckpt_name = "retail-m1-uacritic-turnsqrt64-nowarm-step120"
    scores = {
        "ministral-3-3b": 0.40,
        "gemma-4-e4b": 0.60,
        "gemma-4-12b": 0.70,
        "glm-4.7-flash": 0.50,
    }
    for u, sc in scores.items():
        cell = roots[u] / "tau2" / f"{ckpt_name}__{u}"
        cell.mkdir(parents=True)
        (cell / "summary.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "by_domain": {
                        "airline": {"pass1_mean": sc - 0.1},
                        "retail": {"pass1_mean": sc + 0.1},
                    },
                    "official": {"overall": {"avg_reward": sc}},
                }
            ),
            encoding="utf-8",
        )

    summary_json = tmp_path / "arm_run" / "unseen_eval_summary.json"
    uc.write_summary(
        r_batch1,
        r_batch1 / "tau2",
        r_batch1 / "noisebench-ms200",
        [{"name": ckpt_name}],
        nb_trials=1,
        max_steps=200,
        user_order=unseen4,
        user_out_roots=roots,
        summary_json_path=summary_json,
        skip_tau2=False,
        skip_nb=True,
    )
    assert summary_json.is_file()
    assert summary_json.with_suffix(".md").is_file()
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert data["complete"] is True
    assert data["checkpoints"][0]["completed_users"] == 4
    assert data["checkpoints"][0]["macro_all"] == pytest.approx(0.55)


def test_submit_tau2_train_retail_nowarm_6gpu_and_bash_syntax(tmp_path: Path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rjob_stub = fake_bin / "rjob"
    rjob_stub.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nprintf \'%s\\n\' "$*"\nbash -n <<< "${@: -1}"\n',
        encoding="utf-8",
    )
    rjob_stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")

    for arm_name, exp_dir, exp_mode in (
        (
            "uacritic_turn_sqrt_nowarm",
            "retail-m1-uacritic-turnsqrt64-nowarm",
            "turn_sqrt",
        ),
        (
            "uacritic_turn_mean_nowarm",
            "retail-m1-uacritic-turnmean64-nowarm",
            "turn_mean",
        ),
    ):
        res = subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
                "--domain",
                "retail",
                "--arm",
                arm_name,
                "--checkpoint-every",
                "20",
                "--run-nb",
                "0",
                "--dry-run",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{arm_name} failed:\n{res.stderr}\n{res.stdout}"
        assert "--privileged true" not in res.stdout
        assert exp_dir in res.stdout
        assert "areal-retail-563" in res.stdout
        assert "eval_domains=[airline,retail]" in res.stdout
        assert "econfig.domain=mixed" in res.stdout
        assert f'user_loss_agg_mode="{exp_mode}"' in res.stdout
        assert 'if [[ "0" -eq 1 ]]; then' in res.stdout  # USE_WARMUP=0 skips warmup
        assert 'TAU2_CRITIC_CHECKPOINT_KEEP="1"' in res.stdout
        assert 'gpus "$EVAL_GPUS"' in res.stdout
        assert '--best-metric "retail"' in res.stdout
        assert 'wait_for_gpfs_headroom "130"' in res.stdout
        assert '--user-max-tokens-map "glm-4.7-flash:512"' in res.stdout
        assert "--user-out-roots" in res.stdout
        assert '--archive-mode "move"' in res.stdout

    # Also verify 8B 4-GPU GiGPO / PPO disk gate (230 GiB) and 8B overrides:
    gigpo_8b = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
            "--domain",
            "retail",
            "--gpus",
            "4",
            "--actor-model",
            "qwen3-8b",
            "--arm",
            "gigpo_3user_groupmixed",
            "--node-tag",
            "0111",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert gigpo_8b.returncode == 0, (
        f"8B GiGPO failed:\n{gigpo_8b.stderr}\n{gigpo_8b.stdout}"
    )
    assert "retail-gigpo-3user-groupmixed-qwen3-8b" in gigpo_8b.stdout
    assert 'wait_for_gpfs_headroom "230"' in gigpo_8b.stdout
    assert 'TAU2_CHECKPOINT_EVERY="20"' in gigpo_8b.stdout
    assert "QWEN38_27B_MEM_FRACTION=0.45" in gigpo_8b.stdout
    assert "QWEN3_4B_MEM_FRACTION=0.32" in gigpo_8b.stdout
    assert "QWEN35_4B_MEM_FRACTION=0.55" in gigpo_8b.stdout
    assert "actor.per_episode_microbatching=true" in gigpo_8b.stdout
    assert "--gpu 4" in gigpo_8b.stdout

    # Also verify warmed retail preset syntax and 6-epoch / 0.39 warmup calibration:
    warm = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
            "--domain",
            "retail",
            "--arm",
            "uacritic_turn_sqrt",
            "--run-nb",
            "1",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert warm.returncode == 0, f"warm retail failed:\n{warm.stderr}\n{warm.stdout}"
    assert 'TAU2_TRAIN_EPOCHS="6"' in warm.stdout
    assert 'critic_head_bias_init="0.39"' in warm.stdout
    assert "--privileged true" not in warm.stdout

    # Also verify standalone 6-GPU eval launcher dry-run:
    eval6 = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/eval/submit_tau2_nb_eval.sh"),
            "--gpus",
            "6",
            "--mode",
            "ckpt",
            "--ckpts",
            "base-sft-step0",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval6.returncode == 0, f"eval 6gpu failed:\n{eval6.stderr}\n{eval6.stdout}"
    assert "--privileged true" not in eval6.stdout
    assert "--user-out-roots" in eval6.stdout


def test_run_user_aware_ppo_set_u_no_unbound_artifact_root(tmp_path: Path):
    import shutil

    # Copy scripts/tau2/run_user_aware_ppo.sh into an isolated repo tree with
    # stubbed scripts/tau2/run.sh and scripts/ailab/checkpoint_stage_sweeper.sh so
    # both main execution AND run_checkpoint_sweep execute under `set -euo pipefail`
    # without ARTIFACT_ROOT in env (regression for RJob 82440358 line 108/215 bug).
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts" / "tau2").mkdir(parents=True)
    (fake_repo / "scripts" / "ailab").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "scripts/tau2/run_user_aware_ppo.sh",
        fake_repo / "scripts/tau2/run_user_aware_ppo.sh",
    )
    run_stub = fake_repo / "scripts/tau2/run.sh"
    run_stub.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nprintf "RUN_OK %s\\n" "$TAU2_TRIAL_NAME"\n',
        encoding="utf-8",
    )
    run_stub.chmod(0o755)
    sweeper_stub = fake_repo / "scripts/ailab/checkpoint_stage_sweeper.sh"
    sweeper_stub.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n: "${PPO_RUNS_ROOT:?}" "${STAGING_ROOT:?}"\n'
        'printf "SWEEP_OK %s %s %s\\n" "$1" "$PPO_RUNS_ROOT" "$STAGING_ROOT"\n',
        encoding="utf-8",
    )
    sweeper_stub.chmod(0o755)

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ARTIFACT_ROOT", "TAU2_GDRIVE_STAGING_ROOT")
    }
    art_root = tmp_path / "ppo-runs"
    clean_env.update(
        {
            "TAU2_PPO_ARTIFACT_ROOT": str(art_root),
            "TAU2_AREAL_PACK": str(tmp_path / "areal-retail-563"),
            "TAU2_STAGE_TO_GDRIVE": "1",
        }
    )
    res = subprocess.run(
        [
            "bash",
            str(fake_repo / "scripts/tau2/run_user_aware_ppo.sh"),
            "retail-m1-uacritic-turnsqrt64-nowarm",
            "formal",
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, (
        f"run_user_aware_ppo.sh failed:\n{res.stderr}\n{res.stdout}"
    )
    assert "RUN_OK retail-m1-uacritic-turnsqrt64-nowarm" in res.stdout
    run_log = next(
        (art_root / "user-aware-ppo/retail-m1-uacritic-turnsqrt64-nowarm/launch").glob(
            "*.log"
        )
    )
    log_txt = run_log.read_text(encoding="utf-8")
    assert f"SWEEP_OK finalize {art_root} {art_root}/_gdrive_staging" in log_txt


def test_colbench_1user_27b_dedicated_gpu0_seen1_selection_and_unseen7(
    tmp_path: Path,
):
    from scripts.benchmark.eval import eval_colbench_backend as cb
    from scripts.colbench import eval_colbench_arm_ckpts_4gpu as cb_stage1

    # 1. unseen7 pool & multi-wave VRAM safety (no OOM collision with glm-4.7-flash):
    order7, specs7 = cb.get_user_pool_specs("unseen7")
    assert order7 == (
        "qwen3-4b",
        "qwen35-4b",
        "ministral-3-3b",
        "gemma-4-e4b",
        "glm-4.7-flash",
        "glm-4.6v-flash",
        "gemma-4-12b",
    )
    assert len({sp["port"] for sp in specs7.values()}) == 7

    waves3 = cb_unseen.plan_unseen_user_gpu_waves(order7, [0, 1, 2])
    assert len(waves3) == 2
    assert {u for w in waves3 for items in w.values() for u, _, _ in items} == set(
        order7
    )
    for w in waves3:
        for g, items in w.items():
            assert sum(mem for _, mem, _ in items) <= 0.85, f"GPU {g} over budget"

    waves2 = cb_unseen.plan_unseen_user_gpu_waves(order7, [0, 1])
    assert len(waves2) == 3
    assert {u for w in waves2 for items in w.values() for u, _, _ in items} == set(
        order7
    )
    for w in waves2:
        for g, items in w.items():
            assert sum(mem for _, mem, _ in items) <= 0.85

    # 2. Single-user config auto-detection + Seen-1 selection (zero leakage from unseen 4B users):
    run_root = tmp_path / "colbench-base-1user-27b-whiten-fmt"
    log_dir = run_root / "logs"
    log_dir.mkdir(parents=True)
    (log_dir / "config.yaml").write_text(
        "econfig:\n"
        "  user_llm: openai/Qwen/Qwen3.8-27B-FP8\n"
        "  user_llm_base_url: http://127.0.0.1:23000/v1\n"
        "  user_pool: []\n",
        encoding="utf-8",
    )
    settings = cb_stage1.resolve_run_eval_settings(run_root)
    assert [u["name"] for u in settings["user_pool"]] == ["qwen38-27b"]

    # Step 100 has higher fake 3-user reward_mean (0.75) than Step 140 (0.68),
    # while Step 140 has higher qwen38-27b pass_frac (0.82 vs 0.71) -> MUST pick Step 140!
    for gs, step_num, rm_fake, s27_strict, s27_pf in (
        (99, 100, 0.75, 0.65, 0.71),
        (139, 140, 0.68, 0.74, 0.82),
        (159, 160, 0.66, 0.70, 0.79),
    ):
        cname = f"epoch1epochstep{gs}globalstep{gs}"
        cdir = run_root / "checkpoints" / "root" / "exp" / "arm" / "default" / cname
        cdir.mkdir(parents=True)
        (cdir / "config.json").write_text("{}")
        (cdir / "model.safetensors").write_bytes(b"ok")
        cb_stage1.write_evidence_atomic(
            run_root,
            meta={
                "global_step": gs,
                "epoch": 1,
                "epoch_step": gs,
                "checkpoint_name": cname,
                "checkpoint_path": str(cdir),
                "critic_checkpoint_path": None,
            },
            metrics={
                "eval/reward_mean": rm_fake,
                "eval/strict_pass": s27_strict,
                "eval/pass_frac": s27_pf,
                "eval/qwen38-27b/strict_pass": s27_strict,
                "eval/qwen38-27b/pass_frac": s27_pf,
            },
        )

    s1 = cb_stage1.write_curve_summary(
        run_root,
        best_metric="eval/qwen38-27b/pass_frac",
        seen_user_names=["qwen38-27b"],
    )
    assert s1["seen_users"] == ["qwen38-27b"]
    assert s1["best_checkpoint"]["step_num"] == 140
    assert s1["latest_checkpoint"]["step_num"] == 160
    cb_stage1.prune_non_best_latest_checkpoints(run_root, s1)

    # 3. Stage-2 unseen7 summary computes Unseen-7 + Qwen-3 + Cross-Family Unseen-5 + All-8:
    targets = cb_unseen.select_best_and_latest_targets(run_root)
    assert [t["step_num"] for t in targets] == [140, 160]
    unseen_dir = run_root / "evidence" / "unseen-eval"
    unseen_dir.mkdir(parents=True)
    for tgt in targets:
        for idx, u in enumerate(order7):
            sc = 0.40 + 0.05 * idx
            (unseen_dir / f"{tgt['checkpoint_name']}__{u}.jsonl").write_text(
                json.dumps(
                    {
                        "task_idx": 0,
                        "strict_pass": sc,
                        "require_answer_format": True,
                        "pass_frac": sc + 0.05,
                        "steps": 5,
                        "asst_tokens": 250,
                        "user_chars": 300,
                        "hit_max_steps": False,
                        "empty_asst": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
    s2 = cb_unseen.write_unseen_summary(
        run_root,
        targets=targets,
        user_order=order7,
        num_tasks=1,
        user_pool="unseen7",
        settings=settings,
    )
    assert s2["complete"] is True
    best_row = s2["checkpoints"][0]
    assert best_row["completed_users"] == 7
    assert "qwen3_macro" in best_row
    assert "unseen5_crossfamily_macro" in best_row
    assert "all8_macro" in best_row
    # Step 140 qwen38-27b strict=0.74, qwen3-4b=0.40, qwen35-4b=0.45 -> mean = 1.59/3 = 0.53:
    assert best_row["qwen3_macro"]["strict_pass"] == pytest.approx(1.59 / 3)

    # 4. Unified CLI dry-run + POD_CMD bash -n syntax check for 1user_whiten + fmt:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rjob_stub = fake_bin / "rjob"
    rjob_stub.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nprintf \'%s\\n\' "$*"\nbash -n <<< "${@: -1}"\n',
        encoding="utf-8",
    )
    rjob_stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")
    sub = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/train/submit_colbench_train.sh"),
            "--arm",
            "1user_whiten",
            "--require-answer-format",
            "1",
            "--checkpoint-every",
            "20",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sub.returncode == 0, (
        f"1user_whiten dry-run failed:\n{sub.stderr}\n{sub.stdout}"
    )
    assert "--privileged true" not in sub.stdout
    assert "users=1user" in sub.stdout
    assert "best_metric=eval/qwen38-27b/pass_frac" in sub.stdout
    assert "(unseen7)" in sub.stdout
    assert "colbench-base-1user-27b-whiten-fmt" in sub.stdout
    assert 'ensure_seen_users_running "1user"' in sub.stdout
    assert "QWEN38_27B_MEM_FRACTION=0.85" in sub.stdout
    assert (
        'eval_and_prune_arm "$STUDY_ROOT/colbench-base-1user-27b-whiten-fmt" "1user"'
        in sub.stdout
    )


def test_tau2_launchers_use_repo_serve_local_users_and_numeric_gpu_precheck(
    tmp_path: Path,
):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rjob_stub = fake_bin / "rjob"
    rjob_stub.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nprintf \'%s\\n\' "$*"\nbash -n <<< "${@: -1}"\n',
        encoding="utf-8",
    )
    rjob_stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")

    cases = [
        (
            [
                "bash",
                str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
                "--domain",
                "retail",
                "--arm",
                "uacritic_turn_sqrt_nowarm",
                "--priority",
                "4",
                "--node-tag",
                "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
                "--dry-run",
            ],
            env,
        ),
        # Covers the dual-domain arm that the deleted legacy mixed launcher
        # under scripts/tau2/ used to own.
        (
            [
                "bash",
                str(REPO_ROOT / "scripts/train/submit_tau2_train.sh"),
                "--domain",
                "mixed",
                "--arm",
                "uacritic_emalen",
                "--node-tag",
                "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn",
                "--dry-run",
            ],
            env,
        ),
    ]
    for cmd, run_env in cases:
        res = subprocess.run(
            cmd,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"FAILED {cmd}:\n{res.stderr}\n{res.stdout}"
        assert "--privileged true" not in res.stdout
        assert 'SERVE_LOCAL_USERS_SH="$REPO/scripts/ailab/serve-local-users.sh"' in (
            res.stdout
        )
        assert 'bash "$SERVE_LOCAL_USERS_SH" start all' in res.stdout
        assert 'bash "$SERVE_LOCAL_USERS_SH" smoke all' in res.stdout
        assert 'bash "$SERVE_LOCAL_USERS_SH" stop all' in res.stdout
        assert 'bash "$D/bin/serve-local-users.sh"' not in res.stdout
        assert "source $REPO/scripts/ailab/lib.sh" in res.stdout
        assert "$1 ~ /^[0-9]+$/" in res.stdout

    # Verify the awk filter rejects nvidia-smi error strings and accepts valid 6-GPU rows.
    awk_prog = (
        '{gsub(/ /,"",$1); gsub(/ /,"",$3); '
        "if($1 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && ($3+0) < 2048) "
        'printf "%s%s", (n++?",":""), $1}'
    )
    err_out = subprocess.run(
        ["awk", "-F,", awk_prog],
        input="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert err_out.stdout == ""
    ok_out = subprocess.run(
        ["awk", "-F,", awk_prog],
        input=(
            "0, GPU-aaa, 0, 143771\n1, GPU-bbb, 4096, 143771\n2, GPU-ccc, 128, 143771\n"
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert ok_out.stdout == "0,2"


def test_serve_local_users_gpu_guard_non_zero_device_and_smi_fallback(
    tmp_path: Path,
):
    script = str(REPO_ROOT / "scripts/ailab/serve-local-users.sh")
    missing_model = str(tmp_path / "does-not-exist-model")
    fake_dev = tmp_path / "dev"
    fake_dev.mkdir()
    # Non-privileged co-located container: /dev/nvidia0 absent, only /dev/nvidia2..7 exist.
    for idx in range(2, 8):
        (fake_dev / f"nvidia{idx}").write_text("", encoding="utf-8")

    smi_fail = tmp_path / "nvidia-smi-fail"
    smi_fail.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    smi_fail.chmod(0o755)
    smi_ok = tmp_path / "nvidia-smi-ok"
    smi_ok.write_text(
        "#!/usr/bin/env bash\necho 'GPU 0: NVIDIA H200 (UUID: GPU-test)'\n",
        encoding="utf-8",
    )
    smi_ok.chmod(0o755)

    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "QWEN38_27B_MODEL_PATH": missing_model,
        "SGLANG_LOCAL_USERS_STATE_ROOT": str(tmp_path / "state"),
    }

    # Case A: /dev/nvidia2..7 present (no /dev/nvidia0) -> passes GPU guard, fails later at missing model (rc=1).
    r_nonzero = subprocess.run(
        ["bash", script, "start", "qwen38-27b"],
        env={
            **base_env,
            "NVIDIA_DEV_GLOB": str(fake_dev / "nvidia[0-9]*"),
            "NVIDIA_SMI_BIN": str(smi_fail),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nonzero.returncode == 1, r_nonzero.stderr
    assert "missing model path" in r_nonzero.stderr
    assert "no GPU here" not in r_nonzero.stderr

    # Case B: no /dev/nvidia* glob match, but nvidia-smi -L succeeds -> passes GPU guard.
    r_smi_fallback = subprocess.run(
        ["bash", script, "start", "qwen38-27b"],
        env={
            **base_env,
            "NVIDIA_DEV_GLOB": str(tmp_path / "empty/nvidia[0-9]*"),
            "NVIDIA_SMI_BIN": str(smi_ok),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_smi_fallback.returncode == 1, r_smi_fallback.stderr
    assert "missing model path" in r_smi_fallback.stderr
    assert "no GPU here" not in r_smi_fallback.stderr

    # Case C: neither /dev/nvidia* nor nvidia-smi -L works (CPU-only dev host) -> fails with rc=2.
    r_nogpu = subprocess.run(
        ["bash", script, "start", "qwen38-27b"],
        env={
            **base_env,
            "NVIDIA_DEV_GLOB": str(tmp_path / "empty/nvidia[0-9]*"),
            "NVIDIA_SMI_BIN": str(smi_fail),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nogpu.returncode == 2, r_nogpu.stderr
    assert "no GPU here; run on a GPU worker" in r_nogpu.stderr


@pytest.mark.parametrize("gpus", [1, 4])
@pytest.mark.parametrize("legacy", [False, True])
def test_colbench_eval_default_and_explicit_legacy(
    tmp_path: Path, gpus: int, legacy: bool
):
    stub = tmp_path / "rjob"
    stub.write_text(
        '#!/usr/bin/env bash\nset -eu\nbash -n <<< "${@: -1}"\nprintf "%s\\n" "${@: -1}"\n'
    )
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    env.pop("REQUIRE_ANSWER_FORMAT", None)
    args = [
        "bash",
        str(REPO_ROOT / "scripts/eval/submit_colbench_eval.sh"),
        "--dry-run",
        "--gpus",
        str(gpus),
    ]
    if gpus == 4:
        args.extend(["--arm", "colbench-test"])
    if legacy:
        args.extend(["--require-answer-format", "0"])
    pod = subprocess.run(
        args, env=env, check=True, capture_output=True, text=True
    ).stdout
    flag = "--no-require-answer-format" if legacy else "--require-answer-format"
    assert pod.count(f'"{flag}" --') == (2 if gpus == 4 else 1)
    if gpus == 1:
        assert ("colbench-backend-fmt" in pod) is not legacy
