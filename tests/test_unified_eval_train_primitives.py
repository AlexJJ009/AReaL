# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified eval/train primitives (1/2/3/4/8 GPUs, selectable Judge, τ² pruning)."""

from __future__ import annotations

import json
import os
import subprocess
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
    assert lay4_ext["policy_gpu"] == 3
    assert lay4_ext["judge_slot"] is None
    assert sorted(lay4_ext["user_slots"]) == [0, 1, 2]
    assert {u for items in lay4_ext["user_slots"].values() for u, _, _ in items} == set(
        seen
    )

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
        assert 'gpus "$EVAL_6_GPUS"' in res.stdout
        assert '--user-max-tokens-map "glm-4.7-flash:512"' in res.stdout
        assert "--user-out-roots" in res.stdout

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
