# SPDX-License-Identifier: Apache-2.0
"""Tests for Stage-2 ColBench Unseen-5 evaluation and cluster-side supervisor."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts.colbench.eval_colbench_arm_unseen import (
    _load_done_task_ids,
    plan_unseen_user_gpu_slots,
    select_best_and_latest_targets,
    write_unseen_summary,
)

SUPERVISOR = (
    Path(__file__).resolve().parents[1]
    / "scripts/colbench/watch_colbench_unseen_supervisor.sh"
)


def _make_actor_ckpt(arm_root: Path, cname: str) -> Path:
    cdir = (
        arm_root / "checkpoints" / "root" / "study" / arm_root.name / "default" / cname
    )
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "config.json").write_text('{"architectures": ["Qwen3"]}', encoding="utf-8")
    (cdir / "model.safetensors").write_text("weights", encoding="utf-8")
    return cdir


def test_select_best_latest_dedup_and_unseen_summary(tmp_path: Path):
    # Case 1: best == latest -> deduplicated to 1 entry with both tags
    arm1 = tmp_path / "colbench-base-3user-whiten"
    c160 = "epoch2epochstep3globalstep159"
    _make_actor_ckpt(arm1, c160)
    (arm1 / "eval_curve_summary.json").write_text(
        json.dumps(
            {
                "require_answer_format": True,
                "best_checkpoint": {
                    "step_num": 160,
                    "global_step": 159,
                    "checkpoint_name": c160,
                    "eval/reward_mean": 0.7135,
                    "eval/strict_pass": 0.6080,
                    "eval/pass_frac": 0.7135,
                },
                "latest_checkpoint": {
                    "step_num": 160,
                    "global_step": 159,
                    "checkpoint_name": c160,
                    "eval/reward_mean": 0.7135,
                    "eval/strict_pass": 0.6080,
                    "eval/pass_frac": 0.7135,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="require_answer_format"):
        select_best_and_latest_targets(arm1, require_answer_format=False)
    targets = select_best_and_latest_targets(arm1)
    assert len(targets) == 1
    assert targets[0]["checkpoint_name"] == c160
    assert targets[0]["tags"] == ["BEST", "LATEST"]

    # Incomplete summary (1 of 2 users done) -> complete=False
    ev_dir = arm1 / "evidence" / "unseen-eval"
    ev_dir.mkdir(parents=True)
    rec = {
        "task_idx": 0,
        "require_answer_format": True,
        "strict_pass": 1.0,
        "pass_frac": 1.0,
        "steps": 2,
        "asst_tokens": 120,
        "user_chars": 200,
        "hit_max_steps": False,
        "empty_asst": False,
    }
    (ev_dir / f"{c160}__gemma-4-12b.jsonl").write_text(
        json.dumps(rec) + "\n", encoding="utf-8"
    )
    settings = {
        "temperature": 0.0,
        "max_steps": 10,
        "max_completion_tokens": 1024,
        "prompt_format": "chat",
    }
    s_partial = write_unseen_summary(
        arm1,
        targets=targets,
        user_order=("gemma-4-12b", "gemma-4-e4b"),
        num_tasks=1,
        user_pool="unseen5",
        settings=settings,
    )
    assert s_partial["complete"] is False

    # Complete all users -> complete=True and exact macro
    rec2 = dict(rec, strict_pass=0.0, pass_frac=0.5)
    (ev_dir / f"{c160}__gemma-4-e4b.jsonl").write_text(
        json.dumps(rec2) + "\n", encoding="utf-8"
    )
    s_full = write_unseen_summary(
        arm1,
        targets=targets,
        user_order=("gemma-4-12b", "gemma-4-e4b"),
        num_tasks=1,
        user_pool="unseen5",
        settings=settings,
    )
    assert s_full["complete"] is True
    assert s_full["require_answer_format"] is True
    path = ev_dir / f"{c160}__gemma-4-e4b.jsonl"
    assert _load_done_task_ids(path) == {0}
    with path.open("a") as f:
        f.write(json.dumps({"task_idx": 1}) + "\n")
    with pytest.raises(ValueError, match="require_answer_format"):
        _load_done_task_ids(path)
    assert s_full["checkpoints"][0]["unseen_macro"]["raw_strict_pass"] == 0.5
    assert s_full["checkpoints"][0]["unseen_macro"]["strict_pass"] == 0.5
    assert s_full["checkpoints"][0]["unseen_macro"]["pass_frac"] == 0.75
    assert (arm1 / "unseen_eval_summary.md").is_file()


def test_unseen_supervisor_dedup_concurrency_and_retry(tmp_path: Path):
    study = tmp_path / "colbench-user-aware-ppo"
    c160 = "epoch2epochstep3globalstep159"

    # 1. Warmup dir -> must be ignored
    (study / "warmup-uacritic-3user-colbench-s20").mkdir(parents=True)
    # 2. Arm without Stage-1 -> must be ignored
    (study / "colbench-training-in-progress").mkdir(parents=True)
    # 3. Arm already complete on Stage-2 -> must be ignored
    arm_done = study / "colbench-already-done"
    _make_actor_ckpt(arm_done, c160)
    (arm_done / "eval_curve_summary.json").write_text(
        json.dumps(
            {
                "require_answer_format": True,
                "best_checkpoint": {"checkpoint_name": c160},
            }
        ),
        encoding="utf-8",
    )
    (arm_done / "unseen_eval_summary.json").write_text(
        json.dumps({"complete": True, "require_answer_format": True}), encoding="utf-8"
    )
    old = study / "colbench-000-legacy"
    _make_actor_ckpt(old, c160)
    (old / "eval_curve_summary.json").write_text(
        json.dumps({"best_checkpoint": {"checkpoint_name": c160}})
    )

    # 4 & 5. Two arms ready for Stage-2
    for name in ("colbench-arm-a", "colbench-arm-b"):
        ad = study / name
        _make_actor_ckpt(ad, c160)
        (ad / "eval_curve_summary.json").write_text(
            json.dumps(
                {
                    "require_answer_format": True,
                    "best_checkpoint": {"checkpoint_name": c160},
                }
            ),
            encoding="utf-8",
        )

    rjob_state = tmp_path / "rjob_state.json"
    rjob_state.write_text(json.dumps({"counter": 0, "jobs": {}}), encoding="utf-8")

    fake_rjob = tmp_path / "fake_rjob"
    fake_rjob.write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
p = Path({str(rjob_state)!r})
d = json.loads(p.read_text())
jname = sys.argv[-1]
phase = d["jobs"].get(jname)
if not phase:
    sys.exit(1)
print(f"12-12 13:00:00 [INFO] rjob {{jname}} (showname={{jname}}): {{phase}}")
""",
        encoding="utf-8",
    )
    fake_rjob.chmod(0o755)

    fake_submit = tmp_path / "fake_submit.sh"
    fake_submit.write_text(
        f"""#!/usr/bin/env bash
python3 - <<'PY'
import json, os
from pathlib import Path
p = Path({str(rjob_state)!r})
d = json.loads(p.read_text())
d["counter"] += 1
jname = f"{{os.environ.get('JOB_NAME', 'unseen')}}-{{d['counter']}}"
d["jobs"][jname] = "Inqueue"
p.write_text(json.dumps(d))
print(f"created rjob_name: {{jname}}")
PY
""",
        encoding="utf-8",
    )
    fake_submit.chmod(0o755)

    env = {**os.environ, "RJOB_BIN": str(fake_rjob)}
    cmd = [
        "bash",
        str(SUPERVISOR),
        "--study-root",
        str(study),
        "--submit-script",
        str(fake_submit),
        "--gpus",
        "2",
        "--priority",
        "3",
        "--max-concurrent",
        "1",
        "--once",
    ]

    # Poll 1: submits ONLY colbench-arm-a (max_concurrent=1), defers arm-b
    subprocess.run(cmd, env=env, check=True)
    st1 = json.loads(rjob_state.read_text())
    assert len(st1["jobs"]) == 1
    first_job = next(iter(st1["jobs"]))
    assert "arm-a" in first_job

    # Poll 2 while first_job is still Inqueue -> MUST NOT submit another job
    subprocess.run(cmd, env=env, check=True)
    st2 = json.loads(rjob_state.read_text())
    assert len(st2["jobs"]) == 1

    # Mark first_job Failed -> Poll 3 clears state and retries arm-a
    st2["jobs"][first_job] = "Failed"
    rjob_state.write_text(json.dumps(st2))
    subprocess.run(cmd, env=env, check=True)
    st3 = json.loads(rjob_state.read_text())
    assert len(st3["jobs"]) == 2


def test_plan_unseen_user_gpu_slots_3gpu_vs_1gpu():
    unseen5 = (
        "ministral-3-3b",
        "gemma-4-e4b",
        "glm-4.7-flash",
        "glm-4.6v-flash",
        "gemma-4-12b",
    )
    assert plan_unseen_user_gpu_slots(unseen5, [0]) == {}
    slots = plan_unseen_user_gpu_slots(unseen5, [0, 1, 2])
    assert slots[0] == [("glm-4.7-flash", 0.82, 64)]
    assert [u for u, _, _ in slots[1]] == ["glm-4.6v-flash", "gemma-4-12b"] or [
        u for u, _, _ in slots[1]
    ] == ["gemma-4-12b", "glm-4.6v-flash"]
    assert sorted(u for u, _, _ in slots[2]) == ["gemma-4-e4b", "ministral-3-3b"]
    # Every GPU's summed mem fraction must stay <= 0.85
    for items in slots.values():
        assert sum(m for _, m, _ in items) <= 0.85
