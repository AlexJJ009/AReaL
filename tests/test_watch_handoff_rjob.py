# SPDX-License-Identifier: Apache-2.0
"""Tests for cluster-side deterministic RJob handoff watcher."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/colbench/watch_handoff_rjob.sh"


def _make_fake_rjob(bin_path: Path, state_file: Path) -> None:
    script = f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

state_path = Path({str(state_file)!r})
state = json.loads(state_path.read_text(encoding="utf-8"))
args = sys.argv[1:]
cmd = args[0]
jname = args[-1]

if cmd == "get":
    phase = state.get(jname)
    if not phase:
        print(f"not found: {{jname}}", file=sys.stderr)
        sys.exit(1)
    print(f"12-12 12:00:00 [INFO] rjob {{jname}} (showname={{jname}}): {{phase}}")
    sys.exit(0)

if cmd == "stop":
    state["stopped"].append(jname)
    state[jname] = "Stopped"
    for k, v in list(state.items()):
        if isinstance(v, str) and v == "Inqueue":
            state[k] = "Starting"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    print(f"stopped {{jname}}")
    sys.exit(0)

sys.exit(2)
"""
    bin_path.write_text(script, encoding="utf-8")
    bin_path.chmod(0o755)


def test_handoff_watcher_gates_and_executes_cleanly(tmp_path: Path):
    run_root = tmp_path / "emalen"
    next_arm = tmp_path / "userseq128"
    next_arm.mkdir(parents=True)
    (next_arm / "launch").mkdir()

    state_file = tmp_path / "rjob_state.json"
    fake_rjob = tmp_path / "fake_rjob"
    _make_fake_rjob(fake_rjob, state_file)

    env = {**os.environ, "RJOB_BIN": str(fake_rjob)}
    state_file.write_text(
        json.dumps({"old-job": "Running", "new-job": "Inqueue", "stopped": []}),
        encoding="utf-8",
    )

    # 1. Before globalstep159 exists -> --once MUST NOT stop old-job.
    res = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--run-root",
            str(run_root),
            "--target-globalstep",
            "159",
            "--old-job",
            "old-job",
            "--new-job",
            "new-job",
            "--once",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Waiting" in res.stdout
    assert json.loads(state_file.read_text(encoding="utf-8"))["stopped"] == []

    # Create complete globalstep159 Actor + Critic + evidence JSON (no recover_checkpoint).
    for role in ("default", "critic"):
        cdir = (
            run_root
            / "checkpoints"
            / "root"
            / "study"
            / "emalen"
            / role
            / "epoch2epochstep3globalstep159"
        )
        cdir.mkdir(parents=True)
        (cdir / "config.json").write_text("{}", encoding="utf-8")
    ev_dir = run_root / "evidence" / "online-eval"
    ev_dir.mkdir(parents=True)
    (ev_dir / "globalstep00159.json").write_text(
        json.dumps({"status": "completed", "global_step": 159}), encoding="utf-8"
    )

    # 2. If replacement new-job is Failed -> MUST refuse to stop old-job and exit non-zero.
    state_file.write_text(
        json.dumps({"old-job": "Running", "new-job": "Failed", "stopped": []}),
        encoding="utf-8",
    )
    res_refuse = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--run-root",
            str(run_root),
            "--target-globalstep",
            "159",
            "--old-job",
            "old-job",
            "--new-job",
            "new-job",
            "--once",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_refuse.returncode != 0
    assert json.loads(state_file.read_text(encoding="utf-8"))["stopped"] == []

    # 3. With new-job Inqueue -> stops old-job, cleans empty next-arm dir, confirms Starting.
    state_file.write_text(
        json.dumps({"old-job": "Running", "new-job": "Inqueue", "stopped": []}),
        encoding="utf-8",
    )
    res_go = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--run-root",
            str(run_root),
            "--target-globalstep",
            "159",
            "--old-job",
            "old-job",
            "--new-job",
            "new-job",
            "--cleanup-empty-next-arm",
            str(next_arm),
            "--settle-sec",
            "0",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HANDOFF COMPLETE" in res_go.stdout
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert final_state["stopped"] == ["old-job"]
    assert final_state["new-job"] == "Starting"
    assert not next_arm.exists()
