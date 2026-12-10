"""Unit tests for the zero-GPU automatic 2-GPU evaluation trigger."""

from __future__ import annotations

import json
import os
import time

from scripts.benchmark.eval import auto_submit_2gpu_eval as watcher


def test_is_arm_eligible_filters_legacy_and_warmup():
    assert watcher.is_arm_eligible("retail-m1-uacritic-userseq128-w30mem") is True
    assert watcher.is_arm_eligible("retail-m1-uacritic-bal-w30mem") is True
    assert watcher.is_arm_eligible("mixed-m1-uacritic-userseq128-w30mem") is True
    assert watcher.is_arm_eligible("mixed-base-1user-27b-whiten") is True
    assert watcher.is_arm_eligible("mixed-base-3user-whiten") is True
    assert watcher.is_arm_eligible("mixed-grpo-3user-groupmixed") is True
    assert watcher.is_arm_eligible("mixed-warmup-uacritic-3user-s30") is False
    assert watcher.is_arm_eligible("warmup-uacritic-3user-retail-s30") is False
    assert watcher.is_arm_eligible("a1-single-27b-ppo") is False
    assert watcher.is_arm_eligible("retail-m2-uacritic-highsr") is False
    assert watcher.is_arm_eligible("custom-arm-x", extra_arms={"custom-arm-x"}) is True


def test_discover_completed_step120_and_missing_stages(tmp_path):
    study = tmp_path / "user-aware-ppo"
    ckpt = (
        study
        / "mixed-m1-uacritic-userseq128-w30mem"
        / "checkpoints"
        / "root"
        / "tau2"
        / "default"
        / "epoch7epochstep14globalstep119"
    )
    ckpt.mkdir(parents=True)
    cfg = ckpt / "config.json"
    wt = ckpt / "model.safetensors"
    cfg.write_text("{}")
    wt.write_text("weights")
    old_ts = time.time() - 300
    os.utime(cfg, (old_ts, old_ts))
    os.utime(wt, (old_ts, old_ts))

    # Incomplete checkpoint (no weights) should be ignored
    incomplete = (
        study
        / "mixed-base-3user-whiten"
        / "checkpoints"
        / "default"
        / "epoch7epochstep14globalstep119"
    )
    incomplete.mkdir(parents=True)
    (incomplete / "config.json").write_text("{}")

    found = watcher.discover_completed_step120_ckpts(study_root=study, min_age_sec=60)
    assert found == ["mixed-m1-uacritic-userseq128-w30mem-step120"]

    seen = tmp_path / "seen"
    batch1 = tmp_path / "b1"
    extra3 = tmp_path / "e3"
    glm = tmp_path / "glm"
    miss = watcher.missing_eval_stages(
        found[0], seen_out=seen, batch1_out=batch1, extra3_out=extra3, glm_out=glm
    )
    # 7 users x 2 benchmarks (tau2 + nb) = 14 stages
    assert len(miss) == 14

    # Mark one seen tau2 complete and verify count drops by 1
    t2_cell = seen / "tau2" / f"{found[0]}__qwen3-4b"
    t2_cell.mkdir(parents=True)
    (t2_cell / "summary.json").write_text(json.dumps({"status": "complete"}))
    miss2 = watcher.missing_eval_stages(
        found[0], seen_out=seen, batch1_out=batch1, extra3_out=extra3, glm_out=glm
    )
    assert len(miss2) == 13


def test_choose_target_host_prefers_free_gpus_then_shorter_queue():
    assert (
        watcher.choose_target_host({"1745": 6, "0111": 8}, {"1745": 3, "0111": 0})
        == "1745"
    )
    assert (
        watcher.choose_target_host({"1745": 8, "0111": 6}, {"1745": 0, "0111": 2})
        == "0111"
    )
    assert (
        watcher.choose_target_host({"1745": 8, "0111": 8}, {"1745": 3, "0111": 1})
        == "0111"
    )
    assert (
        watcher.choose_target_host({"1745": 8, "0111": 8}, {"1745": 1, "0111": 2})
        == "1745"
    )


def test_cooldown_throttles_after_max_attempts(tmp_path):
    t0 = 1000000.0
    watcher.record_submission_history(["mixed-a-step120"], state_dir=tmp_path, now=t0)
    allowed, throttled = watcher.filter_cooldown_ckpts(
        ["mixed-a-step120", "mixed-b-step120"], state_dir=tmp_path, now=t0 + 60
    )
    assert allowed == ["mixed-a-step120", "mixed-b-step120"]
    assert throttled == []

    watcher.record_submission_history(
        ["mixed-a-step120"], state_dir=tmp_path, now=t0 + 120
    )
    allowed2, throttled2 = watcher.filter_cooldown_ckpts(
        ["mixed-a-step120", "mixed-b-step120"], state_dir=tmp_path, now=t0 + 180
    )
    assert allowed2 == ["mixed-b-step120"]
    assert throttled2 == ["mixed-a-step120"]
