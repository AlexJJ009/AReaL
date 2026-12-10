"""Unit tests for the 0111 post-training 4+2 handoff orchestrator."""

from __future__ import annotations

from scripts.ailab import handoff_0111_post_train as h0111


def test_is_0111_6gpu_train_job_matching():
    tag_0111 = "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn,feature/gpfs=yes"
    tag_1745 = "node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn,feature/gpfs=yes"
    assert (
        h0111.is_0111_6gpu_train_job(
            "lgx-mixed-uacritic-userseq128-w30-6gpu-0111-5f092", 6, tag_0111
        )
        is True
    )
    assert (
        h0111.is_0111_6gpu_train_job(
            "lgx-mixed-base-3user-whiten-6gpu-0111-11503162", 6, tag_0111
        )
        is True
    )
    assert (
        h0111.is_0111_6gpu_train_job(
            "lgx-uacritic-userseq128-w30-6gpu-1745-90953993", 6, tag_1745
        )
        is False
    )
    assert (
        h0111.is_0111_6gpu_train_job("lgx-eval-unseen-2gpu-0111", 2, tag_0111) is False
    )
    assert h0111.is_0111_6gpu_train_job("gpu-27b-bf16", 2, tag_0111) is False


def test_build_handoff_commands_enforces_4_plus_2_on_0111():
    areal_cmd, areal_env, v6_cmd, v6_env = h0111.build_handoff_commands(
        dry_run=False, areal_priority=2, v6_max_pods=4
    )
    assert areal_cmd[-1] == "--submit"
    assert areal_env["NODE_TAG"] == h0111.NODE_TAG_0111
    assert areal_env["PRIORITY"] == "2"
    assert areal_env["EVAL_MODE"] == "pending"

    assert "--start" in v6_cmd
    assert "--colocate" in v6_cmd
    assert "--host" in v6_cmd and h0111.HOST_0111 in v6_cmd
    assert "--run-tag" in v6_cmd and v6_cmd[v6_cmd.index("--run-tag") + 1] == "sle-v6"
    idx_mp = v6_cmd.index("--max-pods")
    assert v6_cmd[idx_mp + 1] == "4"
    assert v6_env["COLOCATE_POD_CPU"] == "22"
    assert v6_env["COLOCATE_POD_MEM_GIB"] == "268"
    assert v6_env["CLUSTER_PRIORITY"] == "7"
