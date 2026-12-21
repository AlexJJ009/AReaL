"""Unit tests for ColBench-Backend offline evaluator."""

from __future__ import annotations

import json

import pytest

from scripts.benchmark.eval import eval_colbench_backend as cb


def test_extract_python_code_strips_markdown_fences():
    raw = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert cb.extract_python_code(raw) == "def add(a, b):\n    return a + b"
    assert cb.extract_python_code("def f(x):\n    return x + 1") == (
        "def f(x):\n    return x + 1"
    )


def test_grade_python_solution_exact_partial_forbidden_and_timeout():
    gt = "def add(a, b):\n    return a + b"
    tests = {"t1": "add(1, 2)", "t2": "add(3, 4)"}

    frac, strict = cb.grade_python_solution(
        gt, "```python\ndef add(a, b):\n    return a + b\n```", tests
    )
    assert frac == 1.0 and strict is True

    frac_p, strict_p = cb.grade_python_solution(
        gt, "def add(a, b):\n    return 3 if a == 1 else 0", tests
    )
    assert frac_p == 0.5 and strict_p is False

    # Forbidden imports are rejected immediately
    frac_bad, strict_bad = cb.grade_python_solution(
        gt, "import os\ndef add(a, b):\n    return a + b", tests
    )
    assert frac_bad == 0.0 and strict_bad is False

    # Infinite loop hits subprocess timeout and returns 0.0 safely
    frac_to, strict_to = cb.grade_python_solution(
        gt, "def add(a, b):\n    while True:\n        pass", tests, timeout_s=0.5
    )
    assert frac_to == 0.0 and strict_to is False


def test_plan_colbench_layout_3gpu_2gpu_and_1gpu_serial():
    l3 = cb.plan_colbench_layout("unseen", [0, 1, 2])
    assert l3["policy_gpu"] == 2
    assert l3["serial_1gpu"] is False
    assert l3["external_strong_user"] is None
    assert [u for u, _, _ in l3["user_slots"][0]] == ["glm-4.7-flash"]
    assert [u for u, _, _ in l3["user_slots"][1]] == ["ministral-3-3b", "gemma-4-e4b"]

    l2 = cb.plan_colbench_layout("qwen", [0, 1], "http://100.1.2.3:23010/v1")
    assert l2["policy_gpu"] == 1
    assert l2["serial_1gpu"] is False
    assert l2["external_strong_user"] == "qwen38-27b"
    assert [u for u, _, _ in l2["user_slots"][0]] == ["qwen3-4b", "qwen35-4b"]

    l1 = cb.plan_colbench_layout("all", [0])
    assert l1["serial_1gpu"] is True
    assert l1["policy_gpu"] == 0
    assert l1["policy_mem_fraction"] == 0.26
    assert set(l1["serial_user_budgets"]) == {
        "ministral-3-3b",
        "gemma-4-e4b",
        "glm-4.7-flash",
        "qwen3-4b",
        "qwen35-4b",
        "qwen38-27b",
    }
    assert all(
        l1["policy_mem_fraction"] + frac <= 0.90
        for frac, _ in l1["serial_user_budgets"].values()
    )

    l1_extra = cb.plan_colbench_layout("extra3", [0])
    assert l1_extra["serial_1gpu"] is True
    assert set(l1_extra["serial_user_budgets"]) == {
        "glm-4.6v-flash",
        "gpt-oss-20b",
        "gemma-4-12b",
    }

    l1_unseen4 = cb.plan_colbench_layout("unseen4", [0])
    assert l1_unseen4["serial_1gpu"] is True
    assert set(l1_unseen4["serial_user_budgets"]) == {
        "ministral-3-3b",
        "gemma-4-e4b",
        "glm-4.7-flash",
        "gemma-4-12b",
    }
    assert "glm-4.6v-flash" not in l1_unseen4["serial_user_budgets"]

    l1_unseen5 = cb.plan_colbench_layout("unseen5", [0])
    assert l1_unseen5["serial_1gpu"] is True
    assert set(l1_unseen5["serial_user_budgets"]) == {
        "ministral-3-3b",
        "gemma-4-e4b",
        "glm-4.7-flash",
        "glm-4.6v-flash",
        "gemma-4-12b",
    }
    assert "gpt-oss-20b" not in l1_unseen5["serial_user_budgets"]

    with pytest.raises(ValueError, match=">=3 GPUs"):
        cb.plan_colbench_layout("unseen", [0, 1])

    # 4-GPU parallel wave layout for 8-user all_clean pool (Wave 1 Seen-3 + Wave 2 Unseen-5)
    l4_8b = cb.plan_colbench_layout("all_clean", [0, 1, 2, 3], is_8b_policy=True)
    assert l4_8b["serial_1gpu"] is False
    assert l4_8b["policy_gpu"] == 3
    assert l4_8b["policy_mem_fraction"] == 0.82
    assert l4_8b["policy_max_bs"] == 192
    assert len(l4_8b["user_waves"]) == 2
    wave1_users = {
        u for slot_list in l4_8b["user_waves"][0].values() for u, _, _ in slot_list
    }
    wave2_users = {
        u for slot_list in l4_8b["user_waves"][1].values() for u, _, _ in slot_list
    }
    assert wave1_users == {"qwen3-4b", "qwen35-4b", "qwen38-27b"}
    assert wave2_users == {
        "ministral-3-3b",
        "gemma-4-e4b",
        "glm-4.7-flash",
        "glm-4.6v-flash",
        "gemma-4-12b",
    }
    for wave in l4_8b["user_waves"]:
        assert 3 not in wave
        for slot_list in wave.values():
            assert sum(frac for _, frac, _ in slot_list) <= 0.85

    l1_8b = cb.plan_colbench_layout("all_clean", [0], is_8b_policy=True)
    assert l1_8b["serial_1gpu"] is True
    assert l1_8b["policy_mem_fraction"] == 0.32
    assert all(
        l1_8b["policy_mem_fraction"] + frac <= 0.90
        for frac, _ in l1_8b["serial_user_budgets"].values()
    )


def test_summarize_records_and_write_summary(tmp_path):
    recs = [
        {
            "task_idx": 0,
            "pass_frac": 1.0,
            "strict_pass": 1.0,
            "steps": 4,
            "hit_max_steps": False,
            "empty_asst": False,
            "asst_tokens": 100,
            "user_tokens": 60,
            "asst_chars": 400,
            "user_chars": 200,
        },
        {
            "task_idx": 1,
            "pass_frac": 0.5,
            "strict_pass": 0.0,
            "steps": 10,
            "hit_max_steps": True,
            "empty_asst": True,
            "asst_tokens": 250,
            "user_tokens": 90,
            "asst_chars": 900,
            "user_chars": 300,
        },
    ]
    (tmp_path / "base-sft-step0__ministral-3-3b.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n"
    )
    st = cb.summarize_records(recs)
    assert st["strict_pass"] == 0.5
    assert st["pass_frac"] == 0.75
    assert st["asst_tok_lw_ratio"] == 2.5
    assert st["hit_max_steps_pct"] == 50.0
    assert st["empty_asst_pct"] == 50.0

    with pytest.raises(ValueError, match="require_answer_format"):
        cb.write_summary(
            tmp_path, [{"name": "base-sft-step0"}], ("ministral-3-3b",), 1000
        )
    sp = cb.write_summary(
        tmp_path,
        [{"name": "base-sft-step0"}],
        ("ministral-3-3b", "gemma-4-e4b", "glm-4.7-flash"),
        num_tasks=1000,
        require_answer_format=False,
    )
    txt = sp.read_text()
    assert "0.5000" in txt
    assert "2.50x" in txt


def test_prompt_format_chat_vs_legacy_in_run_single_episode(monkeypatch):
    captured_agent_calls: list[list[dict[str, str]]] = []

    def fake_chat_complete(base_url, model_name, messages, **kwargs):
        _ = model_name
        if "agent" in base_url:
            assert kwargs.get("disable_thinking") is True
            captured_agent_calls.append(messages)
            if len(captured_agent_calls) in (1, 3):
                return "What constant should solve(x) add?", 50, 12
            return (
                "I WANT TO ANSWER:\n```python\ndef solve(x):\n    return x + 3\n```",
                80,
                20,
            )
        return "Add 3 to x.", 40, 8

    monkeypatch.setattr(cb, "_chat_complete", fake_chat_complete)
    task = {
        "problem_description": "Implement solve(x).",
        "ground_truth": "def solve(x):\n    return x + 3\n",
        "test_cases": {"t1": "solve(4)"},
    }

    rec_chat = cb.run_single_episode(
        0,
        task,
        agent_url="http://agent",
        agent_model="policy",
        user_url="http://user",
        user_model="sim",
        user_api_key="EMPTY",
        user_disable_thinking=True,
        prompt_format="chat",
    )
    assert rec_chat["strict_pass"] == 1.0
    assert rec_chat["prompt_format"] == "chat"
    assert [m["role"] for m in captured_agent_calls[0]] == ["system", "user"]
    assert [m["role"] for m in captured_agent_calls[1]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert "{dialogue_history}" not in captured_agent_calls[1][0]["content"]

    rec_legacy = cb.run_single_episode(
        0,
        task,
        agent_url="http://agent",
        agent_model="policy",
        user_url="http://user",
        user_model="sim",
        user_api_key="EMPTY",
        user_disable_thinking=True,
        prompt_format="legacy",
    )
    assert rec_legacy["strict_pass"] == 1.0
    assert rec_legacy["prompt_format"] == "legacy"
    assert [m["role"] for m in captured_agent_calls[3]] == ["user"]
    assert (
        "Complete only the immediate agent response"
        in captured_agent_calls[3][0]["content"]
    )


def test_resolve_colbench_checkpoints_discovers_steps_best_latest_and_explicit(
    tmp_path,
):
    arm = "colbench-m1-uacritic-userseq128-w20mem"
    arm_root = tmp_path / "colbench-user-aware-ppo" / arm
    def_root = (
        arm_root / "checkpoints" / "root" / "colbench-user-aware-ppo" / arm / "default"
    )
    s20 = def_root / "epoch0epochstep19globalstep19"
    s160 = def_root / "epoch2epochstep3globalstep159"
    for d in (s20, s160):
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")

    ev_dir = arm_root / "evidence" / "online-eval"
    ev_dir.mkdir(parents=True)
    (ev_dir / "globalstep00019.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "step_num": 20,
                "checkpoint_name": s20.name,
                "metrics": {"eval/reward_mean": 0.62},
            }
        ),
        encoding="utf-8",
    )
    (ev_dir / "globalstep00159.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "step_num": 160,
                "checkpoint_name": s160.name,
                "metrics": {"eval/reward_mean": 0.58},
            }
        ),
        encoding="utf-8",
    )

    ext_ckpt = tmp_path / "restored_step80"
    ext_ckpt.mkdir()
    (ext_ckpt / "config.json").write_text("{}", encoding="utf-8")

    resolved = cb.resolve_colbench_checkpoints(
        [
            f"{arm}-step20",
            f"{arm}-best",
            f"{arm}-latest",
            f"custom-step80={ext_ckpt}",
        ],
        ppo_runs_root=tmp_path,
    )
    assert [r["name"] for r in resolved] == [
        f"{arm}-step20",
        f"{arm}-best",
        f"{arm}-latest",
        "custom-step80",
    ]
    assert resolved[1]["sglang_model"] == str(s20)
    assert resolved[2]["sglang_model"] == str(s160)
    assert resolved[3]["sglang_model"] == str(ext_ckpt.resolve())

    # Verify deduplication when best == latest (or step20 == best) AND archived Google Drive breadcrumb resolution
    bc_step80 = def_root / ".ARCHIVED_epoch1epochstep1globalstep79.txt"
    bc_step80.write_text("Archived on Drive", encoding="utf-8")

    res_with_arch = cb.resolve_colbench_checkpoints(
        [f"{arm}-step20", f"{arm}-best", f"{arm}-step80"],
        ppo_runs_root=tmp_path,
        auto_restore_gdrive=True,
    )
    uniq, aliases = cb.deduplicate_checkpoints(res_with_arch)
    assert [u["name"] for u in uniq] == [f"{arm}-step20", f"{arm}-step80"]
    assert aliases[f"{arm}-step20"] == [f"{arm}-best"]
    assert uniq[1]["ephemeral_restore"] is True
    assert uniq[1]["archived_rel_path"].endswith("epoch1epochstep1globalstep79")

    step0_8b = cb.resolve_colbench_checkpoints(
        ["qwen3-8b-step0"], ppo_runs_root=tmp_path
    )
    assert len(step0_8b) == 1
    assert step0_8b[0]["name"] == "qwen3-8b-step0"
    assert step0_8b[0]["tau2_model"] == cb.ev.QWEN3_8B_MODEL_SPEC
    assert cb._is_8b_policy_ckpt(step0_8b[0]) is True
