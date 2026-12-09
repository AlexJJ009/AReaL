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

    with pytest.raises(ValueError, match=">=3 GPUs"):
        cb.plan_colbench_layout("unseen", [0, 1])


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

    sp = cb.write_summary(
        tmp_path,
        [{"name": "base-sft-step0"}],
        ("ministral-3-3b", "gemma-4-e4b", "glm-4.7-flash"),
        num_tasks=1000,
    )
    txt = sp.read_text()
    assert "0.5000" in txt
    assert "2.50x" in txt
