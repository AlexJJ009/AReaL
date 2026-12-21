"""Unit tests for 3-GPU unseen cross-family evaluator."""

from __future__ import annotations

import json

import pytest

from scripts.benchmark.eval import eval_unseen_crossfamily as uc


def test_resolve_hf_snapshot_prefers_refs_main(tmp_path):
    hub = tmp_path / "models--zai-org--GLM-4.7-Flash"
    (hub / "refs").mkdir(parents=True)
    snap = hub / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (hub / "refs" / "main").write_text("abc123\n")
    assert uc.resolve_hf_snapshot(hub) == str(snap)


def test_plan_3gpu_and_1gpu_layout_external_and_local_fp8():
    ext = uc.plan_3gpu_layout("external", [0, 1, 2])
    assert ext["policy_gpu"] == 2
    assert ext["serial_1gpu"] is False
    assert ext["judge_slot"] is None
    assert [u for u, _, _ in ext["user_slots"][0]] == ["glm-4.7-flash"]
    assert [u for u, _, _ in ext["user_slots"][1]] == [
        "ministral-3-3b",
        "gemma-4-e4b",
    ]

    loc = uc.plan_3gpu_layout("local-fp8", [0, 1, 2])
    assert loc["policy_gpu"] == 2
    assert loc["judge_slot"]["gpu"] == 0
    assert [u for u, _, _ in loc["user_slots"][0]] == ["ministral-3-3b"]
    assert [u for u, _, _ in loc["user_slots"][1]] == [
        "glm-4.7-flash",
        "gemma-4-e4b",
    ]

    s1 = uc.plan_eval_layout("local-fp8", [0])
    assert s1["serial_1gpu"] is True
    assert s1["policy_gpu"] == 0
    assert s1["judge_slot"]["gpu"] == 0
    for u, plan in s1["serial_user_plans"].items():
        tot = plan["user_mem"] + plan["judge_mem"] + plan["policy_mem"]
        assert tot <= 0.93, f"VRAM budget too tight for {u}: {tot}"

    s1_ext = uc.plan_eval_layout("external", [0])
    assert s1_ext["serial_1gpu"] is True
    assert s1_ext["judge_slot"] is None
    for u, plan in s1_ext["serial_user_plans"].items():
        assert plan["judge_mem"] == 0.0
        tot = plan["user_mem"] + plan["policy_mem"]
        assert tot <= 0.91, f"External-judge 1-GPU budget too tight for {u}: {tot}"
        assert plan["policy_mem"] >= 0.34

    s1_extra = uc.plan_eval_layout("external", [0], user_order=uc.EXTRA3_USER_ORDER)
    assert set(s1_extra["serial_user_plans"]) == {
        "glm-4.6v-flash",
        "gpt-oss-20b",
        "gemma-4-12b",
    }
    for u, plan in s1_extra["serial_user_plans"].items():
        assert plan["user_mem"] + plan["policy_mem"] <= 0.90

    with pytest.raises(ValueError, match="Expected 1 or 3 GPUs"):
        uc.plan_3gpu_layout("external", [0, 1])


def test_resolve_external_judge_from_url_and_endpoint_json(tmp_path):
    key_file = tmp_path / "gw.key"
    key_file.write_text("secret-token\n")
    url, model, key = uc.resolve_external_judge(
        "http://100.96.66.203:23010/v1/",
        None,
        None,
        str(key_file),
    )
    assert url == "http://100.96.66.203:23010"
    assert model == "Qwen/Qwen3.8-27B-BF16"
    assert key == "secret-token"

    ep_json = tmp_path / "endpoint.json"
    ep_json.write_text(
        json.dumps(
            {
                "base_url": "http://100.96.1.2:23010/v1",
                "model": "Qwen/Qwen3.8-27B-BF16",
            }
        )
    )
    url2, model2, key2 = uc.resolve_external_judge(
        None, str(ep_json), None, str(key_file)
    )
    assert url2 == "http://100.96.1.2:23010"
    assert model2 == "Qwen/Qwen3.8-27B-BF16"
    assert key2 == "secret-token"

    with pytest.raises(ValueError, match="requires --judge-url"):
        uc.resolve_external_judge(None, None, None, None)


def test_write_unseen_nb_models_yaml_omits_thinking_for_ministral(tmp_path):
    cfg = tmp_path / "models.yaml"
    specs = uc.get_unseen_user_specs()
    uc.write_unseen_nb_models_yaml(
        cfg,
        "retail-m1-uacritic-bal-w20-step120",
        22020,
        specs,
        "http://127.0.0.1:30099",
        "Qwen/Qwen3.8-27B-BF16",
    )
    txt = cfg.read_text()
    assert "user_ministral_3_3b" in txt
    assert "user_gemma_4_e4b" in txt
    assert "user_glm_4_7_flash" in txt
    assert "model: Qwen/Qwen3.8-27B-BF16" in txt
    pol_block = txt.split("name: policy_agent")[1].split("user_ministral_3_3b")[0]
    assert "enable_thinking: false" in pol_block
    # Ministral block sits before user_gemma_4_e4b and must not inject enable_thinking
    min_block = txt.split("user_ministral_3_3b")[1].split("user_gemma_4_e4b")[0]
    assert "enable_thinking" not in min_block
    gemma_block = txt.split("user_gemma_4_e4b")[1].split("user_glm_4_7_flash")[0]
    assert "enable_thinking: false" in gemma_block

    cfg2 = tmp_path / "models_extra3.yaml"
    all_specs = uc.get_all_candidate_user_specs()
    uc.write_unseen_nb_models_yaml(
        cfg2,
        "base-sft-step0",
        22020,
        {u: all_specs[u] for u in uc.EXTRA3_USER_ORDER},
        "http://127.0.0.1:30099",
        "Qwen/Qwen3.8-27B-BF16",
        user_order=uc.EXTRA3_USER_ORDER,
    )
    txt2 = cfg2.read_text()
    assert "user_glm_4_6v_flash" in txt2
    assert "user_gpt_oss_20b" in txt2
    assert "user_gemma_4_12b" in txt2
    gpt_block = txt2.split("user_gpt_oss_20b")[1].split("user_gemma_4_12b")[0]
    assert "reasoning_effort: low" in gpt_block
    assert "enable_thinking" not in gpt_block


def test_compute_tau2_heterogeneity_profile(tmp_path):
    traj = tmp_path / "base-sft-step0__ministral-3-3b" / "trajectories"
    traj.mkdir(parents=True)
    (traj / "ep0.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "official_score": 1.0,
                "stop_reason": "user_stop",
                "policy_turns": 6,
                "messages": [
                    {
                        "role": "assistant",
                        "content": "Done!",
                        "usage": {"completion_tokens": 50},
                        "tool_calls": [{"name": "modify_pending_order_items"}],
                    }
                ],
            }
        )
    )
    (traj / "ep1.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "official_score": 0.0,
                "stop_reason": "timeout",
                "policy_turns": 20,
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "usage": {"completion_tokens": 150},
                        "tool_calls": [],
                    },
                    {
                        "role": "assistant",
                        "content": "Transferring...",
                        "tool_calls": [{"name": "transfer_to_human_agents"}],
                    },
                ],
            }
        )
    )
    prof = uc.compute_tau2_heterogeneity_profile(
        tmp_path / "base-sft-step0__ministral-3-3b"
    )
    assert prof is not None
    assert prof["episodes"] == 2.0
    assert prof["avg_turns"] == 13.0
    assert prof["asst_toks_win"] == 50.0
    assert prof["asst_toks_loss"] == 150.0
    assert prof["non_stop_pct"] == 50.0
    assert prof["zero_write_pct"] == 50.0
    assert prof["empty_msg_pct"] == 50.0
    assert prof["transfer_pct"] == 50.0


def test_write_summary_reads_official_overall_avg_reward(tmp_path):
    tau2_out = tmp_path / "tau2"
    nb_out = tmp_path / "noisebench-ms200"
    cell = tau2_out / "base-sft-step0__ministral-3-3b"
    cell.mkdir(parents=True)
    (cell / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "by_domain": {
                    "airline": {"pass1_mean": 0.175},
                    "retail": {"pass1_mean": 0.29375},
                },
                "official": {
                    "by_domain": {
                        "airline": {"avg_reward": 0.175},
                        "retail": {"avg_reward": 0.29375},
                    },
                    "overall": {"avg_reward": 0.25416666666666665},
                },
            }
        )
    )
    out = uc.write_summary(
        tmp_path,
        tau2_out,
        nb_out,
        [{"name": "base-sft-step0"}],
        nb_trials=1,
        max_steps=200,
        user_order=("ministral-3-3b",),
    )
    txt = out.read_text()
    assert "0.175 / 0.294 / 0.254" in txt
    assert "**0.175 / 0.294 / 0.254**" in txt


def test_write_unseen_nb_models_yaml_honors_user_max_tokens(tmp_path):
    cfg = tmp_path / "models_mt512.yaml"
    specs = uc.get_all_candidate_user_specs()
    glm_spec = dict(specs["glm-4.7-flash"])
    glm_spec["max_tokens"] = 512
    uc.write_unseen_nb_models_yaml(
        cfg,
        "base-sft-step0",
        22020,
        {"glm-4.7-flash": glm_spec},
        "http://127.0.0.1:30099",
        "Qwen/Qwen3.8-27B-BF16",
        user_order=("glm-4.7-flash",),
    )
    txt = cfg.read_text()
    glm_block = txt.split("user_glm_4_7_flash")[1].split("gpt-4o-mini")[0]
    assert "max_tokens: 512" in glm_block
    assert "max_tokens: 4096" not in glm_block


def test_plan_2gpu_layout_and_seen_users():
    all_users = uc.UNSEEN_USER_ORDER + uc.EXTRA3_USER_ORDER + uc.SEEN_USER_ORDER
    ext2 = uc.plan_eval_layout("external", [0, 1], user_order=all_users)
    assert ext2["serial_1gpu"] is False
    assert ext2["serial_by_user"] is True
    assert ext2["user_gpu"] == 0
    assert ext2["policy_gpu"] == 1
    assert ext2["judge_slot"] is None
    for u, plan in ext2["serial_user_plans"].items():
        assert plan["user_mem"] <= 0.80, f"GPU0 budget too high for {u}"
        assert plan["policy_mem"] == 0.80

    loc2 = uc.plan_eval_layout("local-fp8", [0, 1], user_order=all_users)
    assert loc2["serial_by_user"] is True
    assert loc2["user_gpu"] == 0
    assert loc2["policy_gpu"] == 1
    assert loc2["judge_slot"]["gpu"] == 0
    for u, plan in loc2["serial_user_plans"].items():
        if plan.get("judge_on_policy_gpu"):
            assert plan["user_mem"] <= 0.80, f"GPU0 budget too high for {u}"
            assert plan["judge_mem"] + plan["policy_mem"] <= 0.90, (
                f"GPU1 local-fp8+policy budget too tight for {u}"
            )
        else:
            assert plan["user_mem"] + plan["judge_mem"] <= 0.88, (
                f"GPU0 local-fp8 budget too tight for {u}"
            )
            assert plan["policy_mem"] == 0.80


def test_adjust_serial_plan_for_8b_policy_respects_vram_bounds():
    all_users = uc.UNSEEN_USER_ORDER + uc.EXTRA3_USER_ORDER + uc.SEEN_USER_ORDER
    ckpt_8b = [{"name": "qwen3-8b-step0", "tau2_model": "openai/Qwen/Qwen3-8B"}]
    for judge_mode in ("external", "local-8b", "local-fp8"):
        layout = uc.plan_eval_layout(judge_mode, [0], user_order=all_users)
        for u, base_plan in layout["serial_user_plans"].items():
            adj = uc._adjust_serial_plan_for_policy(base_plan, ckpt_8b)
            tot = adj["user_mem"] + adj["judge_mem"] + adj["policy_mem"]
            assert tot <= 0.90 + 1e-6, f"1-GPU 8B {judge_mode} {u} exceeded 0.90: {tot}"
            if judge_mode == "local-fp8" and u == "glm-4.7-flash":
                assert adj["user_mem"] >= 0.46
                assert adj["judge_mem"] >= 0.24
                assert adj["policy_mem"] >= 0.20
            elif judge_mode == "local-8b" and u == "glm-4.7-flash":
                assert adj["user_mem"] >= 0.46
                assert adj["judge_mem"] >= 0.18
                assert adj["policy_mem"] >= 0.26
            else:
                assert adj["policy_mem"] >= 0.28, (
                    f"1-GPU 8B {judge_mode} {u} policy_mem={adj['policy_mem']} < 0.28"
                )


def test_write_summary_nb_domains_retail_completeness(tmp_path, monkeypatch):
    import json

    tau2_out = tmp_path / "tau2"
    nb_out = tmp_path / "noisebench-ms200"
    summary_json = tmp_path / "unseen_eval_summary.json"
    ckpts = [{"name": "retail-vapo-step120"}]
    users = ("ministral-3-3b",)

    monkeypatch.setattr(uc, "is_tau2_done", lambda *a, **kw: True)
    done_conds: set[tuple[str, str]] = set()
    monkeypatch.setattr(
        uc,
        "is_nb_done",
        lambda _dir, _ckpt, _u, dom, cond, _tr: (dom, cond) in done_conds,
    )

    t2_cell = tau2_out / "retail-vapo-step120__ministral-3-3b"
    t2_cell.mkdir(parents=True)
    (t2_cell / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "by_domain": {
                    "airline": {"pass1_mean": 0.30},
                    "retail": {"pass1_mean": 0.45},
                },
                "official": {"overall": {"avg_reward": 0.38}},
            }
        )
    )
    nb_cell = nb_out / "retail-vapo-step120" / "ministral-3-3b"
    nb_cell.mkdir(parents=True)
    for idx, (cond_name, _, _, _) in enumerate(uc.ev.NB_CONDITIONS):
        (nb_cell / f"retail_{cond_name}.json").write_text(
            json.dumps({"simulations": [{"reward_info": {"reward": 0.5}}]})
        )
        if idx < len(uc.ev.NB_CONDITIONS) - 1:
            done_conds.add(("retail", cond_name))

    # 11/12 Retail conditions done -> incomplete
    uc.write_summary(
        tmp_path,
        tau2_out,
        nb_out,
        ckpts,
        nb_trials=1,
        max_steps=200,
        user_order=users,
        summary_json_path=summary_json,
        nb_domains=("retail",),
    )
    payload_partial = json.loads(summary_json.read_text())
    assert payload_partial["complete"] is False
    assert payload_partial["nb_domains"] == ["retail"]

    # All 12/12 Retail conditions done (0 Airline files) -> complete=True under nb_domains=("retail",)
    done_conds.add(("retail", uc.ev.NB_CONDITIONS[-1][0]))
    out_md = uc.write_summary(
        tmp_path,
        tau2_out,
        nb_out,
        ckpts,
        nb_trials=1,
        max_steps=200,
        user_order=users,
        summary_json_path=summary_json,
        nb_domains=("retail",),
    )
    payload_done = json.loads(summary_json.read_text())
    assert payload_done["complete"] is True
    assert "12/12" in out_md.read_text()


def test_retail_only_tau2_eval_and_prune_best_latest(tmp_path):
    import json

    from scripts.eval import prune_tau2_ckpts_best_latest as pr

    run_root = tmp_path / "ppo-runs/user-aware-ppo/retail-vapo-3user-memory-w30"
    def_dir = (
        run_root
        / "checkpoints/root/tau2-multi-user-ppo/retail-vapo-3user-memory-w30/default"
    )
    tau2_out = tmp_path / "eval-runs/tau2"
    nb_out = tmp_path / "eval-runs/noisebench-ms200"
    seen_users = ("qwen3-4b", "qwen35-4b", "qwen38-27b")

    for step, gstep, score in ((10, 9, 0.42), (20, 19, 0.51), (30, 29, 0.48)):
        cdir = def_dir / f"epoch{step // 5}epochstep4globalstep{gstep}"
        cdir.mkdir(parents=True)
        (cdir / "config.json").write_text("{}")
        cname = f"retail-vapo-3user-memory-w30-step{step}"
        for u in seen_users:
            cell = tau2_out / f"{cname}__{u}"
            cell.mkdir(parents=True)
            # Retail-only summary.json: NO 'airline' key in by_domain!
            (cell / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "by_domain": {"retail": {"pass1_mean": score}},
                        "official": {"overall": {"avg_reward": score}},
                    }
                )
            )
            assert uc.is_tau2_done(tau2_out, cname, u, tau2_domains=("retail",)) is True
            assert (
                uc.is_tau2_done(tau2_out, cname, u, tau2_domains=("airline", "retail"))
                is False
            )

    curve = pr.build_tau2_curve_summary(
        run_root, tau2_out, seen_users=seen_users, best_metric="auto"
    )
    assert curve["all_steps_complete"] is True
    assert curve["best_metric"] == "retail"
    assert (
        curve["best_checkpoint"]["eval_ckpt_name"]
        == "retail-vapo-3user-memory-w30-step20"
    )
    assert (
        curve["latest_checkpoint"]["eval_ckpt_name"]
        == "retail-vapo-3user-memory-w30-step30"
    )
    pr.write_curve_summary_files(run_root, curve)
    assert "- / 0.510 / 0.510" in (run_root / "eval_curve_summary.md").read_text()

    sum_json = run_root / "unseen_eval_summary.json"
    uc.write_summary(
        tmp_path / "eval-runs",
        tau2_out,
        nb_out,
        [{"name": "retail-vapo-3user-memory-w30-step20"}],
        nb_trials=1,
        max_steps=200,
        user_order=seen_users,
        summary_json_path=sum_json,
        skip_nb=True,
        tau2_domains=("retail",),
    )
    unseen_payload = json.loads(sum_json.read_text())
    assert unseen_payload["complete"] is True
    assert unseen_payload["tau2_domains"] == ["retail"]
    assert unseen_payload["checkpoints"][0]["macro_airline"] is None
    assert abs(unseen_payload["checkpoints"][0]["macro_retail"] - 0.51) < 1e-6
