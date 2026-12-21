# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for OnlineUserMemory, stratified multi-user routing, and User-Aware PPO."""

import math
from collections import Counter

import pytest
import torch

from examples.tau2.user_memory import (
    EpochStratifiedUserDataset,
    OnlineUserMemory,
    normalize_user_pool,
)


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [ord(c) for c in text]


def _make_group(
    user_id: int,
    reward: float,
    values: list[float],
    loss_mask: list[int],
    *,
    is_padding: bool = False,
) -> dict[str, torch.Tensor]:
    seq_len = len(loss_mask)
    g: dict[str, torch.Tensor] = {
        "input_ids": torch.ones((1, seq_len), dtype=torch.long),
        "attention_mask": torch.ones((1, seq_len), dtype=torch.bool),
        "loss_mask": torch.tensor([loss_mask], dtype=torch.bool),
        "rewards": torch.tensor([reward], dtype=torch.float32),
        "values": torch.tensor([values], dtype=torch.float32),
        "user_id": torch.tensor([user_id], dtype=torch.int64),
    }
    if is_padding:
        g["is_padding"] = torch.ones((1, seq_len), dtype=torch.bool)
    return g


def test_stratified_dataset_balances_windows_and_rotates_across_epochs():
    base = [{"task_id": f"t{i}", "domain": "airline"} for i in range(90)]
    ds = EpochStratifiedUserDataset(base, num_users=3, mode="stratified", seed=7)

    # Every contiguous window of 30 rows is strictly 10/10/10.
    e0_rows = [ds[i] for i in range(len(ds))]
    assert Counter(r["user_id"] for r in e0_rows[:30]) == {0: 10, 1: 10, 2: 10}
    assert Counter(r["user_id"] for r in e0_rows[30:60]) == {0: 10, 1: 10, 2: 10}
    assert Counter(r["user_id"] for r in e0_rows[60:90]) == {0: 10, 1: 10, 2: 10}

    # Across 3 consecutive epochs, every single task visits all 3 users exactly once.
    seen_per_task: dict[str, set[int]] = {f"t{i}": set() for i in range(90)}
    for epoch in range(3):
        ds.set_epoch(epoch)
        for i in range(len(ds)):
            r = ds[i]
            seen_per_task[r["task_id"]].add(r["user_id"])
    assert all(users == {0, 1, 2} for users in seen_per_task.values())


def test_async_ema_count_scaling_and_zero_sample_skip():
    mem = OnlineUserMemory(
        ["u0", "u1"], window_long=200.0, window_short=32.0, shrink_n0=0.0
    )
    # Cold start: first batch initializes directly.
    mem.update_user(0, [1.0, 0.0, 1.0, 1.0], [0.1, 0.2, 0.1, 0.0])
    assert mem.states[0].n == 4
    assert math.isclose(mem.states[0].long_sr, 0.75)
    assert math.isclose(mem.states[0].short_sr, 0.75)
    assert math.isclose(mem.states[0].long_res_var, 0.1)

    # Zero samples: no change.
    mem.update_user(0, [], [])
    assert mem.states[0].n == 4

    # Small batch m=2: alpha_L = 1 - exp(-2/200), alpha_S = 1 - exp(-2/32).
    mem.update_user(0, [0.0, 0.0], [0.5, 0.5])
    a_l = 1.0 - math.exp(-2.0 / 200.0)
    a_s = 1.0 - math.exp(-2.0 / 32.0)
    assert math.isclose(mem.states[0].long_sr, (1.0 - a_l) * 0.75)
    assert math.isclose(mem.states[0].short_sr, (1.0 - a_s) * 0.75)
    assert math.isclose(mem.states[0].long_res_var, (1.0 - a_l) * 0.1 + a_l * 0.5)
    assert mem.states[0].n == 6


def test_method1_user_bal_and_user_seq_exact_global_denominator_equivalence():
    # User 0 has 1 long trajectory (T=10), User 1 has 2 short trajectories (T=2, T=3 -> N_1=5).
    # Total N_total = 15. Token losses are arbitrary per-token values.
    losses = [
        [1.0] * 10,  # u0, T=10, sum=10, mean=1.0
        [2.0, 4.0],  # u1, T=2, sum=6, mean=3.0
        [3.0, 3.0, 6.0],  # u1, T=3, sum=12, mean=4.0
    ]
    user_ids = [0, 1, 1]
    token_counts = [10, 2, 3]
    n_total = sum(token_counts)

    # Method 1: user_bal -> 0.5 * (10/10) + 0.5 * ((6+12)/5) = 0.5 * 1.0 + 0.5 * 3.6 = 2.3
    mem_bal = OnlineUserMemory(["u0", "u1"], loss_agg_mode="user_bal")
    c_bal, w_bal, _ = mem_bal.compute_weights(
        user_ids=user_ids,
        rewards=[1.0, 0.0, 1.0],
        residuals=[0.0, 0.0, 0.0],
        token_counts=token_counts,
        is_valid=[True, True, True],
    )
    assert w_bal == {0: 0.5, 1: 0.5}
    token_mean_weighted = (
        sum(c * sum(ls) for c, ls in zip(c_bal, losses, strict=True)) / n_total
    )
    expected_bal = 0.5 * (10.0 / 10.0) + 0.5 * ((6.0 + 12.0) / 5.0)
    assert math.isclose(token_mean_weighted, expected_bal, rel_tol=1e-6)

    # Method 1b: user_seq -> 0.5 * (1.0) + 0.5 * (0.5 * (3.0 + 4.0)) = 0.5 + 1.75 = 2.25
    mem_seq = OnlineUserMemory(["u0", "u1"], loss_agg_mode="user_seq")
    c_seq, _, _ = mem_seq.compute_weights(
        user_ids=user_ids,
        rewards=[1.0, 0.0, 1.0],
        residuals=[0.0, 0.0, 0.0],
        token_counts=token_counts,
        is_valid=[True, True, True],
    )
    seq_weighted = (
        sum(c * sum(ls) for c, ls in zip(c_seq, losses, strict=True)) / n_total
    )
    expected_seq = 0.5 * 1.0 + 0.5 * (0.5 * (3.0 + 4.0))
    assert math.isclose(seq_weighted, expected_seq, rel_tol=1e-6)


def test_method2_user_weight_matches_feishu_doc_example():
    # Feishu doc hand-calculated example:
    # delta = 0.5, scores = [0.8, 0.6, 0.4, 0.2] -> weights = [0.325, 0.275, 0.225, 0.175].
    mem = OnlineUserMemory(
        ["u0", "u1", "u2", "u3"],
        shrink_n0=0.0,
        ev_eps=1e-12,
        lambda_p=0.0,
        weight_delta=0.5,
        loss_agg_mode="user_weight",
    )
    # Set p_long = 0.5 (var = 0.25) so EV_u = 1 - res_var / 0.25 = target_score.
    targets = [0.8, 0.6, 0.4, 0.2]
    for u, score in enumerate(targets):
        mem.states[u].n = 100
        mem.states[u].long_sr = 0.5
        mem.states[u].short_sr = 0.5
        mem.states[u].long_res_var = 0.25 * (1.0 - score)
    _, w_by_user, _ = mem.compute_weights(
        user_ids=[0, 1, 2, 3],
        rewards=[1.0, 1.0, 0.0, 0.0],
        residuals=[0.0, 0.0, 0.0, 0.0],
        token_counts=[10, 10, 10, 10],
        is_valid=[True, True, True, True],
    )
    expected = [0.325, 0.275, 0.225, 0.175]
    for u, exp_w in enumerate(expected):
        assert math.isclose(w_by_user[u], exp_w, rel_tol=1e-6)


def test_method3_traj_huber_warmup_and_failure_gating():
    mem = OnlineUserMemory(
        ["u0"],
        ev_eps=1e-8,
        eta_warmup_steps=2,
        loss_agg_mode="traj_huber",
        eta_in_denom=False,
    )
    mem.states[0].n = 50
    mem.states[0].long_res_var = 0.09  # bar_e = 0.3

    # Before warmup (step=0 < 2): all eta_i == 1.0.
    _, _, etas_warm = mem.compute_weights(
        user_ids=[0, 0, 0],
        rewards=[1.0, 0.0, 0.0],
        residuals=[0.9, -0.6, -0.2],
        token_counts=[10, 10, 10],
        is_valid=[True, True, True],
    )
    assert etas_warm[0] == [1.0, 1.0, 1.0]

    # After warmup (step=2):
    # - i=0 (R=1.0 success): eta = 1.0 even though |e|=0.9 > 0.3
    # - i=1 (R=0.0 failure, |e|=0.6 > 0.3): eta = 0.3 / 0.6 = 0.5
    # - i=2 (R=0.0 failure, |e|=0.2 <= 0.3): eta = 0.3 / 0.3 = 1.0
    mem.step = 2
    c_num, _, etas = mem.compute_weights(
        user_ids=[0, 0, 0],
        rewards=[1.0, 0.0, 0.0],
        residuals=[0.9, -0.6, -0.2],
        token_counts=[10, 10, 10],
        is_valid=[True, True, True],
    )
    assert math.isclose(etas[0][0], 1.0, rel_tol=1e-6)
    assert math.isclose(etas[0][1], 0.5, rel_tol=1e-6)
    assert math.isclose(etas[0][2], 1.0, rel_tol=1e-6)
    # Numerator-only (eta_in_denom=False): D_0 = 30 = N_total -> c_i = eta_i (no success inflation).
    assert math.isclose(c_num[0], 1.0, rel_tol=1e-6)
    assert math.isclose(c_num[1], 0.5, rel_tol=1e-6)
    assert math.isclose(c_num[2], 1.0, rel_tol=1e-6)

    # Denominator-weighted (eta_in_denom=True): D_0 = 10 + 5 + 10 = 25 -> c_i = eta_i * (30/25).
    mem.eta_in_denom = True
    c_den, _, _ = mem.compute_weights(
        user_ids=[0, 0, 0],
        rewards=[1.0, 0.0, 0.0],
        residuals=[0.9, -0.6, -0.2],
        token_counts=[10, 10, 10],
        is_valid=[True, True, True],
    )
    assert math.isclose(c_den[0], 1.2, rel_tol=1e-6)
    assert math.isclose(c_den[1], 0.6, rel_tol=1e-6)
    assert math.isclose(c_den[2], 1.2, rel_tol=1e-6)


def test_process_batch_uses_rolled_loss_mask_and_ignores_padding():
    # loss_mask = [0, 0, 1, 1, 0] -> rolled(-1) = [0, 1, 1, 0, 0]
    # values    = [9, 0.4, 0.6, 9, 9] -> mean V over rolled action positions = (0.4 + 0.6)/2 = 0.5
    # reward = 1.0 -> residual = 0.5, residual^2 = 0.25
    mem = OnlineUserMemory(["u0", "u1"], shrink_n0=0.0, loss_agg_mode="user_bal")
    g_real = _make_group(
        0, reward=1.0, values=[9.0, 0.4, 0.6, 9.0, 9.0], loss_mask=[0, 0, 1, 1, 0]
    )
    g_pad = _make_group(
        1,
        reward=0.0,
        values=[0.0, 0.0, 0.0, 0.0, 0.0],
        loss_mask=[0, 1, 1, 0, 0],
        is_padding=True,
    )
    stats = mem.process_batch([g_real, g_pad])
    assert mem.states[0].n == 1
    assert mem.states[1].n == 0  # padding excluded
    assert math.isclose(mem.states[0].long_res_var, 0.25, rel_tol=1e-6)
    assert torch.allclose(g_real["user_aware_weight"], torch.ones((1, 5)))
    assert torch.allclose(g_pad["user_aware_weight"], torch.zeros((1, 5)))
    assert stats["user_memory/u0/batch_episodes"] == 1.0
    assert stats["user_memory/u1/batch_episodes"] == 0.0


def test_critic_memory_prefix_composes_with_scenario_and_recovers():
    mem = OnlineUserMemory(["qwen3-4b", "qwen38-27b"], loss_agg_mode="user_bal")
    mem.update_user(0, [0.0, 1.0], [0.25, 0.25])
    tok = _DummyTokenizer()

    # Without scenario prefix
    g0 = _make_group(0, 1.0, [0.5, 0.5, 0.5], [0, 1, 1])
    # With existing scenario prefix
    g1 = _make_group(1, 0.0, [0.5, 0.5, 0.5], [0, 1, 1])
    scenario_ids = [999, 998, 997]
    g1["critic_prefix_input_ids"] = torch.tensor([scenario_ids], dtype=torch.long)
    g1["critic_prefix_lengths"] = torch.tensor([3], dtype=torch.long)

    mem.attach_critic_memory_prefix([g0, g1], tok, include_user_name=True)
    # g0 has memory prefix containing user_name: qwen3-4b
    text0 = "".join(
        chr(x)
        for x in g0["critic_prefix_input_ids"][
            0, : g0["critic_prefix_lengths"][0]
        ].tolist()
    )
    assert "user_name: qwen3-4b" in text0
    assert "long_term_success_rate:" in text0
    # g1 has memory prefix followed by original scenario suffix
    seq1 = g1["critic_prefix_input_ids"][0, : g1["critic_prefix_lengths"][0]].tolist()
    assert seq1[-3:] == scenario_ids

    # Recovery round-trip
    restored = OnlineUserMemory(["qwen3-4b", "qwen38-27b"], loss_agg_mode="user_bal")
    restored.load_state_dict(mem.state_dict())
    assert restored.state_dict() == mem.state_dict()


def test_explained_variance_cold_start_consistency_and_recovery_guard():
    # Cold start with 2 zero-reward failures (long_sr=0, long_res_var=0.05) while
    # another user has 100 successes (global_mean_sr ~ 0.98): EV must stay 0.0,
    # never fabricated toward 1.0 by mismatched shrinkage.
    mem = OnlineUserMemory(["u0", "u1"], shrink_n0=10.0, ev_eps=1e-4)
    mem.update_user(0, [0.0, 0.0], [0.05, 0.05])
    mem.update_user(1, [1.0] * 100, [0.0] * 100)
    assert mem.explained_variance(0) == 0.0

    # Recovery rejects mismatched hyperparameters.
    bad_restore = OnlineUserMemory(["u0", "u1"], shrink_n0=5.0, ev_eps=1e-4)
    with pytest.raises(ValueError, match="Incompatible OnlineUserMemory config"):
        bad_restore.load_state_dict(mem.state_dict())


def test_rollout_controller_destroy_deletes_workers_when_rpc_fails():
    """Regression: failed destroy RPC (e.g. rollout/1 already closed) must not skip worker teardown."""
    import threading

    from areal.infra.controller.rollout_controller import RolloutController

    deleted_roles: list[str] = []

    class _DummyScheduler:
        def delete_workers(self, role: str) -> None:
            deleted_roles.append(role)

    ctrl = object.__new__(RolloutController)
    ctrl._dispatcher = None
    ctrl._stop_callback_server = lambda: None
    ctrl._collective_rpc = lambda *a, **kw: (_ for _ in ()).throw(
        ConnectionError("Cannot connect to host 10.102.216.29:10278")
    )
    ctrl._worker_role = "rollout"
    ctrl._proxy_started = True
    ctrl.scheduler = _DummyScheduler()
    ctrl.workers = ["w0", "w1"]
    ctrl.proxy_workers = ["p0", "p1"]
    ctrl.proxy_addrs = ["a0", "a1"]
    ctrl._stop_proxy_gateway = lambda: None
    ctrl._futures_lock = threading.Lock()
    ctrl._pending_futures = {}

    ctrl.destroy()
    assert deleted_roles == ["rollout", "proxy-rollout"]
    assert ctrl.workers == []
    assert ctrl._proxy_started is False


def test_normalize_user_pool_rejects_duplicate_names():
    with pytest.raises(ValueError, match="Duplicate user names"):
        normalize_user_pool(
            [
                {
                    "name": "u",
                    "user_llm": "a",
                    "user_llm_base_url": "http://127.0.0.1:1/v1",
                },
                {
                    "name": "u",
                    "user_llm": "b",
                    "user_llm_base_url": "http://127.0.0.1:2/v1",
                },
            ]
        )


def test_floor_softmax_user_high_sr_and_dro():
    """Floor+softmax weighting preserves exact w_min floor, sum=1, and token conservation."""
    for mode in ("user_high_sr", "user_dro"):
        mem = OnlineUserMemory(
            ["weak", "med", "strong"],
            shrink_n0=0.0,
            weight_floor=0.20,
            weight_tau=0.10,
            loss_agg_mode=mode,
        )
        # Seed known long_sr = [0.40, 0.50, 0.65]
        mem.update_user(0, [1.0] * 40 + [0.0] * 60, [0.1] * 100)
        mem.update_user(1, [1.0] * 50 + [0.0] * 50, [0.1] * 100)
        mem.update_user(2, [1.0] * 65 + [0.0] * 35, [0.1] * 100)

        toks = [100, 150, 250]
        c_weights, w_by_user, _ = mem.compute_weights(
            user_ids=[0, 1, 2],
            rewards=[0.0, 1.0, 1.0],
            residuals=[-0.4, 0.5, 0.35],
            token_counts=toks,
            is_valid=[True, True, True],
        )
        assert math.isclose(sum(w_by_user.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
        assert all(w >= 0.20 for w in w_by_user.values())
        if mode == "user_high_sr":
            assert w_by_user[2] > w_by_user[1] > w_by_user[0]
            assert math.isclose(w_by_user[2], 0.5063, abs_tol=1e-3)
            assert math.isclose(w_by_user[1], 0.2683, abs_tol=1e-3)
            assert math.isclose(w_by_user[0], 0.2254, abs_tol=1e-3)
        else:
            assert w_by_user[0] > w_by_user[1] > w_by_user[2]
        # Exact global-denominator conservation: (c_i * T_i) / N_total == w_u
        n_total = sum(toks)
        for u, (cw, tc) in enumerate(zip(c_weights, toks, strict=True)):
            assert math.isclose(cw * tc / n_total, w_by_user[u], rel_tol=1e-9)


def test_floor_softmax_rejects_invalid_floor_or_tau():
    with pytest.raises(ValueError, match="Invalid OnlineUserMemory"):
        OnlineUserMemory(["a", "b"], weight_tau=0.0, loss_agg_mode="user_high_sr")
    mem = OnlineUserMemory(
        ["a", "b", "c"],
        weight_floor=0.35,
        weight_tau=0.10,
        loss_agg_mode="user_high_sr",
    )
    with pytest.raises(ValueError, match="strictly less than 1.0"):
        mem.compute_weights(
            user_ids=[0, 1, 2],
            rewards=[1.0, 0.0, 1.0],
            residuals=[0.0, 0.0, 0.0],
            token_counts=[10, 10, 10],
            is_valid=[True, True, True],
        )


def test_group_mixed_dataset_and_within_group_cycling():
    """group_mixed rotates starting user per prompt and cycles (uid + sample_idx) % K."""
    base = [{"task_id": f"t{i}", "domain": "retail"} for i in range(18)]
    ds = EpochStratifiedUserDataset(base, num_users=3, mode="group_mixed", seed=42)

    # Starting user_ids across prompts are balanced 1/3 each, so across any 3-prompt
    # slice x 8 rollouts = 24 episodes, each user appears exactly 8 times.
    total_counts: Counter[int] = Counter()
    for i in range(18):
        start_uid = ds[i]["user_id"]
        group_uids = [(start_uid + s) % 3 for s in range(8)]
        assert len(set(group_uids)) == 3
        total_counts.update(group_uids)
    assert total_counts == {0: 48, 1: 48, 2: 48}


def test_checkpoint_sweeper_best_latest_and_fallback(tmp_path):
    """checkpoint_sweep_once preserves best (by 27B async-eval) + latest in best_latest mode."""
    import json
    import subprocess
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "tau2"
        / "run_user_aware_ppo.sh"
    )
    run_root = tmp_path / "arm-test"
    default_dir = run_root / "checkpoints" / "root" / "exp" / "arm" / "default"
    eval_dir = run_root / "evidence" / "async-eval"
    eval_dir.mkdir(parents=True)

    # Create 4 checkpoints: steps 10, 20, 30, 40 (globalstep 9, 19, 29, 39).
    names = [
        "epoch1epochstep4globalstep9",
        "epoch3epochstep4globalstep19",
        "epoch5epochstep4globalstep29",
        "epoch7epochstep4globalstep39",
    ]
    scores = [0.40, 0.72, 0.65, 0.58]  # step 20 (globalstep19) is best!
    for idx, (name, score) in enumerate(zip(names, scores, strict=True), start=1):
        ckpt = default_dir / name
        ckpt.mkdir(parents=True)
        (ckpt / "config.json").write_text("{}", encoding="utf-8")
        (eval_dir / f"{idx * 10}.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "version": idx * 10,
                    "checkpoint_path": str(ckpt),
                    "metrics": {
                        "eval/reward_mean": score,
                        "eval/retail/reward_mean": score,
                    },
                }
            ),
            encoding="utf-8",
        )

    # Extract and invoke resolve_best_checkpoint_name + checkpoint_sweep_once.
    bash_cmd = (
        f"eval \"$(awk '/^resolve_best_checkpoint_name\\(\\)/,/^SWEEPER_PID=/' {script} "
        f"| sed '$d')\"\n"
        f'checkpoint_sweep_once "{run_root}/checkpoints" 2 "{run_root}" best_latest eval/retail/reward_mean\n'
    )
    subprocess.run(["bash", "-euo", "pipefail", "-c", bash_cmd], check=True)
    remaining = sorted(p.name for p in default_dir.iterdir())
    assert remaining == [
        "epoch3epochstep4globalstep19",  # best (0.72)
        "epoch7epochstep4globalstep39",  # latest (step 40)
    ]

    # Verify fallback to newest 2 when mode=latest.
    step50 = default_dir / "epoch9epochstep4globalstep49"
    step50.mkdir()
    (step50 / "config.json").write_text("{}", encoding="utf-8")
    bash_cmd_latest = (
        f"eval \"$(awk '/^resolve_best_checkpoint_name\\(\\)/,/^SWEEPER_PID=/' {script} "
        f"| sed '$d')\"\n"
        f'checkpoint_sweep_once "{run_root}/checkpoints" 2 "{run_root}" latest eval/retail/reward_mean\n'
    )
    subprocess.run(["bash", "-euo", "pipefail", "-c", bash_cmd_latest], check=True)
    remaining_latest = sorted(p.name for p in default_dir.iterdir())
    assert remaining_latest == [
        "epoch7epochstep4globalstep39",
        "epoch9epochstep4globalstep49",
    ]


def test_user_seq_min_tokens_floor_clamps_short_trajectories():
    mem = OnlineUserMemory(["u0", "u1"], loss_agg_mode="user_seq", seq_min_tokens=128)
    # u0 has one very short failure (T=16 < 128) and one normal traj (T=256 >= 128);
    # u1 has one normal traj (T=200). Total N = 472.
    c_weights, w_by_user, _ = mem.compute_weights(
        user_ids=[0, 0, 1],
        rewards=[0.0, 1.0, 1.0],
        residuals=[-0.4, 0.6, 0.5],
        token_counts=[16, 256, 200],
        is_valid=[True, True, True],
    )
    n_total = 16 + 256 + 200
    assert math.isclose(w_by_user[0], 0.5)
    assert math.isclose(w_by_user[1], 0.5)
    # Short traj denominator clamped to 128 instead of 16
    assert math.isclose(c_weights[0], 0.5 * 0.5 * (n_total / 128))
    # Normal trajs use exact length T_i
    assert math.isclose(c_weights[1], 0.5 * 0.5 * (n_total / 256))
    assert math.isclose(c_weights[2], 0.5 * 1.0 * (n_total / 200))


def test_warmup_memory_warm_start_allows_loss_agg_mode_change(tmp_path):
    from examples.tau2.user_memory import load_user_memory_init_file

    warmup_mem = OnlineUserMemory(
        ["qwen3-4b", "qwen35-4b", "qwen38-27b"], loss_agg_mode="none"
    )
    warmup_mem.update_user(0, [0.0, 1.0, 0.0, 1.0], [0.2, 0.1, 0.2, 0.1])
    warmup_mem.update_user(1, [1.0, 1.0, 0.0, 1.0], [0.1, 0.1, 0.2, 0.1])
    warmup_mem.update_user(2, [1.0, 1.0, 1.0, 0.0], [0.05, 0.05, 0.05, 0.25])
    warmup_mem.step = 30

    # Standalone user_memory_state.json
    standalone = warmup_mem.save_state_file(tmp_path / "user_memory_state.json")
    loaded_standalone = load_user_memory_init_file(standalone)

    # Also supports recover trainer_state.json wrapper
    trainer_state = tmp_path / "trainer_state.json"
    import json

    trainer_state.write_text(json.dumps({"user_memory": warmup_mem.state_dict()}))
    loaded_wrapped = load_user_memory_init_file(trainer_state)
    assert loaded_standalone == loaded_wrapped

    # RL run with different loss_agg_mode & seq_min_tokens loads calibrated stats cleanly
    rl_mem = OnlineUserMemory(
        ["qwen3-4b", "qwen35-4b", "qwen38-27b"],
        loss_agg_mode="user_seq",
        seq_min_tokens=128,
    )
    rl_mem.load_stats_from_state_dict(loaded_standalone)
    assert rl_mem.step == 0
    assert rl_mem.states[0].n == 4
    assert math.isclose(rl_mem.states[2].long_sr, 0.75)

    # Strict crash recovery still rejects config mismatch
    with pytest.raises(ValueError, match="Incompatible OnlineUserMemory config"):
        rl_mem.load_state_dict(loaded_standalone)


def test_user_memory_process_batch_logs_val_bias_tokens_win_loss_and_behavior():
    # Two episodes for u0: one win (len=2, V=0.4 -> bias=-0.6) and one loss (len=4, V=0.6 -> bias=+0.6)
    g_win = _make_group(
        0, reward=1.0, values=[0.4, 0.4, 0.4, 0.4, 0.4], loss_mask=[0, 1, 1, 0, 0]
    )
    g_win["ep_zero_write"] = torch.tensor([0], dtype=torch.int64)
    g_win["ep_empty_msg"] = torch.tensor([0], dtype=torch.int64)
    g_win["ep_non_stop"] = torch.tensor([0], dtype=torch.int64)
    g_win["ep_transfer"] = torch.tensor([0], dtype=torch.int64)

    g_loss = _make_group(
        0, reward=0.0, values=[0.6, 0.6, 0.6, 0.6, 0.6], loss_mask=[0, 1, 1, 1, 1]
    )
    g_loss["ep_zero_write"] = torch.tensor([1], dtype=torch.int64)
    g_loss["ep_empty_msg"] = torch.tensor([1], dtype=torch.int64)
    g_loss["ep_non_stop"] = torch.tensor([1], dtype=torch.int64)
    g_loss["ep_transfer"] = torch.tensor([1], dtype=torch.int64)

    mem = OnlineUserMemory(["u0"], loss_agg_mode="user_seq", seq_min_tokens=2)
    stats = mem.process_batch([g_win, g_loss])

    assert math.isclose(stats["critic/u0/val_bias"], 0.0, abs_tol=1e-6)
    assert math.isclose(stats["user_memory/u0/asst_tokens_win_mean"], 2.0)
    assert math.isclose(stats["user_memory/u0/asst_tokens_loss_mean"], 4.0)
    assert math.isclose(stats["user_memory/u0/asst_tokens_loss_win_ratio"], 2.0)
    assert math.isclose(stats["user_memory/u0/total_tokens_mean"], 5.0)
    assert math.isclose(stats["rollout/u0/zero_write_rate"], 0.5)
    assert math.isclose(stats["rollout/u0/empty_msg_rate"], 0.5)
    assert math.isclose(stats["rollout/u0/non_stop_rate"], 0.5)
    assert math.isclose(stats["rollout/u0/transfer_rate"], 0.5)


def test_episode_behavior_flags_detects_write_empty_nonstop_and_transfer():
    from types import SimpleNamespace

    from examples.tau2.user_memory import episode_behavior_flags

    msgs_good = [
        SimpleNamespace(
            role="assistant",
            content="Checking order",
            tool_calls=[SimpleNamespace(name="get_order_details")],
        ),
        SimpleNamespace(
            role="assistant",
            content="Updated",
            tool_calls=[SimpleNamespace(name="modify_pending_order_items")],
        ),
    ]
    assert episode_behavior_flags(msgs_good, "user_stop") == {
        "ep_zero_write": 0,
        "ep_empty_msg": 0,
        "ep_non_stop": 0,
        "ep_transfer": 0,
    }

    msgs_bad = [
        SimpleNamespace(role="assistant", content="   ", tool_calls=[]),
        SimpleNamespace(
            role="assistant",
            content="",
            tool_calls=[SimpleNamespace(name="transfer_to_human_agents")],
        ),
    ]
    assert episode_behavior_flags(msgs_bad, "timeout") == {
        "ep_zero_write": 1,
        "ep_empty_msg": 1,
        "ep_non_stop": 1,
        "ep_transfer": 1,
    }


def test_actor_per_user_grad_cosine_acute_and_obtuse():
    from types import SimpleNamespace

    from areal.api.cli_args import MicroBatchSpec, PPOActorConfig
    from areal.trainer.ppo.actor import PPOActor, _expand_token_user_ids
    from areal.utils.data import MicroBatchList

    # 1. Verify _expand_token_user_ids on packed & padded layouts
    packed_uids = _expand_token_user_ids(
        {
            "user_id": torch.tensor([0, 2]),
            "cu_seqlens": torch.tensor([0, 2, 5], dtype=torch.int32),
        },
        torch.ones(5, dtype=torch.bool),
    )
    assert packed_uids is not None and packed_uids.tolist() == [0, 0, 2, 2, 2]

    # 2. Verify exact cosine (+1.0 for same-sign advantages, -1.0 for opposite-sign advantages)
    class _ToyEngine:
        def __init__(self):
            self.device = torch.device("cpu")
            self.dp_group = None
            self.world_mesh = None
            self.parallel_helper = SimpleNamespace(dp_size=1)
            self.model = torch.nn.Linear(2, 4, bias=False)
            torch.nn.init.ones_(self.model.weight)

        def optimizer_zero_grad(self):
            self.model.zero_grad(set_to_none=True)

        def _prepare_mb_list(self, data):
            return MicroBatchList(
                data=data,
                mb_spec=MicroBatchSpec(n_mbs=1),
                mbs=[data],
                group_lens=[data["input_ids"].shape[0]],
            )

        def _compute_logprobs_and_loss(
            self,
            logits,
            ctx,
            loss_fn,
            loss_weight_fn,
            total_loss_weight,
            loss_multiplier=1.0,
        ):
            logp = torch.log_softmax(logits, dim=-1)[..., 0]
            ent = torch.zeros_like(logp)
            loss = loss_fn(logp, ent, ctx.mb_input)
            w = loss_weight_fn(ctx.mb_input)
            return loss * (w / total_loss_weight) * loss_multiplier

        def forward_backward_batch(self, mb_list, process_output, forward_only=False):
            for mb in mb_list.mbs:
                x = torch.ones((mb["input_ids"].shape[0], mb["input_ids"].shape[1], 2))
                logits = self.model(x)
                loss = process_output(logits, {"mb_input": mb, "model_inputs": mb})
                if not forward_only:
                    loss.backward()

    engine = _ToyEngine()
    actor = PPOActor(PPOActorConfig(prox_logp_method="metrics"), engine)

    base_batch = {
        "input_ids": torch.zeros((2, 3), dtype=torch.long),
        "attention_mask": torch.ones((2, 3), dtype=torch.bool),
        "loss_mask": torch.ones((2, 3), dtype=torch.bool),
        "logprobs": torch.full((2, 3), -1.3863),
        "prox_logp": torch.full((2, 3), -1.3863),
        "user_id": torch.tensor([0, 1], dtype=torch.int64),
    }

    # Same-sign advantages -> identical gradient direction -> cosine = +1.0
    same = {
        **base_batch,
        "advantages": torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
    }
    res_same = actor._compute_user_grad_cosine(same, current_version=1)
    assert math.isclose(res_same["grad_cos/u0_vs_u1"], 1.0, abs_tol=1e-5)

    # Opposite-sign advantages -> conflicting gradient direction -> cosine = -1.0
    opp = {
        **base_batch,
        "advantages": torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]]),
    }
    res_opp = actor._compute_user_grad_cosine(opp, current_version=1)
    assert math.isclose(res_opp["grad_cos/u0_vs_u1"], -1.0, abs_tol=1e-5)

    # 3-user batch exercises all 6 upper-triangle pairwise chunked dot products:
    tri = {
        "input_ids": torch.zeros((3, 3), dtype=torch.long),
        "attention_mask": torch.ones((3, 3), dtype=torch.bool),
        "loss_mask": torch.ones((3, 3), dtype=torch.bool),
        "logprobs": torch.full((3, 3), -1.3863),
        "prox_logp": torch.full((3, 3), -1.3863),
        "user_id": torch.tensor([0, 1, 2], dtype=torch.int64),
        "advantages": torch.tensor(
            [[1.0, 1.0, 1.0], [-2.0, -2.0, -2.0], [0.5, 0.5, 0.5]]
        ),
    }
    res_tri = actor._compute_user_grad_cosine(tri, current_version=1)
    assert math.isclose(res_tri["grad_cos/u0_vs_u1"], -1.0, abs_tol=1e-5)
    assert math.isclose(res_tri["grad_cos/u0_vs_u2"], 1.0, abs_tol=1e-5)
    assert math.isclose(res_tri["grad_cos/u1_vs_u2"], -1.0, abs_tol=1e-5)


def test_actor_per_user_grad_cosine_packed_multi_microbatch():
    """Regression: FSDP _prepare_mb_list splits into multiple packed microbatches where
    1D per-sequence user_id is not split by split_padded_tensor_dict_into_mb_list.
    Expanding user_id to [B, S] before _prepare_mb_list ensures each packed microbatch
    retains exact token-aligned user_ids and computes exact pairwise cosine."""
    from types import SimpleNamespace

    from areal.api.cli_args import MicroBatchSpec, PPOActorConfig
    from areal.trainer.ppo.actor import PPOActor
    from areal.utils.data import (
        drop_non_model_forward_metadata,
        pack_tensor_dict,
        pad_mb_list,
        split_padded_tensor_dict_into_mb_list,
        unsqueeze_mb_list,
    )

    class _PackedToyEngine:
        def __init__(self):
            self.device = torch.device("cpu")
            self.dp_group = None
            self.world_mesh = None
            self.parallel_helper = SimpleNamespace(dp_size=1)
            self.model = torch.nn.Linear(2, 4, bias=False)
            torch.nn.init.ones_(self.model.weight)

        def optimizer_zero_grad(self):
            self.model.zero_grad(set_to_none=True)

        def _prepare_mb_list(self, data):
            mb_list = split_padded_tensor_dict_into_mb_list(
                data, MicroBatchSpec(n_mbs=2)
            )
            mb_list.mbs = [pack_tensor_dict(mb) for mb in mb_list.mbs]
            mb_list = pad_mb_list(mb_list, pad_value=0.0, pad_to_maximum=False)
            return unsqueeze_mb_list(mb_list)

        def _compute_logprobs_and_loss(
            self,
            logits,
            ctx,
            loss_fn,
            loss_weight_fn,
            total_loss_weight,
            loss_multiplier=1.0,
        ):
            w = loss_weight_fn(ctx.mb_input)
            if w == 0:
                return logits.mean() * 0.0
            logp = torch.log_softmax(logits, dim=-1)[..., 0]
            ent = torch.zeros_like(logp)
            loss = loss_fn(logp, ent, ctx.mb_input)
            return loss * (w / total_loss_weight) * loss_multiplier

        def forward_backward_batch(self, mb_list, process_output, forward_only=False):
            for mb_item in mb_list:
                inputs = dict(mb_item.padded_mb)
                drop_non_model_forward_metadata(inputs)
                assert "user_id" not in inputs
                n_tok = int(mb_item.orig_mb["input_ids"].shape[0])
                x = torch.ones((n_tok, 2))
                logits = self.model(x)
                loss = process_output(
                    logits, {"mb_input": mb_item.orig_mb, "model_inputs": inputs}
                )
                if not forward_only:
                    loss.backward()

    engine = _PackedToyEngine()
    actor = PPOActor(PPOActorConfig(prox_logp_method="metrics"), engine)

    # 4 sequences across 2 microbatches (n_mbs=2): u0 has +1 adv, u1 has -1 adv
    batch = {
        "input_ids": torch.zeros((4, 3), dtype=torch.long),
        "attention_mask": torch.tensor(
            [
                [1, 1, 1],
                [1, 1, 0],
                [1, 1, 1],
                [1, 1, 0],
            ],
            dtype=torch.bool,
        ),
        "loss_mask": torch.tensor(
            [
                [0, 1, 1],
                [0, 1, 0],
                [0, 1, 1],
                [0, 1, 0],
            ],
            dtype=torch.bool,
        ),
        "logprobs": torch.full((4, 3), -1.3863),
        "prox_logp": torch.full((4, 3), -1.3863),
        "advantages": torch.tensor(
            [
                [1.0, 1.0, 1.0],
                [-1.0, -1.0, -1.0],
                [1.0, 1.0, 1.0],
                [-1.0, -1.0, -1.0],
            ]
        ),
        "user_id": torch.tensor([0, 1, 0, 1], dtype=torch.int64),
    }
    res = actor._compute_user_grad_cosine(batch, current_version=1)
    assert "grad_cos/u0_vs_u1" in res, f"Expected grad_cos/u0_vs_u1, got {res}"
    assert math.isclose(res["grad_cos/u0_vs_u1"], -1.0, abs_tol=1e-5)
    assert res["grad_norm/u0"] > 0.0 and res["grad_norm/u1"] > 0.0


def test_user_ema_len_causal_formula_clipping_and_legacy_compat():
    # Cold start: uninitialized EMA falls back cleanly to user_bal (scale=1.0).
    mem = OnlineUserMemory(
        ["u0", "u1"],
        window_long=20.0,
        loss_agg_mode="user_ema_len",
        ema_len_clip_min=0.5,
        ema_len_clip_max=2.0,
    )
    c_cold, _, _ = mem.compute_weights(
        user_ids=[0, 0, 1],
        rewards=[1.0, 0.0, 1.0],
        residuals=[0.0, 0.0, 0.0],
        token_counts=[100, 300, 100],
        is_valid=[True, True, True],
    )
    # u0: m=2, d=400, N=500 -> w_u=0.5 * (500/400) = 0.625 (same for short & long traj!)
    assert math.isclose(c_cold[0], 0.625, rel_tol=1e-6)
    assert math.isclose(c_cold[1], 0.625, rel_tol=1e-6)
    # u1: m=1, d=100, N=500 -> 0.5 * (500/100) = 2.5
    assert math.isclose(c_cold[2], 2.5, rel_tol=1e-6)

    # Seed causal EMA: u0 avg=200, u1 avg=100.
    mem.update_user(0, [1.0, 0.0], [0.0, 0.0], token_counts=[200, 200])
    mem.update_user(1, [1.0], [0.0], token_counts=[100])
    assert math.isclose(mem.states[0].long_asst_tokens, 200.0)
    assert math.isclose(mem.states[1].long_asst_tokens, 100.0)

    # In-band step: u0 has [100, 500] (batch_mean=300, ratio=1.5 in [0.5, 2.0]);
    # u1 has [80] (batch_mean=80, ratio=0.8 in [0.5, 2.0]). N_total = 680.
    # Under token_mean reduction, user u's contribution is w_u * sum(L_i * l_i) / (m_u * L_ema).
    c_mid, _, _ = mem.compute_weights(
        user_ids=[0, 0, 1],
        rewards=[1.0, 0.0, 1.0],
        residuals=[0.0, 0.0, 0.0],
        token_counts=[100, 500, 80],
        is_valid=[True, True, True],
    )
    # Both u0 trajectories get identical per-token weight (no 1/L_i intra-user bias):
    # c = 0.5 * 680 / (2 * 200) = 0.85
    assert math.isclose(c_mid[0], 0.85, rel_tol=1e-6)
    assert math.isclose(c_mid[1], 0.85, rel_tol=1e-6)
    # u1: c = 0.5 * 680 / (1 * 100) = 3.4
    assert math.isclose(c_mid[2], 3.4, rel_tol=1e-6)

    # Clipping test: u0 explodes to 1000 (ratio=5.0 -> clamped to 2.0),
    # u1 shrinks to 20 (ratio=0.2 -> clamped to 0.5). N_total = 1020.
    c_clip, _, _ = mem.compute_weights(
        user_ids=[0, 1],
        rewards=[0.0, 1.0],
        residuals=[0.0, 0.0],
        token_counts=[1000, 20],
        is_valid=[True, True],
    )
    # Total token-weighted share for u0 is capped at w_u * 2.0 = 1.0 (not 2.5!)
    assert math.isclose(c_clip[0] * 1000 / 1020, 0.5 * 2.0, rel_tol=1e-6)
    # Total token-weighted share for u1 is floored at w_u * 0.5 = 0.25 (not 0.1!)
    assert math.isclose(c_clip[1] * 20 / 1020, 0.5 * 0.5, rel_tol=1e-6)

    # process_batch uses step-(k-1) causal EMA (before updating with step-k lengths)
    # and records long_asst_tokens, ema_len_ratio, and ema_len_scale.
    g0 = _make_group(0, reward=0.0, values=[0.5] * 5, loss_mask=[0, 1, 1, 1, 1])  # L=4
    g1 = _make_group(1, reward=1.0, values=[0.5] * 5, loss_mask=[0, 1, 1, 0, 0])  # L=2
    mem_pb = OnlineUserMemory(
        ["u0", "u1"], window_long=10.0, loss_agg_mode="user_ema_len"
    )
    # Step 0: cold start -> ema_len_scale=1.0, updates long_asst_tokens to [4.0, 2.0].
    st0 = mem_pb.process_batch([g0, g1])
    assert math.isclose(st0["user_memory/u0/ema_len_scale"], 1.0)
    assert math.isclose(st0["user_memory/u0/long_asst_tokens"], 4.0)
    assert math.isclose(st0["user_memory/u1/long_asst_tokens"], 2.0)

    # Step 1: u0 shrinks to L=2 (ratio = 2/4 = 0.5), u1 doubles to L=4 (ratio = 4/2 = 2.0)
    g0_s = _make_group(
        0, reward=1.0, values=[0.5] * 5, loss_mask=[0, 1, 1, 0, 0]
    )  # L=2
    g1_l = _make_group(
        1, reward=0.0, values=[0.5] * 5, loss_mask=[0, 1, 1, 1, 1]
    )  # L=4
    st1 = mem_pb.process_batch([g0_s, g1_l])
    assert math.isclose(st1["user_memory/u0/ema_len_ratio"], 0.5, rel_tol=1e-6)
    assert math.isclose(st1["user_memory/u0/ema_len_scale"], 0.5, rel_tol=1e-6)
    assert math.isclose(st1["user_memory/u1/ema_len_ratio"], 2.0, rel_tol=1e-6)
    assert math.isclose(st1["user_memory/u1/ema_len_scale"], 2.0, rel_tol=1e-6)
    # Verify causal weights attached to groups used prev EMA (4.0 and 2.0), not post-update EMA!
    # N_total=6; u0: 0.5 * 0.5 * (6/2) = 0.75; u1: 0.5 * 2.0 * (6/4) = 1.5
    assert math.isclose(float(g0_s["user_aware_weight"][0, 0]), 0.75, rel_tol=1e-6)
    assert math.isclose(float(g1_l["user_aware_weight"][0, 0]), 1.5, rel_tol=1e-6)

    # Legacy state_dict without long_asst_tokens loads cleanly (defaults to 0.0).
    legacy = {
        "version": 1,
        "user_names": ["u0", "u1"],
        "step": 30,
        "config": mem_pb.state_dict()["config"],
        "states": {
            "0": {"long_sr": 0.3, "short_sr": 0.35, "long_res_var": 0.1, "n": 40},
            "1": {"long_sr": 0.6, "short_sr": 0.65, "long_res_var": 0.1, "n": 40},
        },
    }
    mem_legacy = OnlineUserMemory(
        ["u0", "u1"], window_long=10.0, loss_agg_mode="user_ema_len"
    )
    mem_legacy.load_stats_from_state_dict(legacy)
    assert mem_legacy.states[0].long_asst_tokens == 0.0
    assert mem_legacy.states[0].n == 40
    # First update after legacy warm-start initializes long_asst_tokens directly to batch mean.
    mem_legacy.update_user(0, [1.0], [0.0], token_counts=[350])
    assert math.isclose(mem_legacy.states[0].long_asst_tokens, 350.0)

    # Validation guard on invalid clip bounds
    with pytest.raises(ValueError, match="ema_len_clip_min/max"):
        OnlineUserMemory(["u0"], loss_agg_mode="user_ema_len", ema_len_clip_min=1.5)
    with pytest.raises(ValueError, match="ema_len_clip_min/max"):
        OnlineUserMemory(["u0"], loss_agg_mode="user_ema_len", ema_len_clip_max=0.8)


def test_turn_mean_and_turn_sqrt_exact_math_floor_and_conservation():
    """Test turn_mean and turn_sqrt per-turn ratios, floor=64 clamping, and 1/K conservation."""
    # u0 has two trajectories: ep0 with 2 turns [100, 400] (T=500) and ep1 with 1 short turn [32] (<64).
    # u1 has one trajectory: ep2 with 3 turns [64, 64, 64] (T=192).
    # Total active tokens N_total = 500 + 32 + 192 = 724.
    user_ids = [0, 0, 1]
    rewards = [1.0, 0.0, 1.0]
    residuals = [0.0, 0.0, 0.0]
    token_counts = [500, 32, 192]
    turn_lengths = [[100, 400], [32], [64, 64, 64]]
    is_valid = [True, True, True]
    n_total = sum(token_counts)

    # 1. turn_mean (floor=64)
    mem_mean = OnlineUserMemory(
        ["u0", "u1"], loss_agg_mode="turn_mean", turn_min_tokens=64
    )
    cw_m, tcw_m, w_u_m, _ = mem_mean.compute_turn_weights(
        user_ids=user_ids,
        rewards=rewards,
        residuals=residuals,
        token_counts=token_counts,
        is_valid=is_valid,
        turn_lengths=turn_lengths,
    )
    assert math.isclose(w_u_m[0], 0.5, rel_tol=1e-9)
    assert math.isclose(w_u_m[1], 0.5, rel_tol=1e-9)
    # Within ep0 ([100, 400]), both turns >=64 get identical total turn weight (1 : 1):
    ep0_t0_sum = 100 * tcw_m[0][0]
    ep0_t1_sum = 400 * tcw_m[0][1]
    assert math.isclose(ep0_t0_sum, ep0_t1_sum, rel_tol=1e-9)
    # Short turn [32] (<64) is clamped by 64, so its turn sum is 32/64 = 0.5 of a >=64 turn:
    ep1_t0_sum = 32 * tcw_m[1][0]
    assert math.isclose(ep1_t0_sum, 0.5 * ep0_t0_sum, rel_tol=1e-9)
    # Exact per-user 1/K conservation under AReaL's 1/N_total division:
    u0_share_m = (ep0_t0_sum + ep0_t1_sum + ep1_t0_sum) / n_total
    u1_share_m = sum(64 * w for w in tcw_m[2]) / n_total
    assert math.isclose(u0_share_m, 0.5, rel_tol=1e-9)
    assert math.isclose(u1_share_m, 0.5, rel_tol=1e-9)
    assert math.isclose(cw_m[0] * 500 + cw_m[1] * 32, 0.5 * n_total, rel_tol=1e-9)

    # 2. turn_sqrt (floor=64)
    mem_sqrt = OnlineUserMemory(
        ["u0", "u1"], loss_agg_mode="turn_sqrt", turn_min_tokens=64
    )
    cw_s, tcw_s, _, _ = mem_sqrt.compute_turn_weights(
        user_ids=user_ids,
        rewards=rewards,
        residuals=residuals,
        token_counts=token_counts,
        is_valid=is_valid,
        turn_lengths=turn_lengths,
    )
    # Within ep0 ([100, 400]), turn weight sums scale as sqrt(100) : sqrt(400) = 10 : 20 = 1 : 2:
    s_ep0_t0 = 100 * tcw_s[0][0]
    s_ep0_t1 = 400 * tcw_s[0][1]
    assert math.isclose(s_ep0_t1 / s_ep0_t0, 2.0, rel_tol=1e-9)
    # Short turn [32] clamped at sqrt(64)=8 -> weight sum proportional to 32/8 = 4 (4 / 10 = 0.4 of 100-tok turn):
    s_ep1_t0 = 32 * tcw_s[1][0]
    assert math.isclose(s_ep1_t0 / s_ep0_t0, 0.4, rel_tol=1e-9)
    u0_share_s = (s_ep0_t0 + s_ep0_t1 + s_ep1_t0) / n_total
    u1_share_s = sum(64 * w for w in tcw_s[2]) / n_total
    assert math.isclose(u0_share_s, 0.5, rel_tol=1e-9)
    assert math.isclose(u1_share_s, 0.5, rel_tol=1e-9)
    assert math.isclose(cw_s[0] * 500 + cw_s[1] * 32, 0.5 * n_total, rel_tol=1e-9)

    # Validation guards
    with pytest.raises(ValueError, match="turn_min_tokens"):
        OnlineUserMemory(["u0"], loss_agg_mode="turn_mean", turn_min_tokens=-1)
    with pytest.raises(ValueError, match="turn_min_tokens"):
        OnlineUserMemory(["u0"], loss_agg_mode="turn_mean", turn_min_tokens=True)
    with pytest.raises(ValueError, match="turn_lengths"):
        mem_mean.compute_turn_weights(
            user_ids=[0],
            rewards=[1.0],
            residuals=[0.0],
            token_counts=[100],
            is_valid=[True],
            turn_lengths=[[40, 50]],
        )


def test_process_batch_turn_weights_shifted_alignment_turn_ids_and_state_compat():
    """Verify shifts=-1 token alignment with PPOActor, turn_ids splitting, and state_dict compat."""
    # Sequence of length 12:
    # Raw loss_mask has Turn 0 at raw [2, 3] (L=2) and Turn 1 at raw [6, 7, 8, 9] (L=4).
    # After shifts=-1 (matching PPOActor._compute_advantages), active prediction positions
    # MUST be [1, 2] for Turn 0 and [5, 6, 7, 8] for Turn 1!
    raw_mask = [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]
    raw_tids = [-1, -1, 0, 0, -1, -1, 1, 1, 1, 1, -1, -1]

    for mode, expected_ratio in (("turn_mean", 2.0), ("turn_sqrt", math.sqrt(2.0))):
        g_u0 = _make_group(0, reward=1.0, values=[0.5] * 12, loss_mask=raw_mask)
        g_u0["turn_ids"] = torch.tensor([raw_tids], dtype=torch.int32)
        # Back-to-back turns without a 0 gap in loss_mask (only turn_ids separates L=2 and L=4):
        g_u1 = _make_group(
            1,
            reward=0.0,
            values=[0.5] * 8,
            loss_mask=[0, 1, 1, 1, 1, 1, 1, 0],
        )
        g_u1["turn_ids"] = torch.tensor([[-1, 0, 0, 1, 1, 1, 1, -1]], dtype=torch.int32)
        g_pad = _make_group(
            0, reward=0.0, values=[0.0] * 8, loss_mask=[0] * 8, is_padding=True
        )

        mem = OnlineUserMemory(["u0", "u1"], loss_agg_mode=mode, turn_min_tokens=2)
        stats = mem.process_batch([g_u0, g_u1, g_pad])

        w0 = g_u0["user_aware_weight"][0]
        w1 = g_u1["user_aware_weight"][0]
        torch.testing.assert_close(
            g_pad["user_aware_weight"],
            torch.zeros((1, 8), dtype=torch.float32),
            rtol=0.0,
            atol=0.0,
        )

        # Inactive positions in shifted coordinates must be strictly 0.0:
        for inactive_idx in (0, 3, 4, 9, 10, 11):
            assert float(w0[inactive_idx].item()) == 0.0
        # Shifted Turn 0 ([1, 2], L=2) vs Turn 1 ([5, 6, 7, 8], L=4):
        assert float(w0[1].item()) > 0.0
        torch.testing.assert_close(w0[1], w0[2], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(w0[5:9], w0[5].expand(4), rtol=1e-6, atol=1e-6)
        assert math.isclose(
            float(w0[1].item()) / float(w0[5].item()),
            expected_ratio,
            rel_tol=1e-6,
        )

        # Back-to-back turns in g_u1 ([0, 1] for Turn 0, [2, 3, 4, 5] for Turn 1 after shifts=-1):
        torch.testing.assert_close(w1[0], w1[1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(w1[2:6], w1[2].expand(4), rtol=1e-6, atol=1e-6)
        assert math.isclose(
            float(w1[0].item()) / float(w1[2].item()),
            expected_ratio,
            rel_tol=1e-6,
        )
        assert float(w1[6].item()) == 0.0 and float(w1[7].item()) == 0.0

        # Global conservation: active weights sum to N_total = 6 + 6 = 12, each user = 6.0.
        assert math.isclose(float(w0.sum().item()), 6.0, rel_tol=1e-6)
        assert math.isclose(float(w1.sum().item()), 6.0, rel_tol=1e-6)
        assert math.isclose(stats["user_memory/u0/turns_mean"], 2.0, rel_tol=1e-6)
        assert math.isclose(stats["user_memory/u0/turn_tokens_mean"], 3.0, rel_tol=1e-6)
        assert math.isclose(stats["user_memory/u0/turn_tokens_max"], 4.0, rel_tol=1e-6)

    # Also test fallback without turn_ids (contiguous loss_mask spans) and default state_dict compat:
    g_no_tid = _make_group(0, reward=1.0, values=[0.5] * 12, loss_mask=raw_mask)
    mem_default = OnlineUserMemory(["u0"], loss_agg_mode="turn_mean")
    assert "turn_min_tokens" not in mem_default.state_dict()["config"]
    mem_default.process_batch([g_no_tid])
    w_nt = g_no_tid["user_aware_weight"][0]
    # Both turns (L=2 and L=4) are clamped to default floor=64, so per-token weights are equal
    # and sum over 6 active tokens equals N_total = 6.0:
    torch.testing.assert_close(w_nt[1:3], torch.ones(2), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(w_nt[5:9], torch.ones(4), rtol=1e-6, atol=1e-6)
    assert math.isclose(float(w_nt.sum().item()), 6.0, rel_tol=1e-6)


def _make_user_adv_norm_actor(*, user_adv_norm: bool, std_level: str | None = "batch"):
    from types import SimpleNamespace

    from areal.api.cli_args import NormConfig, PPOActorConfig
    from areal.trainer.ppo.actor import PPOActor

    cfg = PPOActorConfig(
        kl_ctl=0.0,
        discount=1.0,
        gae_lambda=1.0,
        critic_gae_lambda=1.0,
        gae_timestep_unit="token",
        adv_norm=NormConfig(
            mean_level=None,
            std_level=std_level,
            mean_leave1out=False,
            std_unbiased=True,
            eps=1e-8,
        ),
        reward_norm=None,
        use_decoupled_loss=True,
        recompute_logprob=True,
        rejection_sampling=None,
        importance_sampling_level="token",
        overlong_reward_penalty=False,
    )
    cfg.user_adv_norm = user_adv_norm  # type: ignore[attr-defined]
    engine = SimpleNamespace(data_parallel_group=None, dp_group=None)
    return PPOActor(cfg, engine)


def _with_actor_logprobs(group: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in group.items()}
    shape = out["input_ids"].shape
    # Ensure attention_mask marks actual non-padded tokens ending right after last loss_mask=1
    # so seqlens < width (seq_no_eos_mask=False) and outcome reward lands on last active token:
    lm = out["loss_mask"]
    active_cols = torch.nonzero(lm[0] > 0, as_tuple=False).squeeze(-1)
    if active_cols.numel() > 0:
        valid_len = min(int(active_cols.max().item()) + 1, shape[1] - 1)
        attn = torch.zeros(shape, dtype=torch.bool)
        attn[:, :valid_len] = True
        out["attention_mask"] = attn
    out.setdefault("logprobs", torch.full(shape, -0.5, dtype=torch.float32))
    out.setdefault("prox_logp", torch.full(shape, -0.5, dtype=torch.float32))
    out.setdefault("is_padding", torch.zeros(shape, dtype=torch.bool))
    return out


def test_per_user_adv_norm_eliminates_critic_bias_preserves_returns_and_post_weights():
    """Verify user_adv_norm centers & whitens each user independently, leaves returns
    untouched, matches batch Normalization when K=1, and composes before user_aware_weight."""
    import pytest

    from areal.api.cli_args import NormConfig
    from areal.utils.data import Normalization

    # 1) Single-user (K=1) equivalence to batch Normalization(mean_level='batch', std_level='batch'):
    actor_user = _make_user_adv_norm_actor(user_adv_norm=True)
    raw_k1 = {
        "input_ids": torch.zeros((3, 6), dtype=torch.long),
        "attention_mask": torch.tensor(
            [
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 0],
                [1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.bool,
        ),
        "loss_mask": torch.tensor(
            [
                [0, 1, 1, 1, 0, 0],
                [0, 0, 1, 1, 1, 0],
                [0, 1, 1, 0, 0, 0],
            ],
            dtype=torch.float32,
        ),
        "logprobs": torch.full((3, 6), -0.5),
        "prox_logp": torch.full((3, 6), -0.5),
        "values": torch.full((3, 6), 0.4),
        "rewards": torch.tensor([1.0, 0.2, 0.0], dtype=torch.float32),
        "user_id": torch.tensor([0, 0, 0], dtype=torch.long),
    }
    out_k1 = actor_user._compute_advantages({k: v.clone() for k, v in raw_k1.items()})
    assert float(out_k1["advantages"].abs().max().item()) > 0.5

    actor_no_norm = _make_user_adv_norm_actor(user_adv_norm=False)
    actor_no_norm.adv_norm = Normalization(
        NormConfig(
            mean_level="batch",
            std_level="batch",
            mean_leave1out=False,
            std_unbiased=True,
            eps=1e-8,
        )
    )
    out_batch = actor_no_norm._compute_advantages(
        {k: v.clone() for k, v in raw_k1.items()}
    )
    torch.testing.assert_close(
        out_k1["advantages"], out_batch["advantages"], rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        out_k1["returns"], out_batch["returns"], rtol=0.0, atol=0.0
    )

    # 2) Heterogeneous 3-user batch with systematic Critic under-prediction on u2 (27B)
    #    plus a padding row carrying out-of-range user_id=99 and fake non-zero loss_mask:
    groups = [
        # u0 (2 trajectories): rewards 1.0 and 0.0, values 0.5
        _make_group(0, reward=1.0, values=[0.5] * 6, loss_mask=[0, 1, 1, 1, 0, 0]),
        _make_group(0, reward=0.0, values=[0.5] * 6, loss_mask=[0, 1, 1, 0, 0, 0]),
        # u1 (2 trajectories, weak user): rewards 0.4 and 0.0, values 0.45 (over-predicted!)
        _make_group(1, reward=0.4, values=[0.45] * 6, loss_mask=[0, 1, 1, 0, 0, 0]),
        _make_group(1, reward=0.0, values=[0.45] * 6, loss_mask=[0, 1, 1, 1, 1, 0]),
        # u2 (3 trajectories, strong 27B user): rewards 1.0, 1.0, 0.5, values 0.55 (under-predicted!)
        _make_group(2, reward=1.0, values=[0.55] * 6, loss_mask=[0, 1, 1, 1, 1, 0]),
        _make_group(2, reward=1.0, values=[0.55] * 6, loss_mask=[0, 1, 1, 1, 0, 0]),
        _make_group(2, reward=0.5, values=[0.55] * 6, loss_mask=[0, 1, 1, 0, 0, 0]),
        # Padding trajectory with bogus user_id=99 and non-zero loss_mask to test isolation:
        _make_group(
            99,
            reward=100.0,
            values=[-50.0] * 6,
            loss_mask=[0, 1, 1, 1, 0, 0],
            is_padding=True,
        ),
    ]
    mem = OnlineUserMemory(["u0", "u1", "u2"], loss_agg_mode="user_bal")
    mem.process_batch(groups)

    out_uw = actor_user.compute_advantages([_with_actor_logprobs(g) for g in groups])
    actor_uncentered = _make_user_adv_norm_actor(user_adv_norm=False)
    out_raw = actor_uncentered.compute_advantages(
        [_with_actor_logprobs(g) for g in groups]
    )

    # Returns MUST be 100% identical between user_adv_norm=True and user_adv_norm=False:
    for g_uw, g_raw in zip(out_uw, out_raw):
        torch.testing.assert_close(
            g_uw["returns"], g_raw["returns"], rtol=0.0, atol=0.0
        )

    # Padding row advantages must be strictly 0.0:
    torch.testing.assert_close(
        out_uw[-1]["advantages"],
        torch.zeros_like(out_uw[-1]["advantages"]),
        rtol=0.0,
        atol=0.0,
    )

    # Under uncentered RMS (user_adv_norm=False), u2 has positive mean advantage (+bias),
    # while under user_adv_norm=True + user_bal, EVERY user u in {0, 1, 2} has exact 0.0 mean
    # AND recovers exact unit unbiased variance once user_aware_weight is divided out!
    for uid, idx_slice in ((0, [0, 1]), (1, [2, 3]), (2, [4, 5, 6])):
        u_adv_weighted = torch.cat(
            [out_uw[i]["advantages"][out_uw[i]["loss_mask"] > 0] for i in idx_slice]
        )
        u_weights = torch.cat(
            [
                groups[i]["user_aware_weight"][out_uw[i]["loss_mask"] > 0]
                for i in idx_slice
            ]
        )
        # Under user_bal, weight w_u is uniform within user u, so weighted mean is 0.0:
        assert abs(float(u_adv_weighted.mean().item())) < 1e-6
        # Undo post-whitening user_aware_weight to verify pre-weight std == 1.0:
        u_adv_unweighted = u_adv_weighted / u_weights
        assert abs(float(u_adv_unweighted.mean().item())) < 1e-6
        assert math.isclose(
            float(u_adv_unweighted.std(unbiased=True).item()), 1.0, rel_tol=1e-5
        )

    # Uncentered u2 (on the 7 real groups, matching pad_groups_for_dispatch zeroed loss_mask)
    # had positive mean advantage (> +0.2) and 7/9 positive tokens, proving user_adv_norm
    # removed Critic lag bias:
    out_raw_real = actor_uncentered.compute_advantages(
        [_with_actor_logprobs(g) for g in groups[:7]]
    )
    u2_raw_adv = torch.cat(
        [
            out_raw_real[i]["advantages"][out_raw_real[i]["loss_mask"] > 0]
            for i in (4, 5, 6)
        ]
    )
    assert float(u2_raw_adv.mean().item()) > 0.2
    assert math.isclose(
        float((u2_raw_adv > 0).float().mean().item()), 7.0 / 9.0, rel_tol=1e-6
    )

    # 3) Edge cases: singleton active token (N_u=1) & zero-variance user produce finite 0.0,
    #    while missing or negative user_id raises ValueError:
    edge_batch = {
        "input_ids": torch.zeros((2, 4), dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.float32),
        "logprobs": torch.full((2, 4), -0.5),
        "prox_logp": torch.full((2, 4), -0.5),
        "values": torch.full((2, 4), 0.5),
        "rewards": torch.tensor([1.0, 0.5], dtype=torch.float32),
        "user_id": torch.tensor([0, 1], dtype=torch.long),
    }
    out_edge = actor_user._compute_advantages(
        {k: v.clone() for k, v in edge_batch.items()}
    )
    assert torch.isfinite(out_edge["advantages"]).all()
    torch.testing.assert_close(
        out_edge["advantages"],
        torch.zeros_like(out_edge["advantages"]),
        rtol=0.0,
        atol=1e-7,
    )

    no_uid = {k: v.clone() for k, v in edge_batch.items() if k != "user_id"}
    with pytest.raises(ValueError, match="user_id"):
        actor_user._compute_advantages(no_uid)

    neg_uid = {
        **{k: v.clone() for k, v in edge_batch.items()},
        "user_id": torch.tensor([-1, 0]),
    }
    with pytest.raises(ValueError, match="non-negative user_id"):
        actor_user._compute_advantages(neg_uid)


def test_per_user_adv_norm_distributed_multi_dp_shard_exactness_and_all_padding_rank(
    monkeypatch,
):
    """Verify multi-rank DP all_reduce aggregates per-user (count, sum, sum_sq) across
    disjoint/overlapping shards identically to single-rank global batch, including when
    one DP rank holds only padding trajectories."""
    import concurrent.futures
    import threading

    import torch.distributed as dist

    full_groups = [
        _make_group(0, reward=1.0, values=[0.4] * 6, loss_mask=[0, 1, 1, 1, 0, 0]),
        _make_group(2, reward=1.0, values=[0.6] * 6, loss_mask=[0, 1, 1, 0, 0, 0]),
        _make_group(0, reward=0.0, values=[0.4] * 6, loss_mask=[0, 1, 1, 0, 0, 0]),
        _make_group(1, reward=0.8, values=[0.5] * 6, loss_mask=[0, 1, 1, 1, 1, 0]),
        _make_group(1, reward=0.1, values=[0.5] * 6, loss_mask=[0, 1, 1, 0, 0, 0]),
        _make_group(2, reward=0.2, values=[0.6] * 6, loss_mask=[0, 1, 1, 1, 0, 0]),
    ]
    single_actor = _make_user_adv_norm_actor(user_adv_norm=True)
    expected = single_actor.compute_advantages(
        [_with_actor_logprobs(g) for g in full_groups]
    )

    def _run_two_rank_lockstep(shard0, shard1):
        barrier = threading.Barrier(2, timeout=5.0)
        slot: list[torch.Tensor | None] = [None, None]
        tls = threading.local()

        def fake_is_initialized():
            return True

        def fake_all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None):
            _ = group
            r = tls.rank
            slot[r] = tensor.clone()
            barrier.wait()
            t0, t1 = slot[0], slot[1]
            assert t0 is not None and t1 is not None and t0.shape == t1.shape
            if op == dist.ReduceOp.MAX:
                reduced = torch.maximum(t0, t1)
            elif op == dist.ReduceOp.SUM:
                reduced = t0 + t1
            else:
                raise AssertionError(f"Unexpected ReduceOp: {op}")
            barrier.wait()
            tensor.copy_(reduced)
            barrier.wait()

        monkeypatch.setattr(dist, "is_initialized", fake_is_initialized)
        monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

        def _worker(rank: int, shard):
            tls.rank = rank
            actor = _make_user_adv_norm_actor(user_adv_norm=True)
            return actor.compute_advantages([_with_actor_logprobs(g) for g in shard])

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_worker, 0, shard0)
            f1 = pool.submit(_worker, 1, shard1)
            return f0.result(timeout=10), f1.result(timeout=10)

    # Case A: Rank 0 has {u0, u2, u0} (missing u1!), Rank 1 has {u1, u1, u2, padding} (missing u0!):
    pad_g = _make_group(
        0, reward=9.0, values=[-3.0] * 6, loss_mask=[0, 1, 1, 0, 0, 0], is_padding=True
    )
    r0_out, r1_out = _run_two_rank_lockstep(full_groups[:3], [*full_groups[3:], pad_g])
    combined = r0_out + r1_out[:3]
    assert float(expected[0]["advantages"].abs().max().item()) > 0.5
    for got, exp in zip(combined, expected):
        torch.testing.assert_close(
            got["advantages"], exp["advantages"], rtol=1e-6, atol=1e-6
        )
    torch.testing.assert_close(
        r1_out[3]["advantages"],
        torch.zeros_like(r1_out[3]["advantages"]),
        rtol=0.0,
        atol=0.0,
    )

    # Case B: Rank 0 holds all 6 real trajectories, Rank 1 holds ONLY padding trajectories:
    r0_all, r1_pad = _run_two_rank_lockstep(full_groups, [pad_g])
    for got, exp in zip(r0_all, expected):
        torch.testing.assert_close(
            got["advantages"], exp["advantages"], rtol=1e-6, atol=1e-6
        )
    torch.testing.assert_close(
        r1_pad[0]["advantages"],
        torch.zeros_like(r1_pad[0]["advantages"]),
        rtol=0.0,
        atol=0.0,
    )


def test_batch_turn_sqrt_cancels_n_total_and_avoids_async_singleton_spike():
    """Verify batch_turn_sqrt eliminates outer 1/K singleton spikes while preserving sqrt turn scaling."""
    mem_batch = OnlineUserMemory(
        ["u0", "u1", "u2"], loss_agg_mode="batch_turn_sqrt", turn_min_tokens=64
    )
    mem_user1k = OnlineUserMemory(
        ["u0", "u1", "u2"], loss_agg_mode="turn_sqrt", turn_min_tokens=64
    )

    # Async tail skew: 63 trajectories of u0, 64 of u1, and 1 singleton trajectory of u2.
    user_ids = [0] * 63 + [1] * 64 + [2]
    turn_lengths = (
        [[64, 256]] * 63  # u0: short turn (64) + long turn (256)
        + [[100, 100]] * 64  # u1: two medium turns
        + [[64]]  # u2: singleton short trajectory
    )
    token_counts = [sum(tls) for tls in turn_lengths]
    rewards = [1.0] * len(user_ids)
    residuals = [0.0] * len(user_ids)
    is_valid = [True] * len(user_ids)
    n_total = sum(token_counts)

    c_b, tc_b, w_b, _ = mem_batch.compute_turn_weights(
        user_ids=user_ids,
        rewards=rewards,
        residuals=residuals,
        token_counts=token_counts,
        is_valid=is_valid,
        turn_lengths=turn_lengths,
    )
    c_1k, _, _, _ = mem_user1k.compute_turn_weights(
        user_ids=user_ids,
        rewards=rewards,
        residuals=residuals,
        token_counts=token_counts,
        is_valid=is_valid,
        turn_lengths=turn_lengths,
    )

    # 1. Exact token_mean denominator cancellation across all items & turns:
    weighted_sum = sum(
        lm * cw
        for tls, tcws in zip(turn_lengths, tc_b, strict=True)
        for lm, cw in zip(tls, tcws, strict=True)
    )
    assert math.isclose(weighted_sum / n_total, 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(sum(w_b.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6)

    # 2. Exact turn-sqrt ratio inside trajectory 0: sqrt(256) / sqrt(64) = 2.0
    assert math.isclose(tc_b[0][0] / tc_b[0][1], 2.0, rel_tol=1e-6, abs_tol=1e-6)

    # 3. No async singleton explosion: 1/K amplifies u2 > 30x, batch_turn_sqrt stays < 2x
    assert c_1k[-1] > 30.0
    assert max(c_b) < 2.0

    # 4. process_batch attaches token-aligned user_aware_weight with exact sum == active_tokens:
    g0 = _make_group(
        0,
        reward=1.0,
        values=[0.5] * 8,
        loss_mask=[0, 1, 1, 0, 1, 1, 1, 1],
    )
    g1 = _make_group(
        2,
        reward=0.0,
        values=[0.5] * 5,
        loss_mask=[0, 1, 1, 0, 0],
    )
    mem_small = OnlineUserMemory(
        ["u0", "u1", "u2"], loss_agg_mode="batch_turn_sqrt", turn_min_tokens=2
    )
    mem_small.process_batch([g0, g1])
    active_total = 0.0
    weighted_total = 0.0
    for g in (g0, g1):
        rolled = torch.roll(g["loss_mask"].float(), shifts=-1, dims=-1)
        active_total += float(rolled.sum().item())
        weighted_total += float((g["user_aware_weight"] * rolled).sum().item())
    assert math.isclose(weighted_total, active_total, rel_tol=1e-5, abs_tol=1e-5)
