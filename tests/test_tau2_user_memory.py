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
    (default_dir / "epoch9epochstep4globalstep49").mkdir()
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
