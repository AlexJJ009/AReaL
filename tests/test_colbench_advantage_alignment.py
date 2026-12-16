# SPDX-License-Identifier: Apache-2.0
"""ColBench actor-only alignment after global no-center advantage scaling."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from examples.colbench.config import ColBenchActorConfig

from areal.api.cli_args import NormConfig
from areal.trainer.ppo.actor import PPOActor


def _actor() -> PPOActor:
    config = ColBenchActorConfig(
        center_advantages=False,
        adv_norm=NormConfig(eps=1e-8),
        reward_norm=None,
        kl_ctl=0.0,
        gae_lambda=1.0,
        critic_gae_lambda=1.0,
        discount=1.0,
        recompute_logprob=False,
    )
    return PPOActor(config, SimpleNamespace(data_parallel_group=dist.group.WORLD))


def _batch() -> dict[str, torch.Tensor]:
    # Terminal reward 1, so raw advantages are 1 - V on the rolled action mask.
    return {
        "input_ids": torch.arange(5).expand(4, 5),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0]] * 4, dtype=torch.bool),
        "loss_mask": torch.tensor(
            [[0, 1, 0, 1, 0], [0, 0, 0, 1, 0], [0, 0, 0, 1, 0], [0, 1, 0, 1, 0]]
        ),
        "values": torch.tensor(
            [
                [0, 99, -2, 0, 0],
                [99, 99, -4, 0, 0],
                [99, 99, -6, 0, 0],
                [-8, 99, -10, 0, 0],
            ],
            dtype=torch.float32,
        ),
        "logprobs": torch.zeros(4, 5),
        "rewards": torch.ones(4),
        "user_id": torch.tensor([0, 1, 0, 2]),
    }


def _check_alignment(rows: slice) -> None:
    actor = _actor()
    data = {k: v[rows] for k, v in _batch().items()}
    base = actor._compute_advantages(dict(data))
    actor.config.align_user_adv_mean = True
    aligned = actor._compute_advantages(dict(data))
    # Six tokens [1, 3, 5, 7, 9, 11] have mean 6, sample variance 14.
    # Per-user means [11/3, 5, 10] shift to 6 with the original divisor.
    expected = torch.tensor(
        [
            [10 / 3, 0, 16 / 3, 0, 0],
            [0, 0, 6, 0, 0],
            [0, 0, 28 / 3, 0, 0],
            [5, 0, 7, 0, 0],
        ]
    )[rows] / (14**0.5 + 1e-8)
    torch.testing.assert_close(aligned["advantages"], expected, rtol=1e-6, atol=1e-7)
    for key in ("returns", "loss_mask"):
        torch.testing.assert_close(aligned[key], base[key], rtol=0, atol=0)


def test_align_user_adv_mean_preserves_batch_scale_and_returns():
    _check_alignment(slice(None))


def test_align_user_adv_mean_single_user_is_exact_identity():
    actor = _actor()
    data = _batch()
    data["user_id"].fill_(2)
    base = actor._compute_advantages(dict(data))
    actor.config.align_user_adv_mean = True
    aligned = actor._compute_advantages(dict(data))
    torch.testing.assert_close(
        aligned["advantages"], base["advantages"], rtol=0, atol=0
    )


def _check_padding(only_padding: bool) -> None:
    # User 1 is absent. Neither an inactive token nor a non-real row with a
    # stale mask should contribute to the token-weighted mean (1 + 3 + 8) / 3.
    real = torch.tensor([not only_padding, not only_padding, False])
    result = _actor()._align_user_adv_mean(
        torch.tensor([[1.0, 3.0], [8.0, 99.0], [99.0, 99.0]]),
        torch.tensor([[1, 1], [1, 0], [1, 1]]),
        {"user_id": torch.tensor([0, 2, -1])},
        real,
    )
    expected = torch.tensor([[3.0, 5.0], [4.0, 0.0], [0.0, 0.0]])
    torch.testing.assert_close(result, expected * real[:, None], rtol=0, atol=0)


@pytest.mark.parametrize("only_padding", [True, False])
def test_align_user_adv_mean_excludes_padding_and_masked_tokens(only_padding):
    _check_padding(only_padding)


def test_align_user_adv_mean_requires_colbench_user_ids():
    actor = _actor()
    data = _batch()
    del data["user_id"]
    actor._compute_advantages(dict(data))  # Default path needs no user metadata.
    actor.config.align_user_adv_mean = True
    with pytest.raises(ValueError, match="user_id"):
        actor._compute_advantages(dict(data))
    data["user_id"] = torch.tensor([0, 1, 2, 3])
    with pytest.raises(RuntimeError, match="user_id"):
        actor._compute_advantages(dict(data))


def _alignment_worker(rank: int, rendezvous: str):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        _check_alignment(slice(rank * 2, rank * 2 + 2))
        _check_padding(only_padding=rank == 1)
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.ci
def test_align_user_adv_mean_across_dp_ranks(tmp_path):
    """User 0 spans both ranks, users 1 and 2 each occur on only one rank."""
    mp.spawn(_alignment_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)
