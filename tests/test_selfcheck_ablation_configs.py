# SPDX-License-Identifier: Apache-2.0

"""The seven self-check ablation arms compose and differ only in omega.

A wrong switch here is invisible at runtime: the run trains, logs and
checkpoints normally while measuring something other than the labelled arm.

Needs the `tau2` package, so it is skipped in the WSL checkout and runs where
the recipe runs.
"""

import pytest

pytest.importorskip("tau2")

from examples.tau2.utils import Tau2PPOConfig  # noqa: E402

from areal.api.cli_args import load_expr_config  # noqa: E402

SCORER_BASE_URL = "http://127.0.0.1:23000/v1"

# arm -> (config file, selfcheck, prompt version, variant, weighting)
ARMS = {
    "baseline": ("config_selfcheck_baseline.yaml", False, None, None, None),
    "v43-traj": (
        "config_selfcheck_v43_traj.yaml",
        True,
        "4.3",
        "full",
        "trajectory",
    ),
    "v43-turn": ("config_selfcheck_v43_turn.yaml", True, "4.3", "full", "turn"),
    "v43-lite": (
        "config_selfcheck_v43_lite.yaml",
        True,
        "4.3",
        "lite",
        "trajectory",
    ),
    "v42-traj": (
        "config_selfcheck_v42_traj.yaml",
        True,
        "4.2",
        "full",
        "trajectory",
    ),
    "v42-turn": ("config_selfcheck_v42_turn.yaml", True, "4.2", "full", "turn"),
    "v42-lite": (
        "config_selfcheck_v42_lite.yaml",
        True,
        "4.2",
        "lite",
        "trajectory",
    ),
}


def _load(monkeypatch, tmp_path, name):
    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("TAU2_TRIAL_NAME", "selfcheck-ablation-test")
    monkeypatch.setenv("SELFCHECK_BASE_URL", SCORER_BASE_URL)
    monkeypatch.delenv("SELFCHECK_MODEL", raising=False)
    monkeypatch.delenv("TAU2_ACTOR_PATH", raising=False)
    monkeypatch.delenv("TAU2_CRITIC_PATH", raising=False)
    monkeypatch.delenv("TAU2_WANDB_PROJECT", raising=False)
    config, _ = load_expr_config(["--config", f"examples/tau2/{name}"], Tau2PPOConfig)
    return config


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_arm_config_sets_only_its_own_selfcheck_switches(monkeypatch, tmp_path, arm):
    """Test that each arm resolves to the switches its name claims."""
    # Arrange
    name, selfcheck, version, variant, weighting = ARMS[arm]

    # Act
    config = _load(monkeypatch, tmp_path, name)

    # Assert
    assert config.experiment_name == f"tau2-selfcheck-{arm}"
    assert config.selfcheck is selfcheck
    if selfcheck:
        assert config.selfcheck_prompt_version == version
        assert config.selfcheck_variant == variant
        assert config.selfcheck_weighting == weighting
        assert config.selfcheck_base_url == SCORER_BASE_URL
        assert config.selfcheck_model == "Qwen/Qwen3.8-27B-FP8"
        assert config.selfcheck_api_key_env == "SELFCHECK_API_KEY"


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_every_arm_shares_the_controlled_training_setup(monkeypatch, tmp_path, arm):
    """Test that the arms differ in omega alone, not in optimisation or data."""
    # Arrange / Act
    config = _load(monkeypatch, tmp_path, ARMS[arm][0])

    # Assert
    assert config.algorithm == "ppo"
    # Decision D1: omega scales raw GAE advantages, including in the baseline.
    assert config.actor.adv_norm is None
    # Telecom is excluded from the training pool, not from the offline test set.
    assert list(config.domains) == ["airline", "retail"]
    # Evaluation is offline, so no GPU is spent on an in-training eval server.
    assert config.offline_eval_only is True
    assert config.evaluator.eval_before_train is False
    assert config.saver.mode == "sync"
    assert config.saver.freq_steps is not None and config.saver.freq_steps > 0


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_every_arm_fits_six_training_gpus(monkeypatch, tmp_path, arm):
    """Test that rollout and training claim exactly the six non-scorer cards."""
    # Arrange / Act
    config = _load(monkeypatch, tmp_path, ARMS[arm][0])

    # Assert
    assert config.rollout.backend == "sglang:d2p1t1"
    assert config.actor.backend == "fsdp:d4p1t1"
    assert config.cluster.n_gpus_per_node == 6
    # The scorer is an external endpoint, so only rollout + training count.
    assert config.critic is not None
    assert config.critic.scheduling_strategy.type == "colocation"
    assert config.critic.scheduling_strategy.target == "actor"


def test_the_arms_cover_the_full_matrix(monkeypatch, tmp_path):
    """Test that no two arms resolve to the same self-check setting."""
    # Arrange / Act
    settings = {
        arm: (
            config.selfcheck,
            config.selfcheck_prompt_version if config.selfcheck else None,
            config.selfcheck_variant if config.selfcheck else None,
            config.selfcheck_weighting if config.selfcheck else None,
        )
        for arm in ARMS
        for config in [_load(monkeypatch, tmp_path, ARMS[arm][0])]
    }

    # Assert
    assert len(set(settings.values())) == len(ARMS), settings
