# SPDX-License-Identifier: Apache-2.0

"""Config guards for the self-check switches.

Needs the `tau2` package, so it is skipped in the WSL checkout and runs where
the recipe runs.
"""

import pytest

pytest.importorskip("tau2")

from examples.tau2.utils import Tau2PPOConfig  # noqa: E402

from areal.api.cli_args import NormConfig  # noqa: E402


def _config():
    config = Tau2PPOConfig()
    config.selfcheck = True
    config.actor.adv_norm = None
    return config


def test_defaults_leave_selfcheck_off():
    config = Tau2PPOConfig()
    assert config.selfcheck is False
    assert config.selfcheck_variant == "full"
    assert config.selfcheck_weighting == "trajectory"
    assert config.selfcheck_language == "en"


def test_trajectory_weighting_with_whitening_off_validates():
    _config().validate_selfcheck()


@pytest.mark.parametrize(
    "norm",
    [
        NormConfig(mean_level="batch", std_level="batch"),
        NormConfig(mean_level="batch", std_level=None),
        NormConfig(mean_level=None, std_level="batch"),
    ],
)
def test_batch_level_whitening_is_refused_while_selfcheck_is_on(norm):
    config = _config()
    config.actor.adv_norm = norm
    with pytest.raises(ValueError, match="whitening"):
        config.validate_selfcheck()


def test_group_level_normalization_is_allowed():
    config = _config()
    config.actor.adv_norm = NormConfig(mean_level="group", std_level="group")
    config.validate_selfcheck()


def test_whitening_is_only_checked_when_selfcheck_is_on():
    config = Tau2PPOConfig()
    config.actor.adv_norm = NormConfig(mean_level="batch", std_level="batch")
    config.validate_selfcheck()


def test_turn_weighting_is_deferred_not_silently_accepted():
    config = _config()
    config.selfcheck_weighting = "turn"
    with pytest.raises(NotImplementedError):
        config.validate_selfcheck()


def test_turn_weighting_requires_the_full_variant():
    config = _config()
    config.selfcheck_weighting = "turn"
    config.selfcheck_variant = "lite"
    with pytest.raises(ValueError, match="requires selfcheck_variant='full'"):
        config.validate_selfcheck()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("selfcheck", "yes", "must be a bool"),
        ("selfcheck_variant", "FULL", "'full' or 'lite'"),
        ("selfcheck_weighting", "episode", "'trajectory' or 'turn'"),
        ("selfcheck_language", "fr", "'en' or 'zh'"),
        ("selfcheck_max_tokens", 0, "positive integer"),
        ("selfcheck_max_tokens", True, "positive integer"),
    ],
)
def test_bad_values_are_refused(field, value, message):
    config = _config()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.validate_selfcheck()
