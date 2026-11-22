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
    config.algorithm = "ppo"
    config.selfcheck = True
    config.selfcheck_model = "scorer-model"
    config.selfcheck_base_url = "http://127.0.0.1:30000/v1"
    config.actor.adv_norm = None
    return config


def test_defaults_leave_selfcheck_off():
    config = Tau2PPOConfig()
    assert config.selfcheck is False
    assert config.selfcheck_variant == "full"
    assert config.selfcheck_weighting == "trajectory"
    assert config.selfcheck_language == "en"


def test_scorer_defaults_match_the_offline_v4_3_runs():
    """Test that the scorer defaults are the settings the offline numbers used."""
    config = Tau2PPOConfig()
    assert config.selfcheck_max_tokens == 16384
    assert config.selfcheck_prompt_version == "4.3"
    assert config.selfcheck_model is None
    assert config.selfcheck_base_url is None
    assert config.selfcheck_api_key_env == "SELFCHECK_API_KEY"
    assert config.selfcheck_temperature == 0.0
    assert config.selfcheck_json_schema is True
    assert config.selfcheck_max_attempts == 3
    assert config.selfcheck_retry_temperature == 0.7
    assert config.selfcheck_request_timeout == 600.0
    assert config.selfcheck_deadline_seconds == 600.0
    assert config.selfcheck_concurrency == 32
    assert config.selfcheck_skip_success is False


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


def test_turn_weighting_with_the_full_variant_validates():
    config = _config()
    config.selfcheck_weighting = "turn"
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
        ("selfcheck_max_attempts", 0, "positive integer"),
        ("selfcheck_concurrency", 1.5, "positive integer"),
        ("selfcheck_json_schema", "true", "must be a bool"),
        ("selfcheck_skip_success", 1, "must be a bool"),
        ("selfcheck_prompt_version", "4.4", "selfcheck_prompt_version"),
        ("selfcheck_temperature", -0.1, "finite and non-negative"),
        ("selfcheck_retry_temperature", float("nan"), "finite and non-negative"),
        ("selfcheck_retry_temperature", 0.0, "must exceed 0"),
        ("selfcheck_request_timeout", 0, "finite and positive"),
        ("selfcheck_deadline_seconds", float("inf"), "finite and positive"),
        ("selfcheck_api_key_env", "", "non-empty string"),
        ("selfcheck_api_key_env", "OPENAI_API_KEY", "policy proxy session key"),
        ("selfcheck_model", None, "requires selfcheck_model"),
        ("selfcheck_model", "", "requires selfcheck_model"),
        ("selfcheck_base_url", None, "requires selfcheck_base_url"),
        ("selfcheck_base_url", "127.0.0.1:30000/v1", "http\\(s\\) URL"),
        ("algorithm", "grpo", "algorithm='ppo'"),
    ],
)
def test_bad_values_are_refused(field, value, message):
    config = _config()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.validate_selfcheck()


def test_a_single_attempt_may_retry_at_temperature_zero():
    """Test that retry_temperature=0 is accepted when there is no retry."""
    config = _config()
    config.selfcheck_max_attempts = 1
    config.selfcheck_retry_temperature = 0.0
    config.validate_selfcheck()


def test_solo_mode_is_refused_while_selfcheck_is_on():
    config = _config()
    config.econfig.solo_mode = True
    with pytest.raises(ValueError, match="solo_mode"):
        config.validate_selfcheck()


def test_endpoint_and_algorithm_are_only_required_when_selfcheck_is_on():
    """Test that defaults (no scorer endpoint, grpo) validate with selfcheck off."""
    config = Tau2PPOConfig()
    assert config.algorithm != "ppo"
    config.econfig.solo_mode = True
    config.validate_selfcheck()


# -- PPO contract under decision D1 (no whitening with the self-check) ------


def _recipe(monkeypatch, tmp_path, config_file, *overrides):
    from areal.api.cli_args import load_expr_config

    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("TAU2_TRIAL_NAME", "selfcheck-test")
    monkeypatch.delenv("TAU2_ACTOR_PATH", raising=False)
    monkeypatch.delenv("TAU2_CRITIC_PATH", raising=False)
    monkeypatch.delenv("SELFCHECK_MODEL", raising=False)
    monkeypatch.setenv("SELFCHECK_BASE_URL", "http://127.0.0.1:30000/v1")
    config, _ = load_expr_config(
        ["--config", f"examples/tau2/{config_file}", *overrides], Tau2PPOConfig
    )
    return config


def test_selfcheck_recipe_loads_and_passes_the_ppo_contract(monkeypatch, tmp_path):
    """Test that config_ppo_selfcheck.yaml is PPO with selfcheck and no whitening."""
    from examples.tau2.train import validate_ppo_contract

    config = _recipe(monkeypatch, tmp_path, "config_ppo_selfcheck.yaml")
    assert config.selfcheck is True
    assert config.actor.adv_norm is None
    assert config.selfcheck_model == "Qwen/Qwen3.8-27B-FP8"
    assert config.selfcheck_base_url == "http://127.0.0.1:30000/v1"
    validate_ppo_contract(config)


def test_selfcheck_recipe_refuses_group_level_whitening(monkeypatch, tmp_path):
    """Test that D1 means adv_norm=null, not merely 'not batch-level'."""
    from examples.tau2.train import validate_ppo_contract

    config = _recipe(monkeypatch, tmp_path, "config_ppo_selfcheck.yaml")
    config.actor.adv_norm = NormConfig(mean_level="group", std_level="group")
    config.validate_selfcheck()  # group level passes the self-check guard
    with pytest.raises(ValueError, match="requires actor.adv_norm=null"):
        validate_ppo_contract(config)


def test_ppo_without_selfcheck_still_requires_batch_whitening(monkeypatch, tmp_path):
    """Test that the D1 exception is opened only for the self-check."""
    from examples.tau2.train import validate_ppo_contract

    config = _recipe(monkeypatch, tmp_path, "config_ppo.yaml")
    validate_ppo_contract(config)
    config.actor.adv_norm = None
    with pytest.raises(ValueError, match="batch action-token advantage whitening"):
        validate_ppo_contract(config)


def test_selfcheck_recipe_needs_the_scorer_endpoint(monkeypatch, tmp_path):
    """Test that an unset SELFCHECK_BASE_URL fails at load, not mid-rollout."""
    from areal.api.cli_args import load_expr_config

    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("TAU2_TRIAL_NAME", "selfcheck-test")
    monkeypatch.delenv("SELFCHECK_BASE_URL", raising=False)
    with pytest.raises(Exception, match="SELFCHECK_BASE_URL"):
        load_expr_config(
            ["--config", "examples/tau2/config_ppo_selfcheck.yaml"], Tau2PPOConfig
        )


# -- startup script coverage --------------------------------------------------


def test_script_coverage_check_refuses_to_start_and_names_the_tasks():
    """I11: a task without user_scenario instructions blocks training."""
    from types import SimpleNamespace

    from examples.tau2.train import check_selfcheck_script_coverage

    config = _config()
    persona_only = SimpleNamespace(
        user_scenario=SimpleNamespace(
            model_dump=lambda mode: {"persona": "P", "instructions": None}
        )
    )
    rows = [{"domain": "airline", "task_id": "2", "task_pack": None}]
    with pytest.raises(ValueError, match=r"1 training tasks .*: airline/2"):
        check_selfcheck_script_coverage(
            config, rows, lambda *source: {"2": persona_only}
        )


def test_script_coverage_check_is_skipped_with_selfcheck_off():
    """Test that the check loads no task when the self-check is off."""
    from examples.tau2.train import check_selfcheck_script_coverage

    config = Tau2PPOConfig()

    def forbidden(*source):
        pytest.fail("loaded tasks with the self-check off")

    check_selfcheck_script_coverage(
        config, [{"domain": "x", "task_id": "1"}], forbidden
    )
