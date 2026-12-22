# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the τ² PPO recipe, finite coverage and frozen-policy warmup."""

from collections import Counter
from copy import deepcopy

import pytest
from datasets import Dataset

from examples.tau2 import ppo_data, task_pack, train
from examples.tau2.evaluation import Tau2AsyncEvalTrainer
from examples.tau2.utils import Tau2PPOConfig
from tests.test_ppo_critic_warmup import (
    _assert_state_equal,
    _make_trainer,
    _Workflow,
)

from areal.api.cli_args import load_expr_config
from areal.trainer.rl_trainer import PPOTrainer


def _config(monkeypatch, tmp_path):
    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("TAU2_TRIAL_NAME", "ppo-test")
    monkeypatch.delenv("TAU2_ACTOR_PATH", raising=False)
    monkeypatch.delenv("TAU2_CRITIC_PATH", raising=False)
    config, _ = load_expr_config(
        ["--config", "examples/tau2/config_ppo.yaml"], Tau2PPOConfig
    )
    return config


def test_per_episode_microbatch_config_reaches_head_critic_and_dump(
    monkeypatch, tmp_path
):
    """The opt-in survives structured loading, worker config conversion and dumps."""
    from dataclasses import asdict

    from omegaconf import OmegaConf

    from examples.tau2.critic_head import Tau2HeadCriticConfig
    from examples.tau2.utils import Tau2ActorConfig, Tau2CriticConfig

    assert not Tau2ActorConfig().per_episode_microbatching
    assert not Tau2CriticConfig().per_episode_microbatching
    config = _config(monkeypatch, tmp_path)
    assert config.actor.per_episode_microbatching
    assert config.critic.per_episode_microbatching

    head = Tau2HeadCriticConfig.from_critic(
        config.critic, head_bias_init=config.critic_head_bias_init, head_lr=None
    )

    assert head.per_episode_microbatching
    assert head.mb_spec.max_tokens_per_mb == 32768
    dumped = OmegaConf.to_container(OmegaConf.structured(config), resolve=True)
    assert dumped["actor"]["per_episode_microbatching"] is True
    assert dumped["critic"]["per_episode_microbatching"] is True
    assert asdict(head)["per_episode_microbatching"] is True


def test_ppo_default_contract_accepts_full_critic_and_async_loss(monkeypatch, tmp_path):
    """The shipped PPO config must select the intended engine/loss and defaults."""
    config = _config(monkeypatch, tmp_path)
    assert train.validate_tau2_recipe(config) == ("airline", "retail")
    Tau2AsyncEvalTrainer.validate_config(config)
    assert config.algorithm == "ppo"
    assert config.critic.path == config.actor.path
    assert "Qwen3-4B-Instruct-2507@" in config.actor.path
    assert config.critic.optimizer.lr == 1e-5
    assert config.actor.optimizer.lr == 1e-6
    assert config.critic.optimizer.warmup_steps is None
    assert config.critic.optimizer.warmup_steps_proportion == 0.015


def test_ppo_contract_wrong_combinations_refuse(monkeypatch, tmp_path):
    """Each incompatible switch is independently refused before any workers."""
    config = _config(monkeypatch, tmp_path)
    invalid = [
        ("actor.path", "Qwen/Qwen3.5-4B@wrong-policy"),
        ("critic", None),
        ("critic.is_critic", False),
        ("actor.use_direct_dis_loss", True),
        ("actor.use_sapo_loss", True),
        ("actor.use_cispo_loss", True),
        ("actor.eps_clip", 0.1),
        ("actor.eps_clip_higher", 0.28),
        ("actor.c_clip", 3.0),
        ("actor.gae_lambda", "areal.trainer.ppo.lambda_fn.sao_length_adaptive_gae"),
        ("actor.critic_gae_lambda", 0.95),
        ("actor.discount", 0.99),
        ("actor.reward_bias", 1.0),
        ("actor.overlong_reward_penalty", True),
        ("critic.freeze_critic_attention", True),
        ("critic.use_lora", True),
        ("critic.eps_clip", None),
        ("critic.mask_no_eos_with_zero", True),
        ("actor.kl_ctl", 0.001),
        ("critic_updates_before_actor", 2),
        ("actor.use_decoupled_loss", False),
        ("actor.recompute_logprob", False),
        ("actor.prox_logp_method", "reuse_train_logp"),
        ("actor.importance_sampling_level", "sequence"),
        ("actor.rejection_sampling.upper", 4.0),
        ("rollout.max_head_offpolicyness", 3),
        ("rollout.agent.tool_call_parser", "qwen3_coder"),
        ("evaluation_rollout.agent.tool_call_parser", "qwen3_coder"),
        ("eval_gconfig.temperature", 1.0),
        ("eval_gconfig.n_samples", 1),
        ("evaluator.freq_steps", 0),
    ]
    for path, value in invalid:
        broken = deepcopy(config)
        obj = broken
        *parents, name = path.split(".")
        for part in parents:
            obj = getattr(obj, part)
        setattr(obj, name, value)
        with pytest.raises(ValueError):
            train.validate_tau2_recipe(broken)

    # eval_before_train=True is still forbidden in qualification/smoke mode.
    smoke_with_step0 = deepcopy(config)
    smoke_with_step0.experiment_mode = "qualification"
    smoke_with_step0.evaluator.eval_before_train = True
    with pytest.raises(ValueError):
        train.validate_tau2_recipe(smoke_with_step0)


def test_user_aware_ppo_config_accepts_std_only_qwen_parser_and_no_step0_eval(
    monkeypatch, tmp_path
):
    """User-aware PPO config validates with std-only adv_norm, qwen parser, no step-0 eval."""
    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("TAU2_TRIAL_NAME", "a1-test")
    monkeypatch.delenv("TAU2_ACTOR_PATH", raising=False)
    monkeypatch.delenv("TAU2_CRITIC_PATH", raising=False)
    config, _ = load_expr_config(
        ["--config", "examples/tau2/config_user_aware_ppo.yaml"], Tau2PPOConfig
    )
    assert train.validate_tau2_recipe(config) == ("airline", "retail")
    Tau2AsyncEvalTrainer.validate_config(config)
    assert config.actor.adv_norm.mean_level is None
    assert config.actor.adv_norm.std_level == "batch"
    assert config.rollout.agent.tool_call_parser == "qwen"
    assert config.evaluation_rollout.agent.tool_call_parser == "qwen"
    assert config.evaluator.eval_before_train is False
    assert config.actor.backend == "fsdp:d3p1t1"
    assert config.rollout.backend == "sglang:d2p1t1"


def test_ppo_preflight_runs_runtime_checks_and_saver_sync(monkeypatch, tmp_path):
    """Preflight uses actual trainer guards, including run 527's failure."""
    config = _config(monkeypatch, tmp_path)
    for field, value in [
        ("freq_steps", 5),
        ("freq_epochs", 1),
        ("freq_secs", 60),
        ("mode", "async"),
    ]:
        broken = deepcopy(config)
        setattr(broken.saver, field, value)
        with pytest.raises(ValueError, match="Dedicated async eval"):
            Tau2AsyncEvalTrainer.validate_config(broken)
    config.num_critic_only_steps = 1
    config.dynamic_bs = True
    with pytest.raises(ValueError, match="dynamic_bs=False"):
        Tau2AsyncEvalTrainer.validate_config(config)
    config.dynamic_bs = False
    config.critic.ppo_n_minibatches = 2
    with pytest.raises(ValueError, match="Finite-tail critic"):
        Tau2AsyncEvalTrainer.validate_config(config)


class _WarmupTrainer(PPOTrainer):
    # Exercise the real τ² opt-in hook with the native training loop.
    _evaluate_during_critic_warmup = Tau2AsyncEvalTrainer._evaluate_during_critic_warmup


def test_ppo_warmup_freezes_actor_optimizer_push_and_rollout_policy():
    """Real CPU Adam state stays unchanged until N; critic and eval keep advancing."""
    trainer = _make_trainer(total_steps=12, num_critic_only_steps=10)
    trainer.__class__ = _WarmupTrainer
    trainer.config.algorithm = "ppo"
    seen = []
    original = trainer.actor.prepare_batch
    initial = deepcopy(trainer.actor.state_dict())

    def prepare(*args, **kwargs):
        seen.append(
            (deepcopy(trainer.actor.state_dict()), trainer.rollout.versions.copy())
        )
        return original(*args, **kwargs)

    trainer.actor.prepare_batch = prepare
    trainer.train(workflow=_Workflow())
    for actor_state, versions in seen[:11]:
        _assert_state_equal(actor_state, initial)
        assert versions == []
    assert len(trainer.actor.ppo_update_steps) == 2
    assert len(trainer.actor.scheduler_steps) == 2
    assert trainer.actor.weight_update_versions == [1, 2]
    assert trainer.rollout.versions == [1, 2]
    assert len(trainer.critic.ppo_update_steps) == 12
    assert len(trainer._eval_calls) == 12
    assert [c["data"]["ppo/critic_only"] for c in trainer.stats_logger.commits] == [
        1
    ] * 10 + [0, 0]
    assert [c["data"]["ppo/policy_version"] for c in trainer.stats_logger.commits] == [
        0
    ] * 10 + [1, 2]


def test_ppo_zero_warmup_preserves_native_updates():
    """N=0 has exactly the native optimizer, scheduler and version sequence."""
    native = _make_trainer(total_steps=3, num_critic_only_steps=0)
    ppo = _make_trainer(total_steps=3, num_critic_only_steps=0)
    ppo.__class__ = _WarmupTrainer
    ppo.config.algorithm = "ppo"
    native.train(workflow=_Workflow())
    ppo.train(workflow=_Workflow())
    _assert_state_equal(ppo.actor.state_dict(), native.actor.state_dict())
    _assert_state_equal(ppo.critic.state_dict(), native.critic.state_dict())
    assert (
        ppo.actor.weight_update_versions
        == native.actor.weight_update_versions
        == [1, 2, 3]
    )
    assert len(ppo.actor.scheduler_steps) == 3
    assert all("ppo/critic_only" not in c["data"] for c in ppo.stats_logger.commits)


@pytest.fixture
def pools(monkeypatch, tmp_path):
    config = _config(monkeypatch, tmp_path)
    packs = [tmp_path / "pack-a", tmp_path / "pack-b"]
    for pack in packs:
        pack.mkdir()
    config.train_task_packs = list(map(str, packs))
    config.domains = ["airline", "retail", "telecom"]
    kwargs = {
        "domain": tuple(config.domains),
        "provenance": {},
        "variant": "fixed",
        "seed": 42,
    }
    monkeypatch.setattr(
        task_pack,
        "domains",
        lambda p: ["airline", "retail"] if p == str(packs[0]) else ["telecom"],
    )
    monkeypatch.setattr(
        task_pack,
        "task_ids",
        lambda p, d: ["same-id", "p1"] if d == "airline" else ["same-id"],
    )

    def official(**kw):
        return Dataset.from_list(
            [
                {
                    "domain": d,
                    "task_id": "same-id",
                    "split": "train",
                    "source_id": f"tau2:{d}:same-id",
                }
                for d in kw["domain"]
            ]
        )

    monkeypatch.setattr(train, "get_tau2_dataset", official)
    return config, kwargs, packs


def test_ppo_multi_pack_schedule_preserves_every_source_equally(pools):
    """Optional Telecom and official tasks share one uniform repeated schedule."""
    config, kwargs, packs = pools
    config.samples_per_task_per_epoch = 3
    rows = list(ppo_data.build_ppo_train_dataset(config, kwargs))
    counts = Counter((r["domain"], r["task_id"], r["task_pack"]) for r in rows)
    assert len(counts) == 6 and set(counts.values()) == {3}
    assert config.domain_effective_episodes == {"airline": 9, "retail": 6, "telecom": 3}
    assert len({r["source_id"] for r in rows}) == 6
    assert {r["task_pack"] for r in rows} == {None, *map(str, packs)}
    assert not any(r["domain"] == "telecom" and r["task_pack"] is None for r in rows)
    assert rows == list(ppo_data.build_ppo_train_dataset(config, kwargs))


def test_ppo_nonuniform_budget_and_truncation_refuse(pools):
    """Budgets, drop-last, duplicate packs and task limits cannot bias coverage."""
    config, kwargs, packs = pools
    for budgets in [
        {"airline": 3},
        {"airline": 6, "retail": 2, "telecom": 1},
        {"airline": 2, "retail": 2, "telecom": 1},
    ]:
        config.domain_effective_episodes = budgets
        with pytest.raises(ValueError, match="repeat every task equally"):
            ppo_data.build_ppo_train_dataset(config, kwargs)
    config.domain_effective_episodes = {}
    config.task_limit = 5
    with pytest.raises(ValueError, match="must not truncate"):
        ppo_data.build_ppo_train_dataset(config, kwargs)
    config.task_limit = None
    config.train_dataset.drop_last = True
    with pytest.raises(ValueError, match="drop_last=false"):
        ppo_data.build_ppo_train_dataset(config, kwargs)
    config.train_dataset.drop_last = False
    config.train_task_packs.append(str(packs[0]))
    with pytest.raises(ValueError, match="Duplicate task pack"):
        ppo_data.build_ppo_train_dataset(config, kwargs)


def test_ppo_pack_domain_outside_selection_is_skipped(pools, monkeypatch):
    """Test that a pack domain absent from `domains` leaves the pool when the run
    trains on a subset of the pack's domains."""
    # Arrange: one pack carrying all three domains, a run training on A/R only.
    config, kwargs, packs = pools
    config.train_task_packs = [str(packs[0])]
    config.domains = ["airline", "retail"]
    config.samples_per_task_per_epoch = 1
    monkeypatch.setattr(
        task_pack, "domains", lambda p: ["airline", "retail", "telecom"]
    )
    kwargs = {**kwargs, "domain": ("airline", "retail")}
    # Act
    rows = list(ppo_data.build_ppo_train_dataset(config, kwargs))
    # Assert: Telecom is gone, both selected domains keep official and pack tasks.
    assert {r["domain"] for r in rows} == {"airline", "retail"}
    identities = {(r["domain"], r["task_id"], r["task_pack"]) for r in rows}
    assert identities == {
        ("airline", "same-id", None),
        ("airline", "same-id", str(packs[0])),
        ("airline", "p1", str(packs[0])),
        ("retail", "same-id", None),
        ("retail", "same-id", str(packs[0])),
    }
    assert set(config.domain_effective_episodes) == {"airline", "retail"}


def test_ppo_pack_with_no_selected_domain_refuses(pools):
    """Test that a pack contributing no task at all refuses instead of being ignored."""
    # Arrange: pack-b is Telecom-only, and this run does not train on Telecom.
    config, kwargs, _ = pools
    config.domains = ["airline", "retail"]
    kwargs = {**kwargs, "domain": ("airline", "retail")}
    # Act / Assert
    with pytest.raises(ValueError, match="all outside the selected"):
        ppo_data.build_ppo_train_dataset(config, kwargs)


def test_ppo_check_config_uses_runtime_guards_without_workers(pools, monkeypatch):
    """The command path itself catches cadence and truncated formal coverage."""
    _, _, packs = pools
    monkeypatch.setattr(train.benchmark_variant, "validate_task_files", lambda *a: None)
    monkeypatch.setattr(
        ppo_data,
        "build_ppo_eval_dataset",
        lambda *a: Dataset.from_list(
            [
                {
                    "domain": "airline",
                    "task_id": "test-only",
                    "source_id": "tau2:airline:test-only",
                }
            ]
        ),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("check-config tried to resolve weights or initialize workers")

    monkeypatch.setattr(train, "resolve_actor_snapshot", forbidden)
    monkeypatch.setattr(Tau2AsyncEvalTrainer, "__init__", forbidden)
    args = [
        "--config",
        "examples/tau2/config_ppo.yaml",
        "--check-config",
        f"train_task_packs=[{packs[0]}]",
        "num_critic_only_steps=0",
    ]
    with pytest.raises(ValueError, match="frequencies to match"):
        train.main([*args, "saver.freq_steps=5"])
    with pytest.raises(ValueError, match="complete epochs"):
        train.main([*args, "total_train_steps=1"])
    train.main(args)


def test_ppo_eval_composes_fixed_airline_retail_and_official_telecom(
    monkeypatch, tmp_path
):
    """Evaluation is test-only and independent of training domains/packs."""
    config = _config(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        ppo_data.benchmark_variant, "validate_task_files", lambda *a: calls.append(a)
    )

    def official(**kwargs):
        assert kwargs["split"] == "test" and kwargs["experiment_mode"] == "formal"
        return Dataset.from_list(
            [
                {
                    "domain": d,
                    "task_id": str(i),
                    "split": "test",
                    "source_id": f"tau2:{d}:{i}",
                }
                for d in kwargs["domain"]
                for i in range({"airline": 20, "retail": 40, "telecom": 40}[d])
            ]
        )

    monkeypatch.setattr(train, "get_tau2_dataset", official)
    rows = ppo_data.build_ppo_eval_dataset(
        config, {"domain": ("airline", "retail"), "variant": "fixed"}
    )
    assert Counter(r["domain"] for r in rows) == {
        "airline": 20,
        "retail": 40,
        "telecom": 40,
    }
    assert calls == [("fixed", ("airline", "retail", "telecom"))]
    assert len(rows) * config.eval_gconfig.n_samples == 400
    assert benchmark_telecom_is_official()


def benchmark_telecom_is_official():
    return (
        ppo_data.benchmark_variant.TASK_FILE_SHA256["fixed"]["telecom"]
        == ppo_data.benchmark_variant.TASK_FILE_SHA256["official"]["telecom"]
    )


def test_ppo_eval_wrong_size_refuses(monkeypatch, tmp_path):
    """Missing Telecom rows cannot silently change the evaluation denominator."""
    config = _config(monkeypatch, tmp_path)
    monkeypatch.setattr(
        ppo_data.benchmark_variant, "validate_task_files", lambda *a: None
    )
    monkeypatch.setattr(
        train,
        "get_tau2_dataset",
        lambda **kw: Dataset.from_list([{"domain": "airline", "task_id": "x"}]),
    )
    with pytest.raises(ValueError, match="20/40/40"):
        ppo_data.build_ppo_eval_dataset(config, {})


def test_ppo_critic_checkpoint_override_survives_actor_resolution(
    monkeypatch, tmp_path
):
    """A pretrained scalar checkpoint must not be replaced by the actor backbone."""
    config = _config(monkeypatch, tmp_path)
    checkpoint = tmp_path / "critic-checkpoint"
    checkpoint.mkdir()
    config.critic.path = str(checkpoint)
    monkeypatch.setattr(
        train, "resolve_pinned_hf_snapshot", lambda _: "/resolved/actor"
    )
    train.resolve_actor_snapshot(config)
    assert config.actor.path == "/resolved/actor"
    assert config.critic.path == str(checkpoint)


def test_critic_only_full_parameter_recipe_accepts_original_settings(
    monkeypatch, tmp_path
):
    """Run 480's configuration admits the single attention-freezing change."""
    from scripts.tau2.train_critic import (
        fill_derived_train_steps,
        validate_tau2_critic_config,
    )

    _config(monkeypatch, tmp_path)
    config, _ = load_expr_config(
        [
            "--config",
            "examples/tau2/config_critic_production.yaml",
            "critic.freeze_critic_attention=false",
            "actor.path=Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "rollout.agent.tool_call_parser=qwen25",
            "econfig.benchmark_variant=fixed",
        ],
        Tau2PPOConfig,
    )
    fill_derived_train_steps(config, train_rows=747)
    validate_tau2_critic_config(config, train_rows=747, validation_rows=60)
    assert config.critic.freeze_critic_attention is False
    assert config.total_train_steps == config.num_critic_only_steps == 94
    assert config.critic.optimizer.lr == 5e-6
    assert config.train_batch_episodes == 16


def test_ppo_single_domain_retail_train_with_dual_eval_domains(pools, monkeypatch):
    """Single-domain Retail PPO trains only Retail while evaluating Airline + Retail."""
    config, kwargs, packs = pools
    config.train_task_packs = [str(packs[0])]
    config.domains = ["retail"]
    config.eval_domains = ["airline", "retail"]
    config.econfig.domain = "mixed"
    config.samples_per_task_per_epoch = 1
    config.total_train_steps = 120
    config.effective_episodes = 240
    monkeypatch.setattr(task_pack, "domains", lambda p: ["retail"])
    monkeypatch.setattr(
        ppo_data.benchmark_variant, "validate_task_files", lambda *a: None
    )

    assert train.validate_tau2_recipe(config) == ("retail",)
    rows = list(
        ppo_data.build_ppo_train_dataset(config, {**kwargs, "domain": ("retail",)})
    )
    assert {r["domain"] for r in rows} == {"retail"}
    assert set(config.domain_effective_episodes) == {"retail"}

    def official_eval(**kw):
        assert kw["split"] == "test"
        return Dataset.from_list(
            [
                {"domain": d, "task_id": f"{d}-{i}"}
                for d in kw["domain"]
                for i in range({"airline": 20, "retail": 40}[d])
            ]
        )

    monkeypatch.setattr(train, "get_tau2_dataset", official_eval)
    eval_rows = ppo_data.build_ppo_eval_dataset(config, {"variant": "fixed"})
    assert Counter(r["domain"] for r in eval_rows) == {"airline": 20, "retail": 40}
    summary = ppo_data.ppo_config_summary(config, Dataset.from_list(rows), eval_rows)
    assert summary["train_domains"] == ["retail"]
    assert summary["eval_domains"] == ["airline", "retail"]


def test_ppo_user_memory_missing_weight_raises():
    """Active user_loss_agg_mode must fail fast instead of silently falling back."""
    from types import SimpleNamespace

    from examples.tau2.evaluation import Tau2PPOTrainer

    trainer = object.__new__(Tau2PPOTrainer)
    trainer.config = SimpleNamespace(
        user_reliability_weight=False,
        user_loss_agg_mode="user_bal",
    )
    trainer._user_memory = SimpleNamespace(
        loss_agg_mode="user_bal",
        process_batch=lambda batch: {},
    )
    with pytest.raises(RuntimeError, match="requires user_aware_weight"):
        Tau2PPOTrainer._process_rollout_batch(trainer, [{"input_ids": None}])


def test_tau2_vapo_standalone_contract_seed_isolation_and_6gpu_rjob_dryrun(
    monkeypatch, tmp_path
):
    """Verify standalone τ² VAPO config, negative contract guards, Stage-A (seed=10042)
    vs Stage-B (seed=42) Retail schedule alignment, and 6-GPU non-privileged RJob dry-run."""
    import os
    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path / "vapo-run"))
    monkeypatch.setenv("TAU2_TRIAL_NAME", "retail-vapo-3user-w30")
    monkeypatch.delenv("TAU2_ACTOR_PATH", raising=False)
    monkeypatch.delenv("TAU2_CRITIC_PATH", raising=False)

    cfg, _ = load_expr_config(
        [
            "--config",
            str(repo_root / "examples/tau2/config_tau2_vapo.yaml"),
            "domains=[retail]",
            "eval_domains=[airline,retail]",
            "econfig.domain=mixed",
            "offline_eval_only=true",
            "cluster.n_gpus_per_node=4",
            "rollout.backend=sglang:d1p1t1",
            "actor.backend=fsdp:d3p1t1",
        ],
        Tau2PPOConfig,
    )
    assert train.validate_tau2_recipe(cfg) == ("retail",)
    Tau2AsyncEvalTrainer.validate_config(cfg)
    assert cfg.algorithm == "vapo"
    assert cfg.critic is not None and cfg.critic.is_critic
    assert (
        cfg.actor.gae_lambda == "areal.trainer.ppo.lambda_fn.vapo_length_adaptive_gae"
    )
    assert dict(cfg.actor.gae_lambda_kwargs) == {"alpha": 0.05}
    assert cfg.actor.critic_gae_lambda == 1.0
    assert cfg.actor.eps_clip == 0.2
    assert cfg.actor.eps_clip_higher == 0.28
    assert cfg.actor.loss_reduction == "token_mean"
    assert cfg.actor.adv_norm is not None
    assert (cfg.actor.adv_norm.mean_level, cfg.actor.adv_norm.std_level) == (
        "batch",
        "batch",
    )
    assert len(cfg.econfig.user_pool) == 3
    assert cfg.critic_user_memory is False
    assert cfg.critic_user_scenario is False
    assert cfg.user_loss_agg_mode == "none"
    assert cfg.actor.user_adv_norm is False
    assert cfg.enable_offload is False
    assert cfg.actor.per_episode_microbatching is False
    assert cfg.critic.per_episode_microbatching is False

    # Negative guards: UA-PPO privileges and non-VAPO GAE/clip/adv_norm MUST fail.
    for bad_ovr, err_pat in (
        ("critic_user_memory=true", "require PPO"),
        ("critic_user_scenario=true", "requires PPO"),
        ("user_loss_agg_mode=turn_sqrt", "require PPO"),
        ("actor.user_adv_norm=true", "require PPO"),
        ("user_reliability_weight=true", "requires PPO"),
        ("train_user_boundary_values=true", "require ppo or sao"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            load_expr_config(
                [
                    "--config",
                    str(repo_root / "examples/tau2/config_tau2_vapo.yaml"),
                    bad_ovr,
                ],
                Tau2PPOConfig,
            )

    for field_path, bad_val in (
        ("actor.eps_clip_higher", 0.2),
        ("actor.gae_lambda", 1.0),
        ("actor.critic_gae_lambda", 0.95),
        ("actor.adv_norm.mean_level", None),
    ):
        broken = deepcopy(cfg)
        obj = broken
        *parents, name = field_path.split(".")
        for part in parents:
            obj = getattr(obj, part)
        setattr(obj, name, bad_val)
        with pytest.raises(ValueError):
            train.validate_tau2_recipe(broken)

    # Verify Stage-B VAPO (seed=42) Retail schedule matches multi-user PPO (seed=42) 1-to-1,
    # while Stage-A warmup (seed=10042) produces a distinct shuffled task order:
    fake_pack = tmp_path / "retail-pack"
    fake_pack.mkdir()
    monkeypatch.setattr(task_pack, "domains", lambda p: ["retail"])
    monkeypatch.setattr(
        task_pack,
        "_task_pack_rows",
        lambda pack, domains, provenance, seed: [
            {"domain": "retail", "task_id": f"p-{i}", "task_pack": pack}
            for i in range(40)
        ],
    )
    monkeypatch.setattr(
        train,
        "get_tau2_dataset",
        lambda **kw: Dataset.from_list(
            [
                {
                    "domain": "retail",
                    "task_id": f"off-{i}",
                    "split": "train",
                    "source_id": f"tau2:retail:off-{i}",
                }
                for i in range(10)
            ]
        ),
    )

    ppo_cfg, _ = load_expr_config(
        [
            "--config",
            str(repo_root / "examples/tau2/config_multi_user_ppo.yaml"),
            "domains=[retail]",
            "eval_domains=[airline,retail]",
            "econfig.domain=mixed",
        ],
        Tau2PPOConfig,
    )
    ppo_cfg.train_task_packs = [str(fake_pack)]
    cfg.train_task_packs = [str(fake_pack)]
    warm_cfg = deepcopy(cfg)
    warm_cfg.seed = 10042

    ds_ppo = ppo_data.build_ppo_train_dataset(
        ppo_cfg,
        {"domain": ("retail",), "provenance": {}, "variant": "fixed", "seed": 42},
    )
    ds_vapo_b = ppo_data.build_ppo_train_dataset(
        cfg, {"domain": ("retail",), "provenance": {}, "variant": "fixed", "seed": 42}
    )
    ds_vapo_a = ppo_data.build_ppo_train_dataset(
        warm_cfg,
        {"domain": ("retail",), "provenance": {}, "variant": "fixed", "seed": 10042},
    )
    ids_ppo = [r["source_id"] for r in ds_ppo]
    ids_vapo_b = [r["source_id"] for r in ds_vapo_b]
    ids_vapo_a = [r["source_id"] for r in ds_vapo_a]
    assert ids_vapo_b == ids_ppo
    assert ids_vapo_a != ids_vapo_b

    # Same-seed rejection in standalone launcher & submitter:
    same_seed = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh"),
            "--domain",
            "retail",
            "--warmup-seed",
            "42",
            "--seed",
            "42",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert same_seed.returncode == 2
    assert "must differ from --seed" in same_seed.stderr

    # End-to-end 6-GPU non-privileged RJob dry-run pinned to 0111 at P=2:
    dry = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh"),
            "--domain",
            "retail",
            "--arm",
            "3user_ensemble",
            "--node-tag",
            "0111",
            "--priority",
            "2",
            "--dry-run",
        ],
        cwd=str(repo_root),
        env={**os.environ},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "warmup-vapo-3user-retail-s30" in dry.stdout
    assert "retail-vapo-3user-w30" in dry.stdout
    assert "steps=30, warmup_seed=10042, bias_init=0.39" in dry.stdout
    assert "epochs=24, steps=120, main_seed=42, ckpt_every=20" in dry.stdout
    assert "--gpu 6" in dry.stdout
    assert "--priority 2" in dry.stdout
    assert (
        "--positive-tags node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn" in dry.stdout
    )
    assert "--privileged" not in dry.stdout

    # Qwen3-8B τ² VAPO contract, launcher --check-config readback, and 6-GPU RJob dry-run:
    cfg_8b = deepcopy(cfg)
    cfg_8b.actor.path = train.PINNED_TAU2_ACTOR_MODEL_8B
    cfg_8b.critic.path = train.PINNED_TAU2_ACTOR_MODEL_8B
    cfg_8b.enable_offload = True
    cfg_8b.critic.offload = True
    assert train.validate_tau2_recipe(cfg_8b) == ("retail",)
    assert cfg_8b.actor.scheduling_spec[0].env_vars == {}

    bad_8b = deepcopy(cfg_8b)
    bad_8b.actor.path = "Qwen/Qwen3-8B@unpinned-revision"
    with pytest.raises(ValueError, match="Qwen3-8B"):
        train.validate_tau2_recipe(bad_8b)

    bad_cli = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh"),
            "--domain",
            "retail",
            "--actor-model",
            "qwen3-14b",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert bad_cli.returncode == 2
    assert "qwen3-4b|qwen3-8b" in bad_cli.stderr

    dry_8b = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh"),
            "--domain",
            "retail",
            "--arm",
            "3user_ensemble",
            "--actor-model",
            "qwen3-8b",
            "--node-tag",
            "0111",
            "--priority",
            "2",
            "--dry-run",
        ],
        cwd=str(repo_root),
        env={**os.environ},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "actor_model=qwen3-8b" in dry_8b.stdout
    assert "warmup-vapo-3user-retail-s30-qwen3-8b" in dry_8b.stdout
    assert "retail-vapo-3user-w30-qwen3-8b" in dry_8b.stdout
    assert "lgx-retail-vapo-3u-w30-qwen3-8b-6g" in dry_8b.stdout
    assert "--gpu 6" in dry_8b.stdout
    assert "--priority 2" in dry_8b.stdout
    assert (
        "--positive-tags node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn"
        in dry_8b.stdout
    )

    import json

    argv_printer = tmp_path / "argv_printer.py"
    argv_printer.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "print(json.dumps({'argv': sys.argv, 'actor': os.environ.get('TAU2_ACTOR_PATH')}))\n",
        encoding="utf-8",
    )
    argv_printer.chmod(0o755)
    check_8b = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts/tau2/run_tau2_vapo.sh"),
            "warmup_3user",
            "retail",
            "formal",
            "--actor-model",
            "qwen3-8b",
            "--check-config",
        ],
        cwd=str(repo_root),
        env={
            **os.environ,
            "AREAL_PYTHON": str(argv_printer),
            "TAU2_AREAL_PACK": str(fake_pack),
            "TAU2_PPO_ARTIFACT_ROOT": str(tmp_path / "ppo-runs-8b"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    captured_8b = json.loads(check_8b.stdout.strip())
    assert captured_8b["actor"] == train.PINNED_TAU2_ACTOR_MODEL_8B
    assert "trial_name=warmup-vapo-3user-retail-s30-qwen3-8b" in captured_8b["argv"]
    assert "enable_offload=true" in captured_8b["argv"]
    assert "critic.offload=true" in captured_8b["argv"]
    assert "actor.per_episode_microbatching=true" in captured_8b["argv"]
    assert "critic.per_episode_microbatching=true" in captured_8b["argv"]

    # 3-component VAPO method (--critic-input memory and memory_scenario --no-adv-center --loss-agg batch_turn_sqrt) on 4B & 8B:
    for critic_input, critic_tag, exp_scen_str in (
        ("memory", "memory", "false"),
        ("memory_scenario", "ms", "true"),
    ):
        for actor_model, model_tag, exp_actor_path in (
            ("qwen3-4b", "", train.PINNED_TAU2_ACTOR_MODEL),
            ("qwen3-8b", "-qwen3-8b", train.PINNED_TAU2_ACTOR_MODEL_8B),
        ):
            dry_ours = subprocess.run(
                [
                    "bash",
                    str(repo_root / "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh"),
                    "--domain",
                    "retail",
                    "--gpus",
                    "4",
                    "--actor-model",
                    actor_model,
                    "--critic-input",
                    critic_input,
                    "--no-adv-center",
                    "--loss-agg",
                    "batch_turn_sqrt",
                    "--turn-min-tokens",
                    "64",
                    "--node-tag",
                    "0111",
                    "--priority",
                    "2",
                    "--dry-run",
                ],
                cwd=str(repo_root),
                env={**os.environ},
                capture_output=True,
                text=True,
                check=True,
            )
            assert (
                f"warmup-vapo-3user-{critic_tag}-retail-s30{model_tag}"
                in dry_ours.stdout
            )
            assert (
                f"retail-vapo-3user-{critic_tag}-w30{model_tag}-nocenter-btsqrt64"
                in dry_ours.stdout
            )
            assert "run_nb=1, nb_domains=retail" in dry_ours.stdout
            assert "--gpu 4" in dry_ours.stdout

            check_main = subprocess.run(
                [
                    "bash",
                    str(repo_root / "scripts/tau2/run_tau2_vapo.sh"),
                    "3user_ensemble",
                    "retail",
                    "formal",
                    "--actor-model",
                    actor_model,
                    "--critic-input",
                    critic_input,
                    "--no-adv-center",
                    "--loss-agg",
                    "batch_turn_sqrt",
                    "--turn-min-tokens",
                    "64",
                    "--check-config",
                ],
                cwd=str(repo_root),
                env={
                    **os.environ,
                    "AREAL_PYTHON": str(argv_printer),
                    "TAU2_AREAL_PACK": str(fake_pack),
                    "TAU2_PPO_ARTIFACT_ROOT": str(
                        tmp_path / f"ppo-runs-ours-{critic_input}-{actor_model}"
                    ),
                },
                capture_output=True,
                text=True,
                check=True,
            )
            cap_ours = json.loads(check_main.stdout.strip())
            assert cap_ours["actor"] == exp_actor_path
            assert (
                f"trial_name=retail-vapo-3user-{critic_tag}-w30{model_tag}-nocenter-btsqrt64"
                in cap_ours["argv"]
            )
            assert "critic_user_memory=true" in cap_ours["argv"]
            assert f"critic_user_scenario={exp_scen_str}" in cap_ours["argv"]
            assert "+actor.center_advantages=false" in cap_ours["argv"]
            assert "user_loss_agg_mode=batch_turn_sqrt" in cap_ours["argv"]
            assert "user_turn_min_tokens=64" in cap_ours["argv"]

    for scen_flag in (False, True):
        cfg_ours = deepcopy(cfg)
        cfg_ours.critic_user_memory = True
        cfg_ours.critic_user_scenario = scen_flag
        cfg_ours.user_memory_enabled = True
        cfg_ours.user_memory_init_path = str(tmp_path / "user_memory_state.json")
        cfg_ours.actor.center_advantages = False
        cfg_ours.user_loss_agg_mode = "batch_turn_sqrt"
        cfg_ours.user_turn_min_tokens = 64
        assert train.validate_tau2_recipe(cfg_ours) == ("retail",)

    # Negative check: critic_user_scenario on GRPO (no critic) must still raise ValueError.
    cfg_bad_scen = deepcopy(cfg)
    cfg_bad_scen.algorithm = "grpo"
    cfg_bad_scen.critic = None
    cfg_bad_scen.critic_user_scenario = True
    with pytest.raises(ValueError, match="critic_user_scenario requires PPO or VAPO"):
        cfg_bad_scen.__post_init__()


def test_tau2_gigpo_concat_observations_strip_tool_call_uuids_and_cluster_cross_user():
    """τ² GiGPO must cluster identical DB tool JSONs across different user simulators & UUIDs."""
    import torch

    from examples.colbench.gigpo import STEP_GAMMA, token_advantages

    from areal.api.io_struct import ModelResponse
    from areal.experimental.openai.types import (
        AgentWorkflowResult,
        InteractionWithTokenLogpReward,
    )
    from areal.utils.data import concat_padded_tensors

    def _build_two_turn_leaf(
        *,
        opening_user_msg: str,
        tool_call_uuid: str,
        tool_json: str,
        reward: float,
        task_key: str = "retail:task_42",
    ) -> dict[str, torch.Tensor]:
        sys_msg = {"role": "system", "content": "Retail policy instructions"}
        greet_msg = {"role": "assistant", "content": "Hi! How can I help you today?"}
        u0_msg = {"role": "user", "content": opening_user_msg}
        t0_msgs = [sys_msg, greet_msg, u0_msg]
        node0 = InteractionWithTokenLogpReward(
            messages=t0_msgs,
            chat_template_type="concat",
            output_message_list=[
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": tool_call_uuid}],
                }
            ],
            model_response=ModelResponse(
                input_tokens=[1, 2, 3],
                output_tokens=[10, 11],
                output_logprobs=[-0.1, -0.2],
                output_versions=[0, 0],
            ),
        )
        tool_msg = {
            "role": "tool",
            "tool_call_id": tool_call_uuid,
            "content": tool_json,
        }
        t1_msgs = [*t0_msgs, *node0.output_message_list, tool_msg]
        node1 = InteractionWithTokenLogpReward(
            messages=t1_msgs,
            parent=node0,
            chat_template_type="concat",
            output_message_list=[{"role": "assistant", "content": "Done!"}],
            model_response=ModelResponse(
                input_tokens=[1, 2, 3, 10, 11, 20, 21],
                output_tokens=[30, 31, 32],
                output_logprobs=[-0.1, -0.1, -0.1],
                output_versions=[0, 0, 0],
            ),
            reward=reward,
        )
        node1.apply_episode_result(
            AgentWorkflowResult(
                reward=reward,
                terminated=True,
                truncated=False,
                bootstrap_mask=False,
                stop_reason="stop",
                metadata={"gigpo": True, "gigpo_task_key": task_key},
            ),
            episode_id=1,
        )
        return node1.to_tensor_dict()

    # 4 rollouts in a group_mixed batch: 2 with user A, 2 with user B.
    # All 4 call find_user_id and receive the exact same DB output `sara_doe_496`
    # under 4 different random tool_call_id UUIDs!
    r0 = _build_two_turn_leaf(
        opening_user_msg="Hi, I am Sara Doe.",
        tool_call_uuid="call_uuid_001",
        tool_json='{"user_id":"sara_doe_496"}',
        reward=1.0,
    )
    r1 = _build_two_turn_leaf(
        opening_user_msg="Hello, Sara Doe here, need a return.",
        tool_call_uuid="call_uuid_002",
        tool_json='{"user_id":"sara_doe_496"}',
        reward=1.0,
    )
    r2 = _build_two_turn_leaf(
        opening_user_msg="Hi, I am Sara Doe.",
        tool_call_uuid="call_uuid_003",
        tool_json='{"user_id":"sara_doe_496"}',
        reward=0.0,
    )
    r3 = _build_two_turn_leaf(
        opening_user_msg="Hello, Sara Doe here, need a return.",
        tool_call_uuid="call_uuid_004",
        tool_json='{"user_id":"sara_doe_496"}',
        reward=0.0,
    )
    group = concat_padded_tensors([r0, r1, r2, r3])
    adv, stats = token_advantages(
        group["rewards"],
        group["gigpo_observations"],
        group["turn_ids"],
        group["loss_mask"],
    )
    assert adv.shape == group["loss_mask"].shape
    # Turn 0 clusters into {r0, r2} (User A) and {r1, r3} (User B), both nonzero!
    assert stats["gigpo/first_actions"] == 4.0
    assert stats["gigpo/first_nonzero"] == 4.0
    # Turn 1 clusters ALL 4 rollouts across User A + User B despite 4 distinct UUIDs!
    assert stats["gigpo/later_cross_actions"] == 4.0
    assert stats["gigpo/later_cross_nonzero"] == 4.0
    # Prompt tokens (loss_mask == 0) strictly get 0 advantage; winners > 0, losers < 0.
    assert torch.all(adv[~group["loss_mask"].bool()] == 0.0)
    assert torch.all(adv[0][group["loss_mask"][0].bool()] > 0.0)
    assert torch.all(adv[2][group["loss_mask"][2].bool()] < 0.0)
    assert STEP_GAMMA == 0.95

    # Negative check: mixing two different tasks in one GiGPO prompt group must fail!
    bad = _build_two_turn_leaf(
        opening_user_msg="Hi, I am Sara Doe.",
        tool_call_uuid="call_uuid_999",
        tool_json='{"user_id":"sara_doe_496"}',
        reward=1.0,
        task_key="retail:different_task",
    )
    bad_group = concat_padded_tensors([r0, bad])
    with pytest.raises(ValueError, match="different τ² tasks"):
        token_advantages(
            bad_group["rewards"],
            bad_group["gigpo_observations"],
            bad_group["turn_ids"],
            bad_group["loss_mask"],
        )
