# SPDX-License-Identifier: Apache-2.0
"""Pin the config-loading contract of the unified tau2 training entrypoint.

`scripts/train/submit_tau2_train.sh` builds a `POD_CMD` shell program and hands it
to `rjob submit`. Everything that decides which Hydra config file is loaded and
which overrides reach `examples/tau2/train.py` lives inside that program, so a
refactor of the surrounding RJob/GPU/GPFS boilerplate can silently change a run's
configuration without any test noticing.

These tests replay the real chain

    submit_tau2_train.sh -> run_user_aware_ppo.sh | run_tau2_grpo.sh
                         -> scripts/tau2/run.sh   -> examples/tau2/train.py

with a stub `rjob` (captures `POD_CMD`) and a stub `AREAL_PYTHON` (captures the
final argv). No GPU, no network, no GPFS: the pod program's arm `case` block is
executed directly with harness-supplied roots.

The golden override vectors in `TAU2_TRAIN_GOLDENS` are the pin. Adding,
dropping or retyping any override for any arm fails here.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

NODE_TAG = "node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn"

# Tokens whose value is a harness-local absolute path, replaced before comparison.
_PATH_OVERRIDE_KEYS = ("train_task_packs", "critic.path", "user_memory_init_path")


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #


def _write_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _stub_bin(tmp_path: Path) -> Path:
    """A PATH directory holding a `rjob` that dumps the pod program it is given."""
    stub_bin = tmp_path / "bin"
    _write_exec(
        stub_bin / "rjob",
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'printf \'%s\' "${@: -1}" > "${POD_CMD_DUMP:?}"\n'
        "printf 'RJOB_ARGS %s\\n' \"${*:1:$#-1}\"\n",
    )
    return stub_bin


def _argv_printer(tmp_path: Path) -> Path:
    """A stand-in for `AREAL_PYTHON` that appends each invocation as JSON."""
    return _write_exec(
        tmp_path / "bin" / "argv-printer",
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))'"
        ' "$@" >> "${ARGV_DUMP:?}"\n',
    )


def capture_pod_cmd(tmp_path: Path, launcher: str, *args: str, **env: str) -> str:
    """Run a `submit_*.sh` launcher in dry-run mode and return its `POD_CMD`."""
    stub_bin = _stub_bin(tmp_path)
    dump = tmp_path / "pod_cmd.sh"
    run_env = dict(
        os.environ,
        PATH=f"{stub_bin}:{os.environ.get('PATH', '')}",
        POD_CMD_DUMP=str(dump),
        **env,
    )
    res = subprocess.run(
        ["bash", str(REPO_ROOT / launcher), *args],
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"{launcher} {args} failed:\n{res.stderr}\n{res.stdout}"
    assert dump.is_file(), f"{launcher} never reached `rjob submit`:\n{res.stdout}"
    return dump.read_text(encoding="utf-8")


def _arm_case_block(pod_cmd: str) -> str:
    """Return the pod program's arm dispatch `case ... esac` block."""
    lines = pod_cmd.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith('case "')]
    ends = [i for i, ln in enumerate(lines) if ln == "esac"]
    assert starts and ends, "no arm `case` block found in POD_CMD"
    start = starts[0]
    end = next(i for i in ends if i > start)
    return "\n".join(lines[start : end + 1]) + "\n"


def _pod_exports(pod_cmd: str, workspace: Path) -> list[str]:
    """Pod-level `export TAU2_*/SAO_*/HF_*` lines, rebased onto a local workspace.

    The launcher decides the checkpoint cadence and retention through these, so
    they are replayed from the captured program rather than hardcoded here.
    """
    overridden = {
        "TAU2_PPO_ARTIFACT_ROOT": f"{workspace}/ppo-runs",
        "TAU2_AREAL_PACK": f"{workspace}/pack",
        "SAO_ARTIFACT_ROOT": f"{workspace}/sao",
        "HF_HUB_CACHE": f"{workspace}/hf",
        "TAU2_DATA_DIR": f"{workspace}/data",
        "TAU2_USER_ENV_FILE": f"{workspace}/user-gateway.env",
    }
    out: list[str] = []
    for line in pod_cmd.splitlines():
        if not line.startswith("export "):
            continue
        name = line[len("export ") :].split("=", 1)[0]
        if not name.startswith(("TAU2_", "SAO_", "HF_")):
            continue
        if name in overridden:
            continue
        out.append(line.replace("$D", str(workspace)))
    out += [f'export {k}="{v}"' for k, v in overridden.items()]
    return out


def replay_train_argv(
    tmp_path: Path,
    pod_cmd: str,
    *,
    warmup_arm: str,
    arm_name: str,
    warm_ready: bool,
) -> list[list[str]]:
    """Execute the pod program's arm `case` block and return captured train argv.

    `warm_ready=True` plants the shared-warmup artifacts so the warmup stage is
    skipped and the RL arm itself runs; `False` leaves them absent so a
    `warmup`-flavoured arm runs its own critic warmup.
    """
    workspace = tmp_path / "workspace"
    study_root = workspace / "ppo-runs" / "user-aware-ppo"
    study_root.mkdir(parents=True, exist_ok=True)
    if warm_ready:
        warm_root = study_root / warmup_arm
        (
            warm_root
            / "checkpoints"
            / "default"
            / "critic"
            / "epoch2epochstep3globalstep29"
        ).mkdir(parents=True, exist_ok=True)
        (warm_root / "user_memory_state.json").write_text("{}", encoding="utf-8")

    argv_dump = tmp_path / "train_argv.jsonl"
    argv_dump.write_text("", encoding="utf-8")
    printer = _argv_printer(tmp_path)

    # `--check-config` keeps scripts/tau2/run.sh out of the CUDA runtime setup and
    # the API-key load; it is stripped again before the golden comparison.
    model_ovrs_line = next(
        (ln for ln in pod_cmd.splitlines() if ln.startswith("MODEL_CLI_OVRS=(")),
        "MODEL_CLI_OVRS=()",
    )
    preamble = "\n".join(
        [
            "set -euo pipefail",
            f"REPO={shlex.quote(str(REPO_ROOT))}",
            f"D={shlex.quote(str(workspace))}",
            'STUDY_ROOT="$D/ppo-runs/user-aware-ppo"',
            f'RUN_ROOT="$STUDY_ROOT/{arm_name}"',
            'mkdir -p "$STUDY_ROOT"',
            "TRAIN_JUDGE_OVRS=()",
            "JUDGE_OVRS=()",
            model_ovrs_line,
            "EXTRA_CLI_OVRS=(--check-config)",
            # Stands in for the pod's GPU precheck result; some launchers derive
            # TAU2_TRAIN_GPUS from it in a pod-level export.
            "FREE_ARR=(0 1 2 3 4 5)",
            f"export AREAL_PYTHON={shlex.quote(str(printer))}",
            f"export ARGV_DUMP={shlex.quote(str(argv_dump))}",
            *_pod_exports(pod_cmd, workspace),
        ]
    )
    script = tmp_path / "replay.sh"
    script.write_text(
        f"{preamble}\n{_ppo_override_array(pod_cmd)}\n{_arm_case_block(pod_cmd)}",
        encoding="utf-8",
    )
    res = subprocess.run(
        ["bash", str(script)],
        env=dict(os.environ, ARGV_DUMP=str(argv_dump)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, (
        f"replay of {arm_name} failed:\n{res.stderr[-2000:]}\n{res.stdout[-2000:]}"
    )
    return [
        json.loads(line)
        for line in argv_dump.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _ppo_override_array(pod_cmd: str) -> str:
    """Extract the launcher's shared PPO override array definition verbatim.

    `--check-config` is appended so the warmup stage -- which does not splice
    `EXTRA_CLI_OVRS` -- also keeps `scripts/tau2/run.sh` out of the CUDA runtime
    setup. Judge overrides are resolved at pod runtime behind a reachability
    probe; the replay preamble defines those arrays as empty.
    """
    for name in ("PPO_TRAIN_OVRS", "PPO_4GPU_OVRS", "TRAIN_4GPU_OVRS"):
        start = pod_cmd.find(f"\n{name}=(")
        if start == -1:
            continue
        end = pod_cmd.find("\n)", start)
        assert end != -1, f"unterminated {name} array"
        body = [
            line
            for line in pod_cmd[start + 1 : end].splitlines()
            if "JUDGE_OVRS" not in line
        ]
        return "\n".join([*body, "  --check-config", ")"])
    raise AssertionError("no PPO override array found in POD_CMD")


def normalize(argv: list[str]) -> tuple[str, tuple[str, ...]]:
    """Reduce one train.py argv to (config basename, comparable override tuple)."""
    assert argv[0].endswith("train.py"), f"unexpected entrypoint {argv[0]}"
    assert argv[1] == "--config", f"unexpected argv shape {argv[:3]}"
    config = Path(argv[2]).name
    overrides = []
    for token in argv[3:]:
        if token == "--check-config":
            continue
        key = token.split("=", 1)[0]
        if key in _PATH_OVERRIDE_KEYS:
            overrides.append(f"{key}=<path>")
        else:
            overrides.append(token)
    return config, tuple(sorted(overrides))


# --------------------------------------------------------------------------- #
# Golden config-loading contract for scripts/train/submit_tau2_train.sh
# --------------------------------------------------------------------------- #

_MULTI = "config_multi_user_ppo.yaml"
_SINGLE = "config_user_aware_ppo.yaml"


# Overrides scripts/tau2/run_user_aware_ppo.sh contributes on every PPO arm.
# `<ckpt>` stands for the launcher's --checkpoint-every value.
def _runner_common(ckpt_every: int) -> list[str]:
    return [
        "train_task_packs=<path>",
        "samples_per_task_per_epoch=1",
        f"saver.freq_steps={ckpt_every}",
        f"recover.freq_steps={ckpt_every}",
        f"evaluator.freq_steps={ckpt_every}",
        "sglang.disable_radix_cache=false",
        "experiment_mode=formal",
        "evaluator.eval_before_train=false",
    ]


_PPO_DEFAULT_3GPU = [
    "offline_eval_only=true",
    "cluster.n_gpus_per_node=3",
    "rollout.backend=sglang:d1p1t1",
    "actor.backend=fsdp:d2p1t1",
]

_PPO_6GPU_POD_4GPU = [
    "offline_eval_only=true",
    "cluster.n_gpus_per_node=4",
    "rollout.backend=sglang:d1p1t1",
    "actor.backend=fsdp:d3p1t1",
]


def _domain_overrides(domain: str) -> list[str]:
    train_domains = (
        "domains=[retail]" if domain == "retail" else "domains=[airline,retail]"
    )
    return [train_domains, "eval_domains=[airline,retail]", "econfig.domain=mixed"]


def _ua_arm(
    domain: str,
    *,
    epochs: int,
    agg_mode: str,
    seq_min_tokens: int = 0,
    user_adv_norm: str = "false",
    ckpt_every: int = 20,
    warm: bool = True,
    ppo_gpu_ovrs: list[str] = _PPO_DEFAULT_3GPU,
) -> tuple[str, tuple[str, ...]]:
    overrides = [
        *_runner_common(ckpt_every),
        f"total_train_epochs={epochs}",
        *ppo_gpu_ovrs,
        *_domain_overrides(domain),
        "critic_user_memory=true",
        "critic_user_scenario=true",
        "user_memory_enabled=true",
        "num_critic_only_steps=0",
        "actor.adv_norm.mean_level=null",
        "actor.adv_norm.std_level=batch",
        f"actor.user_adv_norm={user_adv_norm}",
        f"user_loss_agg_mode={agg_mode}",
        f"user_seq_min_tokens={seq_min_tokens}",
        "user_turn_min_tokens=64",
        "user_ema_len_clip_min=0.5",
        "user_ema_len_clip_max=2.0",
        "user_grad_cosine_freq=10",
    ]
    if warm:
        overrides += ["critic.path=<path>", "user_memory_init_path=<path>"]
    return _MULTI, tuple(sorted(overrides))


def _warmup_arm(
    domain: str, *, ppo_gpu_ovrs: list[str] = _PPO_DEFAULT_3GPU
) -> tuple[str, tuple[str, ...]]:
    epochs = 6 if domain == "retail" else 2
    bias = "0.39" if domain == "retail" else "0.35"
    overrides = [
        *_runner_common(30),
        f"total_train_epochs={epochs}",
        *ppo_gpu_ovrs,
        *_domain_overrides(domain),
        "critic_user_memory=true",
        "critic_user_scenario=true",
        "user_memory_enabled=true",
        "num_critic_only_steps=30",
        "total_train_steps=30",
        f"critic_head_bias_init={bias}",
        "user_loss_agg_mode=none",
        "user_grad_cosine_freq=0",
    ]
    return _MULTI, tuple(sorted(overrides))


def _whiten_arm(
    domain: str,
    *,
    config: str,
    epochs: int,
    grad_cos: int,
    ppo_gpu_ovrs: list[str] = _PPO_DEFAULT_3GPU,
) -> tuple[str, tuple[str, ...]]:
    overrides = [
        *_runner_common(20),
        f"total_train_epochs={epochs}",
        *ppo_gpu_ovrs,
        *_domain_overrides(domain),
        "critic_user_memory=false",
        "critic_user_scenario=false",
        "user_memory_enabled=true",
        "actor.adv_norm.mean_level=batch",
        "actor.adv_norm.std_level=batch",
        "user_loss_agg_mode=none",
        f"user_grad_cosine_freq={grad_cos}",
    ]
    return config, tuple(sorted(overrides))


def _tau2_goldens() -> dict[tuple[str, str], tuple[str, tuple[str, ...]]]:
    goldens: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
    for domain, ppo_epochs in (("retail", 24), ("mixed", 8)):
        goldens[(domain, "warmup")] = _warmup_arm(domain)
        goldens[(domain, "uacritic_emalen")] = _ua_arm(
            domain, epochs=ppo_epochs, agg_mode="user_ema_len"
        )
        goldens[(domain, "uacritic_userseq128")] = _ua_arm(
            domain, epochs=ppo_epochs, agg_mode="user_seq", seq_min_tokens=128
        )
        goldens[(domain, "uacritic_bal")] = _ua_arm(
            domain, epochs=ppo_epochs, agg_mode="user_bal"
        )
        goldens[(domain, "uacritic_turn_mean")] = _ua_arm(
            domain, epochs=ppo_epochs, agg_mode="turn_mean"
        )
        goldens[(domain, "uacritic_turn_sqrt")] = _ua_arm(
            domain, epochs=ppo_epochs, agg_mode="turn_sqrt"
        )
        goldens[(domain, "uacritic_turn_sqrt_nowarm")] = _ua_arm(
            domain, epochs=ppo_epochs, agg_mode="turn_sqrt", warm=False
        )
        goldens[(domain, "base_1user_27b_whiten")] = _whiten_arm(
            domain, config=_SINGLE, epochs=ppo_epochs, grad_cos=0
        )
        goldens[(domain, "base_3user_whiten")] = _whiten_arm(
            domain, config=_MULTI, epochs=ppo_epochs, grad_cos=10
        )
    return goldens


TAU2_TRAIN_GOLDENS = _tau2_goldens()

# Arms whose dispatch flavour runs its own warmup instead of loading a shared one.
_SELF_WARMUP_ARMS = {"warmup"}


def _warmup_arm_name(domain: str) -> str:
    return (
        "warmup-uacritic-3user-retail-s30"
        if domain == "retail"
        else "mixed-warmup-uacritic-3user-s30"
    )


def resolve_tau2_argv(
    tmp_path: Path, domain: str, arm: str
) -> tuple[str, tuple[str, ...]]:
    """Capture + replay one `submit_tau2_train.sh` arm, returning its normalized argv."""
    pod_cmd = capture_pod_cmd(
        tmp_path,
        "scripts/train/submit_tau2_train.sh",
        "--domain",
        domain,
        "--arm",
        arm,
        "--node-tag",
        NODE_TAG,
        "--dry-run",
    )
    argvs = replay_train_argv(
        tmp_path,
        pod_cmd,
        warmup_arm=_warmup_arm_name(domain),
        arm_name=arm,
        warm_ready=arm not in _SELF_WARMUP_ARMS,
    )
    assert len(argvs) == 1, (
        f"{domain}/{arm}: expected one train.py invocation, got {len(argvs)}"
    )
    return normalize(argvs[0])


# --------------------------------------------------------------------------- #
# Tests: the golden pin
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("domain", "arm"),
    sorted(k for k in TAU2_TRAIN_GOLDENS if k[1] != "grpo_3user_groupmixed"),
)
def test_submit_tau2_train_config_loading_matches_golden(
    tmp_path: Path, domain: str, arm: str
):
    """Every PPO arm loads the pinned config file with the pinned override vector."""
    config, overrides = resolve_tau2_argv(tmp_path, domain, arm)
    exp_config, exp_overrides = TAU2_TRAIN_GOLDENS[(domain, arm)]
    assert config == exp_config, f"{domain}/{arm}: config file changed"
    assert overrides == exp_overrides, (
        f"{domain}/{arm} override drift\n"
        f"  unexpected: {sorted(set(overrides) - set(exp_overrides))}\n"
        f"  missing   : {sorted(set(exp_overrides) - set(overrides))}"
    )


@pytest.mark.parametrize("domain", ["retail", "mixed"])
@pytest.mark.parametrize(
    "arm_kind", ["grpo_3user_groupmixed", "gigpo_3user_groupmixed"]
)
def test_submit_tau2_train_grpo_and_gigpo_arm_config_loading(
    tmp_path: Path, domain: str, arm_kind: str
):
    """GRPO and GiGPO arms route through run_tau2_grpo.sh on 4 GPUs (ckpt_every=20)."""
    algo = "gigpo" if arm_kind.startswith("gigpo") else "grpo"
    pod_cmd = capture_pod_cmd(
        tmp_path,
        "scripts/train/submit_tau2_train.sh",
        "--domain",
        domain,
        "--arm",
        arm_kind,
        "--node-tag",
        NODE_TAG,
        "--dry-run",
    )
    argvs = replay_train_argv(
        tmp_path,
        pod_cmd,
        warmup_arm=_warmup_arm_name(domain),
        arm_name=f"{domain}-{algo}-3user-groupmixed",
        warm_ready=True,
    )
    assert len(argvs) == 1
    config, overrides = normalize(argvs[0])
    assert config == _MULTI
    assert f"algorithm={algo}" in overrides
    assert "critic=null" in overrides
    if algo == "gigpo":
        assert "actor.reward_norm=null" in overrides
        assert "+actor.reward_norm.mean_level=group" not in overrides
    else:
        assert "+actor.reward_norm.mean_level=group" in overrides
    expected_epochs = (
        "total_train_epochs=3" if domain == "retail" else "total_train_epochs=1"
    )
    assert expected_epochs in overrides
    assert "offline_eval_only=true" in overrides
    assert "cluster.n_gpus_per_node=3" in overrides
    assert "rollout.backend=sglang:d1p1t1" in overrides
    assert "actor.backend=fsdp:d2p1t1" in overrides
    assert "user_memory_enabled=true" in overrides
    assert "user_grad_cosine_freq=10" in overrides
    assert "saver.freq_steps=20" in overrides
    assert "recover.freq_steps=20" in overrides


def test_submit_tau2_train_6gpu_and_qwen3_8b_overrides(tmp_path: Path):
    """`--gpus 6` and `--actor-model qwen3-8b` emit the expected backends and TMS flags."""
    pod_cmd = capture_pod_cmd(
        tmp_path,
        "scripts/train/submit_tau2_train.sh",
        "--domain",
        "retail",
        "--gpus",
        "6",
        "--actor-model",
        "qwen3-8b",
        "--arm",
        "base_3user_whiten",
        "--node-tag",
        "0111",
        "--dry-run",
    )
    assert 'wait_for_gpfs_headroom "230"' in pod_cmd
    argvs = replay_train_argv(
        tmp_path,
        pod_cmd,
        warmup_arm="warmup-uacritic-3user-retail-s30-qwen3-8b",
        arm_name="retail-base-3user-whiten-qwen3-8b",
        warm_ready=True,
    )
    assert len(argvs) == 1
    config, overrides = normalize(argvs[0])
    assert config == _MULTI
    assert "cluster.n_gpus_per_node=4" in overrides
    assert "actor.backend=fsdp:d3p1t1" in overrides
    assert "enable_offload=true" in overrides
    assert "critic.offload=true" in overrides
    assert "actor.per_episode_microbatching=true" in overrides
    assert "critic.per_episode_microbatching=true" in overrides
    assert "saver.freq_steps=20" in overrides


def test_golden_pin_detects_a_dropped_override(tmp_path: Path):
    """Negative control: the comparison must fail when an override goes missing.

    Without this, a golden that silently stops being compared would still report
    success. The perturbation mirrors the real failure mode -- one override
    dropped from the vector the launcher emits.
    """
    config, overrides = resolve_tau2_argv(tmp_path, "mixed", "uacritic_emalen")
    exp_config, exp_overrides = TAU2_TRAIN_GOLDENS[("mixed", "uacritic_emalen")]
    assert (config, overrides) == (exp_config, exp_overrides)

    dropped = tuple(t for t in overrides if not t.startswith("user_loss_agg_mode="))
    assert dropped != exp_overrides, "dropping an override must break the comparison"

    retyped = tuple(
        "user_loss_agg_mode=user_bal" if t.startswith("user_loss_agg_mode=") else t
        for t in overrides
    )
    assert retyped != exp_overrides, "retyping an override must break the comparison"


def test_submit_tau2_train_checkpoint_every_flows_into_save_cadence(tmp_path: Path):
    """`--checkpoint-every` is the single knob behind saver/recover/evaluator freq."""
    pod_cmd = capture_pod_cmd(
        tmp_path,
        "scripts/train/submit_tau2_train.sh",
        "--domain",
        "retail",
        "--arm",
        "uacritic_userseq128",
        "--checkpoint-every",
        "10",
        "--node-tag",
        NODE_TAG,
        "--dry-run",
    )
    argvs = replay_train_argv(
        tmp_path,
        pod_cmd,
        warmup_arm=_warmup_arm_name("retail"),
        arm_name="retail-m1-uacritic-userseq128-w30mem",
        warm_ready=True,
    )
    _, overrides = normalize(argvs[0])
    for key in ("saver", "recover", "evaluator"):
        assert f"{key}.freq_steps=10" in overrides


# --------------------------------------------------------------------------- #
# The no-op overrides the unified entrypoint states explicitly
#
# `submit_tau2_train.sh` spells out four settings that the deleted legacy
# launchers left to the config file. Commit 2 proved, against those launchers
# while they still existed, that the unified override vector differs from the
# legacy one by exactly this set. The set is pinned against the merged Hydra
# defaults below so the argument keeps being checkable after the deletion.
# --------------------------------------------------------------------------- #

YAML_DEFAULT_NOOPS = frozenset(
    {
        "actor.adv_norm.mean_level=null",
        "actor.adv_norm.std_level=batch",
        "actor.user_adv_norm=false",
        "user_turn_min_tokens=64",
    }
)


def test_documented_yaml_default_noops_really_are_config_defaults():
    """The four 'no-op' overrides must equal the merged Hydra config defaults.

    If a config edit changes any of them, the legacy-equivalence argument
    recorded above stops holding and this fails instead of quietly passing.
    """
    omegaconf = pytest.importorskip("omegaconf")
    cfg_dir = REPO_ROOT / "examples/tau2"
    base = omegaconf.OmegaConf.load(cfg_dir / "config_user_aware_ppo.yaml")
    over = omegaconf.OmegaConf.load(cfg_dir / "config_multi_user_ppo.yaml")
    assert list(over["defaults"]) == ["config_user_aware_ppo", "_self_"], (
        "config_multi_user_ppo.yaml no longer inherits config_user_aware_ppo.yaml"
    )
    over.pop("defaults", None)
    merged = omegaconf.OmegaConf.merge(base, over)

    expected = {
        "actor.adv_norm.mean_level": None,
        "actor.adv_norm.std_level": "batch",
        "actor.user_adv_norm": False,
        "user_turn_min_tokens": 64,
    }
    for key, want in expected.items():
        got = omegaconf.OmegaConf.select(merged, key)
        assert got == want, f"{key}: config default is {got!r}, expected {want!r}"


# --------------------------------------------------------------------------- #
# Tests: the shared RJob/GPU/GPFS primitives
# --------------------------------------------------------------------------- #

PRIMITIVES = REPO_ROOT / "scripts/ailab/rjob_primitives.sh"

# Every launcher that builds a POD_CMD, with arguments that reach `rjob submit`.
ACTIVE_LAUNCHERS = [
    (
        "scripts/train/submit_tau2_train.sh",
        [
            "--domain",
            "mixed",
            "--arm",
            "uacritic_bal",
            "--node-tag",
            NODE_TAG,
            "--dry-run",
        ],
    ),
    (
        "scripts/colbench/submit_colbench_4gpu_rjob.sh",
        ["--arm", "3user_whiten", "--dry-run"],
    ),
    (
        "scripts/eval/submit_tau2_nb_eval.sh",
        ["--gpus", "2", "--node-tag", NODE_TAG, "--dry-run"],
    ),
    (
        "scripts/eval/submit_colbench_eval.sh",
        ["--gpus", "4", "--node-tag", NODE_TAG, "--dry-run"],
    ),
    ("scripts/colbench/submit_colbench_ckpt_eval_4gpu_rjob.sh", ["--dry-run"]),
    ("scripts/benchmark/eval/submit_eval_2gpu_rjob.sh", ["--dry-run"]),
    (
        "scripts/colbench/submit_colbench_vapo_4gpu_rjob.sh",
        ["--arm", "3user_ensemble", "--node-tag", "0111", "--dry-run"],
    ),
    (
        "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh",
        [
            "--domain",
            "retail",
            "--arm",
            "3user_ensemble",
            "--node-tag",
            "0111",
            "--dry-run",
        ],
    ),
]


@pytest.mark.parametrize(
    ("launcher", "args"),
    ACTIVE_LAUNCHERS,
    ids=[Path(p).stem for p, _ in ACTIVE_LAUNCHERS],
)
def test_launcher_pod_program_is_valid_and_hardened(
    tmp_path: Path, launcher: str, args: list[str]
):
    """Each launcher emits a parseable pod program with the hardened primitives.

    Before the extraction only the tau2 launchers carried the numeric guard on
    the `nvidia-smi` parse and the repo-first `lib.sh` resolution; the ColBench
    and eval launchers silently ran whatever `$D/bin` happened to hold and would
    accept an `nvidia-smi` error line as a GPU index.
    """
    pod_cmd = capture_pod_cmd(tmp_path, launcher, *args)

    syntax = subprocess.run(
        ["bash", "-n"],
        input=pod_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, (
        f"{launcher} pod program is not valid bash:\n{syntax.stderr}"
    )

    assert "source $REPO/scripts/ailab/lib.sh" in pod_cmd
    assert "elif [[ -f $D/bin/lib.sh ]]; then" in pod_cmd
    # Both the non-privileged and the privileged parse need the guard; counting
    # stops a half-fix from passing.
    assert pod_cmd.count("$1 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/") == 2, (
        "numeric nvidia-smi guard missing from one of the two selection paths"
    )
    # Non-privileged by default: Volcano's device plugin does the isolation.
    assert 'if [[ "0" == "0" ]]; then' in pod_cmd
    # Both claim namespaces are scanned by every caller, under one lock.
    assert "/dev/shm/eval-gpu-claim-* /dev/shm/colbench-gpu-claim-*" in pod_cmd
    assert "POD_CLAIM_LOCK=/dev/shm/.areal-gpu-claim.lock" in pod_cmd
    assert "POD_CLAIM_STALE_SEC=900" in pod_cmd
    assert 'if (( age > POD_CLAIM_STALE_SEC )); then rm -f "$cf" || true; fi' in pod_cmd


def _emit_gpu_select(
    tmp_path: Path,
    num_gpus: int,
    namespace: str,
    privileged: str,
    smi: Path,
    **overrides: str,
) -> str:
    """Render `rjob_emit_gpu_select` with a stand-in nvidia-smi and no back-off."""
    env_assignments = " ".join(
        f"{k}={shlex.quote(v)}"
        for k, v in {
            "RJOB_GPU_RETRIES": "2",
            "RJOB_GPU_RETRY_SLEEP": "0",
            "RJOB_NVIDIA_SMI": str(smi),
            "RJOB_CLAIM_LOCK": str(tmp_path / "claim.lock"),
            **overrides,
        }.items()
    )
    res = subprocess.run(
        [
            "bash",
            "-c",
            f"source {shlex.quote(str(PRIMITIVES))}\n"
            f"{env_assignments} rjob_emit_gpu_select {num_gpus} {namespace} {privileged}",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    return res.stdout


def _run_gpu_select(
    tmp_path: Path, snippet: str, *, claim_file: str | None = None
) -> subprocess.CompletedProcess:
    prelude = "set -euo pipefail\n"
    if claim_file is not None:
        prelude += f"CLAIM_FILE={shlex.quote(claim_file)}\n"
    script = tmp_path / "gpu_select.sh"
    script.write_text(
        f'{prelude}{snippet}\nprintf "SELECTED=%s\\n" "${{FREE_ARR[*]}}"\n',
        encoding="utf-8",
    )
    return subprocess.run(
        ["bash", str(script)], capture_output=True, text=True, check=False
    )


def _fake_smi(tmp_path: Path, name: str, body: str) -> Path:
    return _write_exec(tmp_path / "smi" / name, body)


SMI_FAILED = (
    "#!/usr/bin/env bash\n"
    "echo \"NVIDIA-SMI has failed because it couldn't communicate with the "
    'NVIDIA driver." >&2\nexit 9\n'
)

# index, uuid, memory.used, memory.total -- GPU 3 is busy, the rest are idle.
SMI_EIGHT_CARDS = """#!/usr/bin/env bash
cat <<'ROWS'
0, GPU-aaa, 12, 143771
1, GPU-bbb, 7, 143771
2, GPU-ccc, 0, 143771
3, GPU-ddd, 90000, 143771
4, GPU-eee, 3, 143771
5, GPU-fff, 1, 143771
6, GPU-ggg, 4, 143771
7, GPU-hhh, 2, 143771
ROWS
"""


def test_gpu_select_rejects_an_nvidia_smi_error_instead_of_parsing_it(tmp_path: Path):
    """An nvidia-smi failure must abort, never become a GPU index.

    This is the bug the duplicated copies carried: without the numeric guard the
    error sentence itself passes the `< 2048 MiB` test and is handed to the
    trainer as a device id.
    """
    smi = _fake_smi(tmp_path, "nvidia-smi-failed", SMI_FAILED)
    res = _run_gpu_select(tmp_path, _emit_gpu_select(tmp_path, 2, "eval", "0", smi))
    assert res.returncode != 0, "a failing nvidia-smi must not yield a GPU selection"
    assert "SELECTED=" not in res.stdout
    # "found 0 ()" is the parsed candidate list: empty, not the error sentence.
    assert "ERROR: Need 2 clean Volcano-assigned GPU(s)" in res.stderr
    assert "found 0 ()" in res.stderr


@pytest.mark.parametrize("num_gpus", [2, 4, 6])
def test_gpu_select_picks_exactly_num_gpus_skipping_busy_cards(
    tmp_path: Path, num_gpus: int
):
    """Selection returns exactly N idle indices and never the busy card."""
    smi = _fake_smi(tmp_path, "nvidia-smi-8", SMI_EIGHT_CARDS)
    res = _run_gpu_select(
        tmp_path, _emit_gpu_select(tmp_path, num_gpus, "eval", "0", smi)
    )
    assert res.returncode == 0, f"{res.stderr}\n{res.stdout}"
    selected = res.stdout.rsplit("SELECTED=", 1)[1].split()
    assert selected == ["0", "1", "2", "4", "5", "6", "7"][:num_gpus]
    assert "3" not in selected, "the 90 GiB-resident card must be skipped"


def test_gpu_select_privileged_claim_is_symmetric_across_namespaces(tmp_path: Path):
    """A ColBench job must honour an eval job's claim, and the reverse.

    The per-launcher copies scanned asymmetrically: the eval/tau2 launchers read
    both claim lists while the ColBench ones read only their own, so a ColBench
    pod could hand out a card an eval pod had already taken.
    """
    smi = _fake_smi(tmp_path, "nvidia-smi-8", SMI_EIGHT_CARDS)
    claim_dir = tmp_path / "claims"
    claim_dir.mkdir()
    globs = f"{claim_dir}/eval-gpu-claim-* {claim_dir}/colbench-gpu-claim-*"

    def select(namespace: str, num_gpus: int) -> subprocess.CompletedProcess:
        snippet = _emit_gpu_select(
            tmp_path,
            num_gpus,
            namespace,
            "1",
            smi,
            RJOB_CLAIM_NAMESPACES="eval colbench",
        )
        # Point the emitted globs at the test's own claim directory.
        snippet = snippet.replace(
            "POD_CLAIM_GLOBS='/dev/shm/eval-gpu-claim-* /dev/shm/colbench-gpu-claim-*'",
            f"POD_CLAIM_GLOBS='{globs}'",
        )
        return _run_gpu_select(
            tmp_path, snippet, claim_file=str(claim_dir / f"{namespace}-gpu-claim-self")
        )

    # An eval pod holds 0,1,2 -> a ColBench pod must take the remaining idle cards.
    (claim_dir / "eval-gpu-claim-other").write_text("0\n1\n2\n", encoding="utf-8")
    res = select("colbench", 4)
    assert res.returncode == 0, res.stderr
    assert res.stdout.rsplit("SELECTED=", 1)[1].split() == ["4", "5", "6", "7"]
    (claim_dir / "eval-gpu-claim-other").unlink()

    # A ColBench pod holds 4..7 -> only 0,1,2 are idle, so a 4-GPU eval pod fails.
    (claim_dir / "colbench-gpu-claim-other").write_text(
        "4\n5\n6\n7\n", encoding="utf-8"
    )
    res = select("eval", 4)
    assert res.returncode != 0
    assert "Could not claim 4 clean GPU(s)" in res.stderr
    (claim_dir / "colbench-gpu-claim-other").unlink()


def test_gpu_select_privileged_reaps_a_stale_claim(tmp_path: Path):
    """A claim left behind by a dead pod must not block the next one forever."""
    smi = _fake_smi(tmp_path, "nvidia-smi-8", SMI_EIGHT_CARDS)
    claim_dir = tmp_path / "claims"
    claim_dir.mkdir()
    stale = claim_dir / "eval-gpu-claim-dead-pod"
    stale.write_text("0\n1\n2\n4\n5\n6\n7\n", encoding="utf-8")
    os.utime(stale, (0, 0))  # epoch 0 -> far older than RJOB_CLAIM_STALE_SEC

    snippet = _emit_gpu_select(tmp_path, 4, "eval", "1", smi).replace(
        "POD_CLAIM_GLOBS='/dev/shm/eval-gpu-claim-* /dev/shm/colbench-gpu-claim-*'",
        f"POD_CLAIM_GLOBS='{claim_dir}/eval-gpu-claim-* {claim_dir}/colbench-gpu-claim-*'",
    )
    res = _run_gpu_select(
        tmp_path, snippet, claim_file=str(claim_dir / "eval-gpu-claim-self")
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.rsplit("SELECTED=", 1)[1].split() == ["0", "1", "2", "4"]
    assert not stale.exists(), "stale claim should have been reaped"


def test_gpu_select_privileged_requires_a_claim_file(tmp_path: Path):
    """Privileged mode without a CLAIM_FILE must fail loudly, not claim nothing."""
    smi = _fake_smi(tmp_path, "nvidia-smi-8", SMI_EIGHT_CARDS)
    res = _run_gpu_select(tmp_path, _emit_gpu_select(tmp_path, 2, "eval", "1", smi))
    assert res.returncode != 0
    assert "CLAIM_FILE" in res.stderr


def test_pod_prologue_options_are_additive():
    """The optional gateway / user-key / serve-local-users blocks are opt-in."""

    def emit(*opts: str) -> str:
        res = subprocess.run(
            [
                "bash",
                "-c",
                f"source {shlex.quote(str(PRIMITIVES))}\n"
                f"rjob_emit_pod_prologue {' '.join(opts)}",
            ],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        )
        return res.stdout

    bare = emit()
    assert "SGLANG_GATEWAY_PY" not in bare
    assert "SERVE_LOCAL_USERS_SH" not in bare
    assert "TAU2_LOCAL_USER_API_KEY" not in bare
    assert bare.rstrip().endswith("cd $REPO")

    assert "SGLANG_GATEWAY_PY" in emit("--gateway")
    assert "TAU2_LOCAL_USER_API_KEY" not in emit("--gateway")

    with_key = emit("--local-user-key")
    assert "SGLANG_API_KEY_FILE" in with_key, "--local-user-key implies --gateway"
    assert "TAU2_LOCAL_USER_API_KEY" in with_key

    with_users = emit("--serve-local-users")
    assert (
        'SERVE_LOCAL_USERS_SH="$REPO/scripts/ailab/serve-local-users.sh"' in with_users
    )
    assert 'bash "$D/bin/serve-local-users.sh"' not in with_users

    bad = subprocess.run(
        [
            "bash",
            "-c",
            f"source {shlex.quote(str(PRIMITIVES))}\nrjob_emit_pod_prologue --nope",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert bad.returncode == 2


# --------------------------------------------------------------------------- #
# Tests: the selection segment actually runs under `set -u`
#
# `bash -n` only parses; it cannot see an unbound variable. Every launcher reads
# the selection's outputs (`FREE_ARR`, `FREE_CSV`) right after the emitter, so a
# stale name there is a crash on the real pod that nothing else here catches.
# --------------------------------------------------------------------------- #

# The segment runs from the emitter's first line through the launcher's own GPU
# role assignment and the `Selected ...`/`Running standalone ...` echo that ends
# it. Everything after that line needs GPFS, model weights or the network.
_SEGMENT_START = "POD_GPU_COUNT="
_SEGMENT_END_PREFIXES = ('echo "=== Selected', 'echo "=== Running standalone')

# Idle indices SMI_EIGHT_CARDS reports, in the order the emitter picks them.
_IDLE_CARDS = ["0", "1", "2", "4", "5", "6", "7"]


def _gpu_selection_segment(pod_cmd: str, smi: Path) -> tuple[str, int]:
    """Cut the executable GPU-selection segment out of a captured pod program.

    Returns the segment with the driver swapped for `smi` and the back-off
    removed, plus the `POD_GPU_COUNT` the launcher asked for.
    """
    lines = pod_cmd.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith(_SEGMENT_START)]
    assert len(starts) == 1, f"expected one {_SEGMENT_START} line, got {len(starts)}"
    start = starts[0]
    end = next(
        (
            i
            for i, ln in enumerate(lines[start:], start)
            if ln.startswith(_SEGMENT_END_PREFIXES)
        ),
        None,
    )
    assert end is not None, "no GPU role-assignment echo found after the selection"

    num_gpus = int(lines[start].split("=", 1)[1])
    body = []
    for ln in lines[start : end + 1]:
        if ln.startswith("POD_NVIDIA_SMI="):
            body.append(f"POD_NVIDIA_SMI={shlex.quote(str(smi))}")
        elif ln.startswith("POD_GPU_RETRY_SLEEP="):
            body.append("POD_GPU_RETRY_SLEEP=0")
        else:
            body.append(ln)
    return "\n".join(body), num_gpus


@pytest.mark.parametrize(
    ("launcher", "args"),
    ACTIVE_LAUNCHERS,
    ids=[Path(p).stem for p, _ in ACTIVE_LAUNCHERS],
)
def test_launcher_gpu_selection_segment_executes_under_set_u(
    tmp_path: Path, launcher: str, args: list[str]
):
    """Run each launcher's real selection segment against a fake driver.

    `scripts/benchmark/eval/submit_eval_2gpu_rjob.sh` read `$FREE_GPUS_CSV`
    after the extraction renamed it to `FREE_CSV`, which aborts the pod on its
    first echo under `set -u`. A parse-only check passes that program.
    """
    pod_cmd = capture_pod_cmd(tmp_path, launcher, *args)
    assert "FREE_GPUS_CSV" not in pod_cmd, (
        f"{launcher} still reads FREE_GPUS_CSV; the emitter sets FREE_CSV"
    )

    smi = _fake_smi(tmp_path, "nvidia-smi-8", SMI_EIGHT_CARDS)
    segment, num_gpus = _gpu_selection_segment(pod_cmd, smi)
    script = tmp_path / "gpu_segment.sh"
    script.write_text(
        f'set -euo pipefail\n{segment}\nprintf "SELECTED=[%s]\\n" "${{FREE_ARR[*]}}"\n',
        encoding="utf-8",
    )
    res = subprocess.run(
        ["bash", str(script)], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, (
        f"{launcher} GPU selection segment aborted (exit {res.returncode}):\n"
        f"{res.stderr[-2000:]}\n{res.stdout[-2000:]}"
    )

    selected = res.stdout.rsplit("SELECTED=[", 1)[1].split("]", 1)[0].split()
    assert selected == _IDLE_CARDS[:num_gpus], (
        f"{launcher} selected {selected}, expected the first {num_gpus} idle cards"
    )

    summary = [
        ln
        for ln in res.stdout.splitlines()
        if ln.startswith(("=== Selected", "=== Running standalone"))
    ]
    assert summary, f"{launcher} never printed its GPU role-assignment summary"
    # Every role must have been filled from FREE_ARR, not left blank.
    assert any(card in summary[-1] for card in selected), (
        f"{launcher} summary names no selected GPU: {summary[-1]!r}"
    )


def test_tau2_vapo_contract_argv_replay_and_seed_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Verify standalone τ² VAPO config stack, contract guards, Stage-A/Stage-B
    argv replay, and Retail schedule seed isolation without requiring GPU/tau2 install."""
    import copy
    import sys
    import types

    from datasets import Dataset
    from pydantic import BaseModel

    from examples.tau2 import contracts

    assert contracts.rollouts_per_prompt("vapo") == 1
    assert contracts.keep_rollout_group("vapo", [1.0]) is True

    # Scoped minimal tau2 package stub when external tau2 wheel is absent on CPU host:
    if "tau2" not in sys.modules:
        tau2_mod = types.ModuleType("tau2")
        reg_mod = types.ModuleType("tau2.registry")
        reg_mod.registry = types.SimpleNamespace(get_task_splits_loader=lambda d: None)
        ut_mod = types.ModuleType("tau2.utils")
        llm_mod = types.ModuleType("tau2.utils.llm_utils")
        llm_mod._parse_ft_model_name = lambda m: m
        llm_mod.get_response_cost = lambda r: 0.0
        dm_mod = types.ModuleType("tau2.data_model")
        msg_mod = types.ModuleType("tau2.data_model.message")
        sim_mod = types.ModuleType("tau2.data_model.simulation")
        tsk_mod = types.ModuleType("tau2.data_model.tasks")

        class _StubModel(BaseModel):
            pass

        msg_mod.Message = _StubModel
        sim_mod.RewardInfo = _StubModel
        sim_mod.TerminationReason = types.SimpleNamespace(
            INFRASTRUCTURE_ERROR=types.SimpleNamespace(value="infrastructure_error")
        )
        tsk_mod.Task = _StubModel
        met_mod = types.ModuleType("tau2.metrics")
        am_mod = types.ModuleType("tau2.metrics.agent_metrics")
        am_mod.is_successful = lambda r: bool(r)
        am_mod.pass_hat_k = lambda *a, **kw: 0.0
        tau2_mod.utils = types.SimpleNamespace(llm_utils=llm_mod)
        for mname, mod in (
            ("tau2", tau2_mod),
            ("tau2.registry", reg_mod),
            ("tau2.utils", ut_mod),
            ("tau2.utils.llm_utils", llm_mod),
            ("tau2.data_model", dm_mod),
            ("tau2.data_model.message", msg_mod),
            ("tau2.data_model.simulation", sim_mod),
            ("tau2.data_model.tasks", tsk_mod),
            ("tau2.metrics", met_mod),
            ("tau2.metrics.agent_metrics", am_mod),
        ):
            monkeypatch.setitem(sys.modules, mname, mod)
    if "loguru" not in sys.modules:
        loguru_mod = types.ModuleType("loguru")
        loguru_mod.logger = types.SimpleNamespace(
            remove=lambda *a, **kw: None,
            add=lambda *a, **kw: None,
            info=lambda *a, **kw: None,
            warning=lambda *a, **kw: None,
            error=lambda *a, **kw: None,
        )
        monkeypatch.setitem(sys.modules, "loguru", loguru_mod)

    from examples.tau2 import ppo_data, task_pack, train
    from examples.tau2.utils import Tau2PPOConfig

    from areal.api.cli_args import load_expr_config

    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path / "tau2-vapo"))
    monkeypatch.setenv("TAU2_TRIAL_NAME", "retail-vapo-3user-w30")
    monkeypatch.delenv("TAU2_ACTOR_PATH", raising=False)
    monkeypatch.delenv("TAU2_CRITIC_PATH", raising=False)

    cfg, _ = load_expr_config(
        [
            "--config",
            str(REPO_ROOT / "examples/tau2/config_tau2_vapo.yaml"),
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
    assert cfg.algorithm == "vapo"
    assert (
        cfg.actor.gae_lambda == "areal.trainer.ppo.lambda_fn.vapo_length_adaptive_gae"
    )
    assert dict(cfg.actor.gae_lambda_kwargs) == {"alpha": 0.05}
    assert cfg.actor.critic_gae_lambda == 1.0
    assert (cfg.actor.eps_clip, cfg.actor.eps_clip_higher) == (0.2, 0.28)
    assert (cfg.actor.adv_norm.mean_level, cfg.actor.adv_norm.std_level) == (
        "batch",
        "batch",
    )

    # Negative guards: verify checks actually fail when VAPO/GRPO invariants are broken.
    for bad_ovrs, err_pat in (
        (
            [
                "algorithm=grpo",
                "critic=null",
                "actor.critic_gae_lambda=null",
                "critic_user_scenario=true",
            ],
            "requires PPO or VAPO",
        ),
        (["actor.user_adv_norm=true"], "requires PPO"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            load_expr_config(
                [
                    "--config",
                    str(REPO_ROOT / "examples/tau2/config_tau2_vapo.yaml"),
                    *bad_ovrs,
                ],
                Tau2PPOConfig,
            )

    for bad_recipe_ovrs in (
        # Stage-B formal critic_user_memory without warmup user_memory_init_path must fail:
        ["critic_user_memory=true", "num_critic_only_steps=0"],
        # Disallowed trajectory-level loss_agg_mode on VAPO must fail:
        ["user_loss_agg_mode=user_seq", "num_critic_only_steps=0"],
        # Any loss_agg_mode during Stage-A warmup must fail:
        ["user_loss_agg_mode=batch_turn_sqrt", "num_critic_only_steps=30"],
    ):
        bad_cfg, _ = load_expr_config(
            [
                "--config",
                str(REPO_ROOT / "examples/tau2/config_tau2_vapo.yaml"),
                "domains=[retail]",
                "eval_domains=[airline,retail]",
                "econfig.domain=mixed",
                "offline_eval_only=true",
                *bad_recipe_ovrs,
            ],
            Tau2PPOConfig,
        )
        with pytest.raises(ValueError, match="VAPO requires"):
            train.validate_tau2_recipe(bad_cfg)

    # Positive check: approved 3-component VAPO (both memory and memory+scenario + uncentered std + batch_turn_sqrt64):
    for scen_str, exp_scen in (("false", False), ("true", True)):
        ours_cfg, _ = load_expr_config(
            [
                "--config",
                str(REPO_ROOT / "examples/tau2/config_tau2_vapo.yaml"),
                "domains=[retail]",
                "eval_domains=[airline,retail]",
                "econfig.domain=mixed",
                "offline_eval_only=true",
                "critic_user_memory=true",
                f"critic_user_scenario={scen_str}",
                f"user_memory_init_path={tmp_path / 'user_memory_state.json'}",
                "+actor.center_advantages=false",
                "user_loss_agg_mode=batch_turn_sqrt",
                "user_turn_min_tokens=64",
            ],
            Tau2PPOConfig,
        )
        assert train.validate_tau2_recipe(ours_cfg) == ("retail",)
        assert ours_cfg.critic_user_memory is True
        assert ours_cfg.critic_user_scenario is exp_scen
        assert ours_cfg.actor.center_advantages is False
        assert ours_cfg.user_loss_agg_mode == "batch_turn_sqrt"
        assert ours_cfg.user_turn_min_tokens == 64

    broken = copy.deepcopy(cfg)
    broken.actor.eps_clip_higher = 0.2
    with pytest.raises(ValueError, match="VAPO requires"):
        train.validate_tau2_recipe(broken)

    # Seed alignment check (Stage B seed=42 matches multi-user PPO seed=42; Stage A seed=10042 differs):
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
            str(REPO_ROOT / "examples/tau2/config_multi_user_ppo.yaml"),
            "domains=[retail]",
            "eval_domains=[airline,retail]",
            "econfig.domain=mixed",
        ],
        Tau2PPOConfig,
    )
    ppo_cfg.train_task_packs = [str(fake_pack)]
    cfg.train_task_packs = [str(fake_pack)]
    warm_cfg = copy.deepcopy(cfg)
    warm_cfg.seed = 10042

    ids_ppo = [
        r["source_id"]
        for r in ppo_data.build_ppo_train_dataset(
            ppo_cfg,
            {"domain": ("retail",), "provenance": {}, "variant": "fixed", "seed": 42},
        )
    ]
    ids_vapo_b = [
        r["source_id"]
        for r in ppo_data.build_ppo_train_dataset(
            cfg,
            {"domain": ("retail",), "provenance": {}, "variant": "fixed", "seed": 42},
        )
    ]
    ids_vapo_a = [
        r["source_id"]
        for r in ppo_data.build_ppo_train_dataset(
            warm_cfg,
            {
                "domain": ("retail",),
                "provenance": {},
                "variant": "fixed",
                "seed": 10042,
            },
        )
    ]
    assert ids_vapo_b == ids_ppo
    assert ids_vapo_a != ids_vapo_b

    # Replay Stage-A and Stage-B argv emitted by `run_tau2_vapo.sh`:
    printer = _argv_printer(tmp_path)
    argv_dump = tmp_path / "vapo_argv.jsonl"
    art_root = tmp_path / "ppo-runs"
    fake_warm_critic = (
        art_root
        / "user-aware-ppo"
        / "warmup-vapo-3user-retail-s30"
        / "checkpoints/root/tau2-multi-user-ppo/w/critic/epoch5epochstep4globalstep29"
    )
    fake_warm_critic.mkdir(parents=True)

    for preset in ("warmup_3user", "3user_ensemble"):
        subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "scripts/tau2/run_tau2_vapo.sh"),
                preset,
                "retail",
                "formal",
                "--check-config",
            ],
            cwd=REPO_ROOT,
            env={
                **os.environ,
                "AREAL_PYTHON": str(printer),
                "ARGV_DUMP": str(argv_dump),
                "TAU2_PPO_ARTIFACT_ROOT": str(art_root),
                "TAU2_AREAL_PACK": str(fake_pack),
            },
            check=True,
        )

    calls = [
        json.loads(ln) for ln in argv_dump.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == 2
    stage_a_argv, stage_b_argv = calls
    assert "seed=10042" in stage_a_argv
    assert "total_train_epochs=6" in stage_a_argv
    assert "total_train_steps=30" in stage_a_argv
    assert "num_critic_only_steps=30" in stage_a_argv
    assert "critic_head_bias_init=0.39" in stage_a_argv
    assert "domains=[retail]" in stage_a_argv

    assert "seed=42" in stage_b_argv
    assert "total_train_epochs=24" in stage_b_argv
    assert "num_critic_only_steps=0" in stage_b_argv
    assert f"critic.path={fake_warm_critic}" in stage_b_argv
    assert "saver.freq_steps=20" in stage_b_argv

    # Qwen3-8B τ² VAPO contract, full load_expr_config check, and 6-GPU RJob dry-run:
    argv_dump_8b = tmp_path / "vapo_argv_8b.jsonl"
    fake_warm_critic_8b = (
        art_root
        / "user-aware-ppo"
        / "warmup-vapo-3user-retail-s30-qwen3-8b"
        / "checkpoints/root/tau2-multi-user-ppo/w/critic/epoch5epochstep4globalstep29"
    )
    fake_warm_critic_8b.mkdir(parents=True)
    for preset in ("warmup_3user", "3user_ensemble"):
        subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "scripts/tau2/run_tau2_vapo.sh"),
                preset,
                "retail",
                "formal",
                "--actor-model",
                "qwen3-8b",
                "--check-config",
            ],
            cwd=REPO_ROOT,
            env={
                **os.environ,
                "AREAL_PYTHON": str(printer),
                "ARGV_DUMP": str(argv_dump_8b),
                "TAU2_PPO_ARTIFACT_ROOT": str(art_root),
                "TAU2_AREAL_PACK": str(fake_pack),
            },
            check=True,
        )
    calls_8b = [
        json.loads(ln) for ln in argv_dump_8b.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls_8b) == 2
    stage_a_8b, stage_b_8b = calls_8b
    assert "trial_name=warmup-vapo-3user-retail-s30-qwen3-8b" in stage_a_8b
    assert "trial_name=retail-vapo-3user-w30-qwen3-8b" in stage_b_8b
    assert "enable_offload=true" in stage_b_8b
    assert "critic.offload=true" in stage_b_8b
    assert "actor.per_episode_microbatching=true" in stage_a_8b
    assert "critic.per_episode_microbatching=true" in stage_a_8b
    assert "actor.per_episode_microbatching=true" in stage_b_8b
    assert "critic.per_episode_microbatching=true" in stage_b_8b
    assert f"critic.path={fake_warm_critic_8b}" in stage_b_8b

    monkeypatch.setenv("TAU2_ACTOR_PATH", train.PINNED_TAU2_ACTOR_MODEL_8B)
    monkeypatch.setenv("TAU2_TRIAL_NAME", "retail-vapo-3user-w30-qwen3-8b")
    monkeypatch.setenv("TAU2_RUN_ROOT", str(tmp_path / "run-8b"))
    resolved_8b, _ = load_expr_config(
        [x for x in stage_b_8b[1:] if x != "--check-config"],
        Tau2PPOConfig,
    )
    assert resolved_8b.actor.path == train.PINNED_TAU2_ACTOR_MODEL_8B
    assert resolved_8b.enable_offload is True
    assert resolved_8b.critic.offload is True
    assert resolved_8b.actor.per_episode_microbatching is True
    assert resolved_8b.critic.per_episode_microbatching is True
    assert resolved_8b.actor.scheduling_spec[0].env_vars == {}
    assert train.validate_tau2_recipe(resolved_8b) == ("retail",)

    bad_8b = copy.deepcopy(resolved_8b)
    bad_8b.actor.path = "Qwen/Qwen3-8B@wrong-revision"
    with pytest.raises(ValueError, match="Qwen3-8B"):
        train.validate_tau2_recipe(bad_8b)

    pod_8b = capture_pod_cmd(
        tmp_path,
        "scripts/tau2/submit_tau2_vapo_6gpu_rjob.sh",
        "--domain",
        "retail",
        "--actor-model",
        "qwen3-8b",
        "--node-tag",
        "0111",
        "--priority",
        "2",
        "--dry-run",
    )
    assert 'export TAU2_ACTOR_MODEL="qwen3-8b"' in pod_8b
    assert 'wait_for_gpfs_headroom "230"' in pod_8b
    assert '--best-metric "retail"' in pod_8b
    assert 'WARMUP_ROOT="$STUDY_ROOT/warmup-vapo-3user-retail-s30-qwen3-8b"' in pod_8b
    assert 'RUN_ROOT="$STUDY_ROOT/retail-vapo-3user-w30-qwen3-8b"' in pod_8b
    subprocess.run(["bash", "-n"], input=pod_8b, text=True, check=True)

    # Also verify τ² GiGPO config contract & concat observation UUID-stripping on CPU:
    gigpo_cfg, _ = load_expr_config(
        [
            "--config",
            str(REPO_ROOT / "examples/tau2/config_multi_user_ppo.yaml"),
            "algorithm=gigpo",
            "critic=null",
            "domains=[retail]",
            "eval_domains=[airline,retail]",
            "econfig.domain=mixed",
            "econfig.user_sampling=group_mixed",
            "user_loss_agg_mode=none",
            "critic_user_memory=false",
            "critic_user_scenario=false",
            "train_batch_episodes=128",
            "train_dataset.batch_size=16",
            "gconfig.n_samples=8",
            "rollout.max_concurrent_rollouts=32",
            "rollout.queue_size=64",
            "offline_eval_only=true",
            "cluster.n_gpus_per_node=3",
            "rollout.backend=sglang:d1p1t1",
            "actor.backend=fsdp:d2p1t1",
            "actor.kl_ctl=0.0",
            "actor.eps_clip=0.2",
            "actor.eps_clip_higher=0.28",
            "actor.adv_norm=null",
            "actor.critic_gae_lambda=null",
            "actor.reward_norm=null",
            "actor.per_episode_microbatching=true",
        ],
        Tau2PPOConfig,
    )
    assert gigpo_cfg.actor.gigpo is True
    assert gigpo_cfg.critic is None
    assert gigpo_cfg.actor.reward_norm is None
    assert train.validate_tau2_recipe(gigpo_cfg) == ("retail",)

    # Negative guard: GiGPO must reject non-null reward_norm!
    bad_gigpo = copy.deepcopy(gigpo_cfg)
    bad_gigpo.actor.gigpo = False
    with pytest.raises(ValueError, match="GiGPO requires"):
        train.validate_tau2_recipe(bad_gigpo)

    # Verify InteractionWithTokenLogpReward canonical observation stripping & cross-user clustering:
    import torch

    from examples.colbench.gigpo import token_advantages

    from areal.api.io_struct import ModelResponse
    from areal.experimental.openai.types import (
        AgentWorkflowResult,
        InteractionWithTokenLogpReward,
    )
    from areal.utils.data import concat_padded_tensors

    def _mk_leaf(
        u_msg: str, uuid_s: str, tool_out: str, rew: float, tkey: str = "retail:t1"
    ):
        t0 = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": u_msg},
        ]
        n0 = InteractionWithTokenLogpReward(
            messages=t0,
            chat_template_type="concat",
            output_message_list=[
                {"role": "assistant", "content": "", "tool_calls": [{"id": uuid_s}]}
            ],
            model_response=ModelResponse(
                input_tokens=[1, 2],
                output_tokens=[10, 11],
                output_logprobs=[-0.1, -0.2],
                output_versions=[0, 0],
            ),
        )
        t1 = [
            *t0,
            *n0.output_message_list,
            {"role": "tool", "tool_call_id": uuid_s, "content": tool_out},
        ]
        n1 = InteractionWithTokenLogpReward(
            messages=t1,
            parent=n0,
            chat_template_type="concat",
            output_message_list=[{"role": "assistant", "content": "Done"}],
            model_response=ModelResponse(
                input_tokens=[1, 2, 10, 11, 20],
                output_tokens=[30, 31],
                output_logprobs=[-0.1, -0.1],
                output_versions=[0, 0],
            ),
            reward=rew,
        )
        n1.apply_episode_result(
            AgentWorkflowResult(
                reward=rew,
                terminated=True,
                truncated=False,
                bootstrap_mask=False,
                stop_reason="stop",
                metadata={"gigpo": True, "gigpo_task_key": tkey},
            ),
            episode_id=1,
        )
        return n1.to_tensor_dict()

    grp = concat_padded_tensors(
        [
            _mk_leaf("UserA hello", "call_1", '{"uid":"u42"}', 1.0),
            _mk_leaf("UserB hi", "call_2", '{"uid":"u42"}', 1.0),
            _mk_leaf("UserA hello", "call_3", '{"uid":"u42"}', 0.0),
            _mk_leaf("UserB hi", "call_4", '{"uid":"u42"}', 0.0),
        ]
    )
    adv, gstats = token_advantages(
        grp["rewards"], grp["gigpo_observations"], grp["turn_ids"], grp["loss_mask"]
    )
    assert gstats["gigpo/first_nonzero"] == 4.0
    assert gstats["gigpo/later_cross_nonzero"] == 4.0
    assert torch.all(adv[~grp["loss_mask"].bool()] == 0.0)
    assert torch.all(adv[0][grp["loss_mask"][0].bool()] > 0.0)
    assert torch.all(adv[2][grp["loss_mask"][2].bool()] < 0.0)

    bad_grp = concat_padded_tensors(
        [
            _mk_leaf("UserA hello", "call_1", '{"uid":"u42"}', 1.0, "retail:t1"),
            _mk_leaf("UserA hello", "call_2", '{"uid":"u42"}', 0.0, "retail:t2"),
        ]
    )
    with pytest.raises(ValueError, match="different τ² tasks"):
        token_advantages(
            bad_grp["rewards"],
            bad_grp["gigpo_observations"],
            bad_grp["turn_ids"],
            bad_grp["loss_mask"],
        )


def test_fsdp_forward_backward_batch_releases_logits_before_backward():
    """`forward_backward_batch` must drop Python refs to `outputs`/`logits` before `backward()`.

    Holding `outputs` and `logits` (`[32768, 151936]` = ~10 GiB on Qwen3-8B) as frame
    locals pins the previous microbatch's full-vocab logits buffer throughout 36-layer
    backward recomputation and into the next microbatch's forward pass (`~20 GiB` overlap).
    """
    import weakref
    from types import SimpleNamespace

    import torch

    from areal.engine.fsdp_engine import FSDPEngine
    from areal.utils.data import MicroBatchList

    observed_in_backward: list[tuple[bool, bool]] = []
    weak_refs: dict[str, weakref.ReferenceType] = {}

    class _NoSaveLossFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(weight)
            ctx.logits_shape = logits.shape
            ctx.logits_dtype = logits.dtype
            return (logits.detach().sum() + 1.0) * weight.sum()

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (weight,) = ctx.saved_tensors
            outputs_dead = weak_refs["outputs"]() is None
            logits_dead = weak_refs["logits"]() is None
            observed_in_backward.append((outputs_dead, logits_dead))
            return (
                torch.zeros(ctx.logits_shape, dtype=ctx.logits_dtype),
                torch.ones_like(weight) * grad_out,
            )

    class _DummyOutput:
        def __init__(self, logits: torch.Tensor):
            self.logits = logits

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

        def forward(self, **inputs):
            seq_len = inputs["input_ids"].shape[-1]
            logits = self.weight.sum() * torch.ones(
                (1, seq_len, 8), dtype=torch.float32
            )
            out = _DummyOutput(logits)
            weak_refs["outputs"] = weakref.ref(out)
            weak_refs["logits"] = weakref.ref(logits)
            return out

    dummy_model = _DummyModel()
    fake_engine = SimpleNamespace(
        model=dummy_model,
        enable_tree_training=False,
        _scalar_value_artifact=False,
        device=torch.device("cpu"),
        parallel_helper=SimpleNamespace(sp_size=1),
        get_version=lambda: 0,
    )
    fake_engine._prepare_mb_inputs = FSDPEngine._prepare_mb_inputs.__get__(
        fake_engine, FSDPEngine
    )
    fake_engine._extract_model_forward_output = (
        FSDPEngine._extract_model_forward_output.__get__(fake_engine, FSDPEngine)
    )
    fake_engine.model_config = SimpleNamespace(model_type="qwen3")
    fake_engine.config = SimpleNamespace(is_critic=False, use_lora=False)

    mbs = [
        {"input_ids": torch.ones((1, 6), dtype=torch.long)},
        {"input_ids": torch.ones((1, 8), dtype=torch.long)},
    ]
    mb_list = MicroBatchList(
        data=mbs[0],
        mb_spec=SimpleNamespace(),
        mbs=mbs,
        group_lens=[6, 8],
        padded_mbs=mbs,
        padding_lengths=[0, 0],
        padded_to_lengths=[6, 8],
    )

    def _process_output(logits: torch.Tensor, _ctx_dict: dict) -> torch.Tensor:
        return _NoSaveLossFn.apply(logits, dummy_model.weight)

    FSDPEngine.forward_backward_batch(
        fake_engine, mb_list, _process_output, forward_only=False
    )
    assert observed_in_backward == [(True, True), (True, True)]
