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
    stop_after_warmup: bool = False,
) -> list[list[str]]:
    """Execute the pod program's arm `case` block and return captured train argv.

    `warm_ready=True` plants the shared-warmup artifacts so the warmup stage is
    skipped and the RL arm itself runs; `False` leaves them absent so a
    `warmup`-flavoured arm runs its own critic warmup.

    `stop_after_warmup=True` tolerates the non-zero exit a launcher without a
    warmup-only mode takes when it looks for the critic checkpoint the stubbed
    trainer never wrote; the warmup argv is still captured.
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
    if not stop_after_warmup:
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
    for name in ("PPO_4GPU_OVRS", "TRAIN_4GPU_OVRS"):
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


_PPO_4GPU = [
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
) -> tuple[str, tuple[str, ...]]:
    overrides = [
        *_runner_common(ckpt_every),
        f"total_train_epochs={epochs}",
        *_PPO_4GPU,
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


def _warmup_arm(domain: str) -> tuple[str, tuple[str, ...]]:
    epochs = 6 if domain == "retail" else 2
    bias = "0.39" if domain == "retail" else "0.35"
    overrides = [
        *_runner_common(30),
        f"total_train_epochs={epochs}",
        *_PPO_4GPU,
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
    domain: str, *, config: str, epochs: int, grad_cos: int
) -> tuple[str, tuple[str, ...]]:
    overrides = [
        *_runner_common(20),
        f"total_train_epochs={epochs}",
        *_PPO_4GPU,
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
def test_submit_tau2_train_grpo_arm_config_loading(tmp_path: Path, domain: str):
    """The GRPO arm routes through run_tau2_grpo.sh with its own epoch budget."""
    pod_cmd = capture_pod_cmd(
        tmp_path,
        "scripts/train/submit_tau2_train.sh",
        "--domain",
        domain,
        "--arm",
        "grpo_3user_groupmixed",
        "--node-tag",
        NODE_TAG,
        "--dry-run",
    )
    argvs = replay_train_argv(
        tmp_path,
        pod_cmd,
        warmup_arm=_warmup_arm_name(domain),
        arm_name=f"{domain}-grpo-3user-groupmixed",
        warm_ready=True,
    )
    assert len(argvs) == 1
    config, overrides = normalize(argvs[0])
    # run_tau2_grpo.sh's 3user-groupmixed preset reuses the multi-user recipe and
    # switches the algorithm through an override rather than a separate file.
    assert config == _MULTI
    assert "algorithm=grpo" in overrides
    assert "critic=null" in overrides
    expected_epochs = (
        "total_train_epochs=3" if domain == "retail" else "total_train_epochs=1"
    )
    assert expected_epochs in overrides
    assert "offline_eval_only=true" in overrides
    assert "cluster.n_gpus_per_node=4" in overrides
    assert "user_memory_enabled=true" in overrides
    assert "user_grad_cosine_freq=10" in overrides
    assert "saver.freq_steps=20" in overrides
    assert "recover.freq_steps=20" in overrides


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
# Tests: equivalence against the legacy entrypoints they replace
#
# These comparisons are only meaningful while the legacy scripts exist. They are
# the evidence for deleting `scripts/tau2/submit_mixed_6gpu_rjob.sh`,
# `scripts/tau2/submit_uacritic_6gpu_0111_rjob.sh` and
# `scripts/tau2/run_uacritic_user_seq_suite.sh`; the golden pin above is what
# survives the deletion.
# --------------------------------------------------------------------------- #

LEGACY_MIXED = REPO_ROOT / "scripts/tau2/submit_mixed_6gpu_rjob.sh"
LEGACY_SUITE = REPO_ROOT / "scripts/tau2/run_uacritic_user_seq_suite.sh"

legacy_mixed_present = pytest.mark.skipif(
    not LEGACY_MIXED.is_file(), reason="legacy mixed launcher already deleted"
)
legacy_suite_present = pytest.mark.skipif(
    not LEGACY_SUITE.is_file(), reason="legacy retail arm suite already deleted"
)

# Overrides the unified entrypoint states explicitly which the legacy launchers
# left to the config file. Verified equal to the merged YAML defaults of
# examples/tau2/config_multi_user_ppo.yaml (<- config_user_aware_ppo.yaml).
YAML_DEFAULT_NOOPS = frozenset(
    {
        "actor.adv_norm.mean_level=null",
        "actor.adv_norm.std_level=batch",
        "actor.user_adv_norm=false",
        "user_turn_min_tokens=64",
    }
)


@legacy_mixed_present
@pytest.mark.parametrize(
    ("legacy_arm_kind", "unified_arm"),
    [
        ("uacritic_emalen", "uacritic_emalen"),
        ("uacritic_userseq128", "uacritic_userseq128"),
        ("uacritic_bal", "uacritic_bal"),
        ("base_1user_27b_whiten", "base_1user_27b_whiten"),
        ("base_3user_whiten", "base_3user_whiten"),
    ],
)
def test_unified_mixed_arm_matches_legacy_submit_mixed(
    tmp_path: Path, legacy_arm_kind: str, unified_arm: str
):
    """`--domain mixed` reproduces submit_mixed_6gpu_rjob.sh arm for arm."""
    legacy_pod = capture_pod_cmd(
        tmp_path / "legacy",
        "scripts/tau2/submit_mixed_6gpu_rjob.sh",
        "--dry-run",
        ARM_KIND=legacy_arm_kind,
        NODE_TAG=NODE_TAG,
    )
    legacy_argvs = replay_train_argv(
        tmp_path / "legacy",
        legacy_pod,
        warmup_arm="mixed-warmup-uacritic-3user-s30",
        arm_name=legacy_arm_kind,
        warm_ready=True,
    )
    legacy_config, legacy_overrides = normalize(legacy_argvs[0])

    unified_config, unified_overrides = resolve_tau2_argv(
        tmp_path / "unified", "mixed", unified_arm
    )

    assert unified_config == legacy_config

    # The legacy launcher saved every 10 steps; the unified default is 20 and is
    # reachable with --checkpoint-every. Compare cadence-free, then pin cadence
    # separately in test_submit_tau2_train_checkpoint_every_flows_into_save_cadence.
    def _drop_cadence(tokens: tuple[str, ...]) -> set[str]:
        return {
            t
            for t in tokens
            if not t.startswith(
                ("saver.freq_steps=", "recover.freq_steps=", "evaluator.freq_steps=")
            )
        }

    legacy_set = _drop_cadence(legacy_overrides)
    unified_set = _drop_cadence(unified_overrides)
    assert unified_set - legacy_set <= YAML_DEFAULT_NOOPS, (
        f"{unified_arm}: unified adds overrides beyond the documented YAML-default "
        f"no-ops: {sorted(unified_set - legacy_set - YAML_DEFAULT_NOOPS)}"
    )
    assert legacy_set - unified_set == set(), (
        f"{unified_arm}: unified drops legacy overrides: "
        f"{sorted(legacy_set - unified_set)}"
    )


@legacy_mixed_present
def test_unified_mixed_warmup_matches_legacy_submit_mixed(tmp_path: Path):
    """The shared dual-domain critic warmup is identical on both entrypoints."""
    legacy_pod = capture_pod_cmd(
        tmp_path / "legacy",
        "scripts/tau2/submit_mixed_6gpu_rjob.sh",
        "--dry-run",
        ARM_KIND="uacritic_emalen",
        NODE_TAG=NODE_TAG,
    )
    legacy_argvs = replay_train_argv(
        tmp_path / "legacy",
        legacy_pod,
        warmup_arm="mixed-warmup-uacritic-3user-s30",
        arm_name="mixed-warmup-uacritic-3user-s30",
        warm_ready=False,
        stop_after_warmup=True,
    )
    assert len(legacy_argvs) == 1, "expected exactly the warmup invocation"
    legacy_config, legacy_overrides = normalize(legacy_argvs[0])
    unified_config, unified_overrides = resolve_tau2_argv(
        tmp_path / "unified", "mixed", "warmup"
    )
    assert (unified_config, unified_overrides) == (legacy_config, legacy_overrides)


@legacy_suite_present
@pytest.mark.parametrize(
    ("suite_stage", "unified_arm"),
    [
        ("warmup", "warmup"),
        ("user_seq", "uacritic_userseq128"),
        ("bal", "uacritic_bal"),
        ("user_ema_len", "uacritic_emalen"),
        ("turn_mean", "uacritic_turn_mean"),
        ("turn_sqrt", "uacritic_turn_sqrt"),
    ],
)
def test_unified_retail_arm_matches_legacy_arm_suite(
    tmp_path: Path, suite_stage: str, unified_arm: str
):
    """`--domain retail --checkpoint-every 10` reproduces the legacy arm suite.

    The suite is what `scripts/tau2/submit_uacritic_6gpu_0111_rjob.sh` invoked
    (lines 168/181/195), so pinning the suite pins that launcher too.
    """
    workspace = tmp_path / "suite"
    workspace.mkdir(parents=True, exist_ok=True)
    warm_root = workspace / "ppo-runs/user-aware-ppo/warmup-uacritic-3user-retail-s30"
    (
        warm_root
        / "checkpoints"
        / "default"
        / "critic"
        / "epoch2epochstep3globalstep29"
    ).mkdir(parents=True, exist_ok=True)
    (warm_root / "user_memory_state.json").write_text("{}", encoding="utf-8")
    argv_dump = workspace / "train_argv.jsonl"
    argv_dump.write_text("", encoding="utf-8")
    printer = _argv_printer(workspace)

    suite_env = dict(
        os.environ,
        AREAL_PYTHON=str(printer),
        ARGV_DUMP=str(argv_dump),
        TAU2_PPO_ARTIFACT_ROOT=str(workspace / "ppo-runs"),
        TAU2_AREAL_PACK=str(workspace / "pack"),
        SAO_ARTIFACT_ROOT=str(workspace / "sao"),
        HF_HUB_CACHE=str(workspace / "hf"),
        TAU2_DATA_DIR=str(workspace / "data"),
        TAU2_USER_ENV_FILE=str(workspace / "user-gateway.env"),
        # submit_uacritic_6gpu_0111_rjob.sh TRAIN_COMMON_ENV (lines 118-130)
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TAU2_TRAIN_GPUS="2,3,4,5",
        TAU2_CHECKPOINT_KEEP="2",
        TAU2_CHECKPOINT_KEEP_MODE="latest",
        TAU2_ROLLOUT_DISABLE_RADIX_CACHE="false",
        WARMUP_STEPS="30",
    )
    res = subprocess.run(
        [
            "bash",
            str(LEGACY_SUITE),
            suite_stage,
            "formal",
            # submit_uacritic_6gpu_0111_rjob.sh TRAIN_4GPU_OVRS (lines 131-136)
            "offline_eval_only=true",
            "cluster.n_gpus_per_node=4",
            "rollout.backend=sglang:d1p1t1",
            "actor.backend=fsdp:d3p1t1",
            "--check-config",
        ],
        env=suite_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"suite {suite_stage} failed:\n{res.stderr[-2000:]}"
    legacy_lines = [
        line
        for line in argv_dump.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(legacy_lines) == 1
    legacy_config, legacy_overrides = normalize(json.loads(legacy_lines[0]))

    pod_cmd = capture_pod_cmd(
        tmp_path / "unified",
        "scripts/train/submit_tau2_train.sh",
        "--domain",
        "retail",
        "--arm",
        unified_arm,
        "--checkpoint-every",
        "10",
        "--node-tag",
        NODE_TAG,
        "--dry-run",
    )
    unified_argvs = replay_train_argv(
        tmp_path / "unified",
        pod_cmd,
        warmup_arm="warmup-uacritic-3user-retail-s30",
        arm_name=unified_arm,
        warm_ready=unified_arm != "warmup",
    )
    unified_config, unified_overrides = normalize(unified_argvs[0])

    assert unified_config == legacy_config
    extra = set(unified_overrides) - set(legacy_overrides)
    missing = set(legacy_overrides) - set(unified_overrides)
    assert extra <= YAML_DEFAULT_NOOPS, (
        f"{suite_stage} -> {unified_arm}: unexpected overrides {sorted(extra - YAML_DEFAULT_NOOPS)}"
    )
    assert missing == set(), (
        f"{suite_stage} -> {unified_arm}: dropped overrides {sorted(missing)}"
    )


def test_documented_yaml_default_noops_really_are_config_defaults():
    """The four 'no-op' overrides must equal the merged Hydra config defaults.

    If a config edit changes any of them, the legacy-equivalence argument above
    stops holding and this fails instead of quietly passing.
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
