# SPDX-License-Identifier: Apache-2.0
"""Explicit policy server ports without starting a model or a network client."""

import json
import sys
from dataclasses import asdict
from unittest.mock import Mock

import pytest
import yaml

from scripts.tau2 import checkpoint_eval as runner
from tests.test_tau2_evaluate import tau2_evaluate
from tests.test_tau2_ppo import _config


def test_policy_port_flags_must_be_supplied_together(tmp_path):
    """An incomplete explicit server port pair fails before loading a config."""
    argv = [
        "--config",
        "unused",
        "--model-path",
        "unused",
        "--output-root",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit):
        tau2_evaluate.parse_args([*argv, "--policy-port", "21000"])
    args = tau2_evaluate.parse_args(
        [*argv, "--policy-port", "21000", "--policy-nccl-port", "21001"]
    )
    assert args.policy_port == 21000 and args.policy_nccl_port == 21001


def test_policy_server_fixed_ports_cleanup_on_initialization_failure(monkeypatch):
    """An evaluator-owned policy is stopped even if controller startup raises."""
    process = Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(tau2_evaluate.SGLangBackend, "launch_server", launch)
    monkeypatch.setattr(tau2_evaluate, "wait_http", Mock())
    with pytest.raises(RuntimeError, match="controller failed"):
        with tau2_evaluate.policy_server(
            {"model_path": "local"}, port=21000, nccl_port=21001, timeout=10
        ) as infos:
            assert infos[0].port == 21000
            raise RuntimeError("controller failed")
    kwargs = launch.call_args.args[0]
    assert kwargs["port"] == 21000 and kwargs["nccl_port"] == 21001
    process.terminate.assert_called_once()
    process.wait.assert_called()


def test_exact_runner_overrides_load_synthetic_config_without_source_write(
    monkeypatch, tmp_path
):
    """Exercise real Hydra only on newly constructed test config, never a real run."""
    config = _config(monkeypatch, tmp_path / "template")
    run_dir = tmp_path / config.trial_name
    config_path = run_dir / "logs/root/tau2-ppo" / config.trial_name / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(asdict(config)))
    original = config_path.read_bytes()
    runtime = tmp_path / "runtime.json"
    runtime.write_text(
        json.dumps(
            {
                key: str(tmp_path / key)
                for key in (
                    "hf_hub_cache",
                    "sao_artifact_root",
                    "tau2_data_dir",
                    "ark_plan_env_file",
                )
            }
            | {"python": sys.executable}
        )
    )
    args = runner.parse_args([str(run_dir), "--runtime", str(runtime), "--steps", "0"])
    job = runner.build_plan(args)["jobs"][0]
    command = job["command"]
    start = command.index(str(runner.REPO / "scripts/tau2/evaluate.py")) + 1
    eval_args = tau2_evaluate.parse_args(command[start:] + ["--check-config"])
    loaded, _ = tau2_evaluate.load_eval_config(eval_args)
    assert config_path.read_bytes() == original
    assert loaded.cluster.fileroot == str(
        run_dir / "offline-checkpoint-eval/step-000/attempt-001"
    )
    assert loaded.stats_logger.fileroot == loaded.cluster.fileroot
    assert loaded.eval_episode_timeout_seconds == 900
    assert loaded.evaluation_rollout.max_concurrent_rollouts == 1
    assert loaded.econfig.user_llm == "qwen35-4b-user"
    assert (
        loaded.econfig.user_llm_args["extra_body"]["chat_template_kwargs"][
            "enable_thinking"
        ]
        is False
    )
    assert loaded.econfig.nl_judge_llm == "deepseek-v4-1-flash-261017"


def test_policy_url_and_explicit_ports_are_mutually_exclusive(tmp_path):
    """Attaching to a running server and launching one are different modes."""
    argv = [
        "--config",
        "unused",
        "--model-path",
        "unused",
        "--output-root",
        str(tmp_path),
    ]
    args = tau2_evaluate.parse_args([*argv, "--policy-url", "http://127.0.0.1:30001"])
    assert args.policy_url == "http://127.0.0.1:30001"
    assert args.policy_port is None
    with pytest.raises(SystemExit):
        tau2_evaluate.parse_args(
            [
                *argv,
                "--policy-url",
                "http://127.0.0.1:30001",
                "--policy-port",
                "21000",
                "--policy-nccl-port",
                "21001",
            ]
        )


def _attach_model_info(monkeypatch, served: str):
    """Stub the health wait and /get_model_info of an already-running server."""
    import urllib.request

    monkeypatch.setattr(tau2_evaluate, "wait_http", Mock())
    response = Mock()
    response.read.return_value = json.dumps({"model_path": served}).encode()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(urllib.request, "build_opener", Mock(return_value=opener))
    return opener


def test_attached_policy_server_is_used_and_never_terminated(monkeypatch, tmp_path):
    """A server we did not start is addressed as-is and left running."""
    model = tmp_path / "Qwen3-4B"
    model.mkdir()
    _attach_model_info(monkeypatch, str(model))
    launch = Mock()
    monkeypatch.setattr(tau2_evaluate.SGLangBackend, "launch_server", launch)

    with tau2_evaluate.policy_server(
        {"model_path": str(model)},
        port=None,
        nccl_port=None,
        timeout=10,
        attach_url="http://127.0.0.1:30001",
        model_path=str(model),
    ) as infos:
        assert [(i.host, i.port, i.process) for i in infos] == [
            ("127.0.0.1", 30001, None)
        ]
    launch.assert_not_called()


def test_attached_policy_server_serving_other_weights_is_refused(monkeypatch, tmp_path):
    """A mislabelled evaluation is the failure attaching must not produce."""
    asked = tmp_path / "Qwen3-4B"
    asked.mkdir()
    serving = tmp_path / "Qwen3.8-27B"
    serving.mkdir()
    _attach_model_info(monkeypatch, str(serving))

    with pytest.raises(ValueError, match="mislabel"):
        with tau2_evaluate.policy_server(
            {"model_path": str(asked)},
            port=None,
            nccl_port=None,
            timeout=10,
            attach_url="http://127.0.0.1:30001",
            model_path=str(asked),
        ):
            pass


@pytest.mark.parametrize("url", ["127.0.0.1:30001", "http://127.0.0.1", "ftp://h:1"])
def test_malformed_policy_url_is_rejected_before_any_request(monkeypatch, url):
    """A URL without a scheme, host and port cannot address a server."""
    monkeypatch.setattr(tau2_evaluate, "wait_http", Mock())
    with pytest.raises(ValueError, match="scheme://host:port"):
        with tau2_evaluate.policy_server(
            {}, port=None, nccl_port=None, timeout=10, attach_url=url, model_path="m"
        ):
            pass


def test_wait_http_tolerates_a_server_it_does_not_own(monkeypatch):
    """Polling an unowned server must not dereference a missing process."""
    opener = Mock()
    response = Mock()
    response.status = 200
    response.read.return_value = b"{}"
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    opener.open.return_value = response
    monkeypatch.setattr(
        runner.urllib.request, "build_opener", Mock(return_value=opener)
    )

    runner.wait_http("http://127.0.0.1:30001/health", None, timeout=5)
