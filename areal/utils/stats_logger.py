# SPDX-License-Identifier: Apache-2.0

import getpass
import os
import time
from dataclasses import asdict

import swanlab
import torch.distributed as dist
import trackio
import wandb
from tensorboardX import SummaryWriter

from areal.api import FinetuneSpec
from areal.api.cli_args import BaseExperimentConfig, StatsLoggerConfig
from areal.utils import logging
from areal.utils.printing import tabulate_stats
from areal.version import version_info

logger = logging.getLogger("StatsLogger", "system")


class StatsLogger:
    def __init__(self, config: BaseExperimentConfig, ft_spec: FinetuneSpec):
        if isinstance(config, StatsLoggerConfig):
            raise ValueError(
                "Passing config.stats_logger as the config is deprecated. "
                "Please pass the full config instead."
            )
        self.exp_config = config
        self.config = config.stats_logger
        self.ft_spec = ft_spec
        self.init()

        self._last_commit_step = -1

    def init(self):
        if dist.is_initialized() and dist.get_rank() != 0:
            return

        if self.config.wandb.wandb_base_url:
            os.environ["WANDB_BASE_URL"] = self.config.wandb.wandb_base_url
        if self.config.wandb.wandb_api_key:
            os.environ["WANDB_API_KEY"] = self.config.wandb.wandb_api_key

        self.start_time = time.perf_counter()
        # wandb init, connect to remote wandb host
        if self.config.wandb.mode != "disabled":
            wandb.login()

        suffix = self.config.wandb.id_suffix
        if suffix == "timestamp":
            suffix = time.strftime("%Y_%m_%d_%H_%M_%S")

        exp_config_dict = asdict(self.exp_config)
        exp_config_dict["version_info"] = {
            "commit_id": version_info.commit,
            "branch": version_info.branch,
            "is_dirty": version_info.is_dirty,
            "version": version_info.full_version_with_dirty_description,
        }

        wandb.init(
            mode=self.config.wandb.mode,
            entity=self.config.wandb.entity,
            project=self.config.wandb.project or self.config.experiment_name,
            name=self.config.wandb.name or self.config.trial_name,
            job_type=self.config.wandb.job_type,
            group=self.config.wandb.group
            or f"{self.config.experiment_name}_{self.config.trial_name}",
            notes=self.config.wandb.notes,
            tags=self.config.wandb.tags,
            config=exp_config_dict,  # save all experiment config to wandb
            dir=self.get_log_path(self.config),
            force=True,
            id=f"{self.config.experiment_name}_{self.config.trial_name}_{suffix}",
            resume="allow",
        )

        swanlab_config = self.config.swanlab
        if swanlab_config.mode != "disabled":
            if swanlab_config.api_key:
                swanlab.login(swanlab_config.api_key)
            else:
                swanlab.login()

        # Skipped when disabled, and tracked by a flag like trackio below, so a
        # sink that is recording nothing cannot fail a training run.
        #
        # What was observed (2026-11-22, self-check ablation): with
        # `mode: disabled` a PPO run logged two training steps through
        # `log_metrics` fine, then died in `AsyncEvalPPOTrainer._log_eval_result`
        # with `AssertionError: Run directory does not exist when accessing
        # media directory`, raised from `swanlab.log` -> run.log -> exp._add ->
        # SwanLabKey(..., run_store.media_dir). The evaluation itself had already
        # finished and its metrics were printed; only the upload call failed.
        #
        # The mechanism is NOT established. A standalone probe of
        # `swanlab.init(mode="disabled")` + `swanlab.log` of new keys, including
        # after deleting the logdir, did not reproduce it. The most parsimonious
        # reading of that run is that another process removed the run root while
        # it was live -- the assertion names exactly that -- but it is not
        # proven, so this is a guard against a sink we do not want called at all
        # rather than a fix for a diagnosed bug. `mode: disabled` is both the
        # dataclass default and what examples/tau2/config_grpo.yaml sets, so
        # there is no config-side way to avoid the call.
        self._swanlab_enabled = swanlab_config.mode != "disabled"
        if self._swanlab_enabled:
            swanlab.init(
                project=swanlab_config.project or self.config.experiment_name,
                experiment_name=swanlab_config.name
                or self.config.trial_name + "_train",
                # NOTE: change from swanlab_config.config to log all experiment config, to be tested
                config=exp_config_dict,
                logdir=self.get_log_path(self.config),
                mode=swanlab_config.mode,
            )

        # trackio init
        self._trackio_enabled = False
        trackio_config = self.config.trackio
        if trackio_config.mode != "disabled":
            trackio.init(
                project=trackio_config.project or self.config.experiment_name,
                name=trackio_config.name or self.config.trial_name,
                config=exp_config_dict,
                space_id=trackio_config.space_id,
            )
            self._trackio_enabled = True

        # tensorboard logging
        self.summary_writer = None
        if self.config.tensorboard.path is not None:
            self.summary_writer = SummaryWriter(log_dir=self.config.tensorboard.path)

    def state_dict(self):
        return {
            "last_commit_step": self._last_commit_step,
        }

    def load_state_dict(self, state_dict):
        self._last_commit_step = state_dict["last_commit_step"]

    def close(self):
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        logger.info(
            f"Training completes! Total time elapsed {time.monotonic() - self.start_time:.2f}."
        )
        wandb.finish()
        if getattr(self, "_swanlab_enabled", False):
            swanlab.finish()
        if getattr(self, "_trackio_enabled", False):
            trackio.finish()
        if self.summary_writer is not None:
            self.summary_writer.close()

    def commit(self, epoch: int, step: int, global_step: int, data: dict | list[dict]):
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        logger.info(
            f"Epoch {epoch + 1}/{self.ft_spec.total_train_epochs} "
            f"Step {step + 1}/{self.ft_spec.steps_per_epoch} "
            f"Train step {global_step + 1}/{self.ft_spec.total_train_steps} done."
        )
        self.log_metrics(data, step=global_step + 1, step_metric="train/global_step")

    def log_metrics(
        self, data: dict | list[dict], *, step: int, step_metric: str
    ) -> None:
        """Log an event without declaring a training update completed.

        Upload order remains monotonic while each metric uses its semantic step
        (e.g. the evaluated checkpoint), which may lag behind training.
        Call from the trainer thread, including for background evaluation results.
        """
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        if isinstance(data, dict):
            data = [data]
        # A resumed online run may already contain events newer than the last
        # recovery checkpoint. Do not send those events at rejected old steps.
        run_step = getattr(getattr(wandb, "run", None), "step", 0)
        log_step = max(
            self._last_commit_step + 1, run_step if isinstance(run_step, int) else 0
        )
        axes = getattr(self, "_metric_axes", {})
        for i, item in enumerate(data):
            # Filter out counter keys for scalar variables
            item = {k: v for k, v in item.items() if not k.endswith("__count")}
            log_item = {k: v for k, v in item.items() if v is not None}

            logger.info(f"Stats ({i + 1}/{len(data)}):")
            self.print_stats(item)
            for key in log_item:
                if key != step_metric and axes.get(key) != step_metric:
                    wandb.define_metric(key, step_metric=step_metric)
                    axes[key] = step_metric
            wandb.log({**log_item, step_metric: step}, step=log_step + i)
            if getattr(self, "_swanlab_enabled", False):
                swanlab.log(log_item, step=log_step + i)
            if getattr(self, "_trackio_enabled", False):
                trackio.log(log_item, step=log_step + i)
            if self.summary_writer is not None:
                for key, val in log_item.items():
                    self.summary_writer.add_scalar(f"{key}", val, step)
        self._metric_axes = axes
        self._last_commit_step = log_step + len(data) - 1

    def print_stats(self, stats: dict[str, float]):
        logger.info("\n" + tabulate_stats(stats))

    @staticmethod
    def get_log_path(
        config: StatsLoggerConfig | None = None,
        experiment_name: str | None = None,
        trial_name: str | None = None,
        fileroot: str | None = None,
    ) -> str:
        if config is not None:
            experiment_name = config.experiment_name
            trial_name = config.trial_name
            fileroot = config.fileroot
        if not fileroot or not experiment_name or not trial_name:
            raise ValueError(
                "fileroot, experiment_name, and trial_name must be provided."
            )
        path = f"{fileroot}/logs/{getpass.getuser()}/{experiment_name}/{trial_name}"
        os.makedirs(path, exist_ok=True)
        return path
