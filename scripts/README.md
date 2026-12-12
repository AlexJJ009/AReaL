# `scripts/` Directory Map

Scripts are organized around composable **Primitives** (train, eval, prune/archive) and
benchmark-specific engines:

| Directory                 | Role                                                                                                                                               | Start Here                                   |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| `scripts/eval/`           | **Canonical evaluation entrypoints** (1/2/3/4/8 GPUs, selectable Judge) + τ² pruner                                                                | [scripts/eval/README.md](eval/README.md)     |
| `scripts/train/`          | **Canonical training orchestrators** (aligned pure-train → Seen-3 eval → prune `best+latest` → Unseen eval)                                        | [scripts/train/README.md](train/README.md)   |
| `scripts/colbench/`       | ColBench-Backend engines (`run_colbench_ppo.sh`, `serve_colbench_users_1gpu.sh`, `eval_colbench_arm_ckpts_4gpu.py`, `eval_colbench_arm_unseen.py`) | Called by `scripts/train/` & `scripts/eval/` |
| `scripts/tau2/`           | τ²-bench engines (`run.sh`, `run_user_aware_ppo.sh`, `run_tau2_grpo.sh`, `evaluate.py`)                                                            | Called by `scripts/train/` & `scripts/eval/` |
| `scripts/benchmark/eval/` | Core Python evaluators (`eval_unseen_crossfamily.py`, `eval_colbench_backend.py`, `eval_unified_matrix.py`)                                        | Called by `scripts/eval/`                    |
| `scripts/ailab/`          | Cluster workspace environment, GPFS/Google Drive checkpoint staging & upload daemon (`checkpoint_stage_sweeper.sh`, `ppo_gdrive_stage_daemon.sh`)  | Infra & storage                              |
