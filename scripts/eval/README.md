# Unified Evaluation Primitives (`scripts/eval/`)

All offline evaluation across τ²-bench, AgentNoiseBench, and ColBench-Backend is
consolidated into **two canonical entrypoints** plus one τ² checkpoint-pruning
primitive. Underlying Python engines under `scripts/benchmark/eval/` and
`scripts/colbench/` remain intact for backward compatibility with running jobs and
supervisors.

## Canonical Entrypoints

| Script                                         | Benchmarks                                           | Supported GPUs          | Judge Options                                                                             |
| ---------------------------------------------- | ---------------------------------------------------- | ----------------------- | ----------------------------------------------------------------------------------------- |
| `scripts/eval/submit_tau2_nb_eval.sh`          | τ²-bench + AgentNoiseBench (`ms200`)                 | `1`, `2`, `3`, `4`, `8` | `external` (27B-BF16), `local-fp8` (Qwen3.8-27B-FP8), `local-8b` (Llama-3.1-8B-Instruct)  |
| `scripts/eval/submit_colbench_eval.sh`         | ColBench-Backend (`n=1000`, `T=0.0`, `max_steps=10`) | `1`, `2`, `3`, `4`      | None (CPU Python unit-test sandbox)                                                       |
| `scripts/eval/prune_tau2_ckpts_best_latest.py` | τ² post-train Seen-3 selection + prune               | CPU                     | Reads Seen-3 `summary.json`, keeps `best + latest`, deletes rest, finalizes Drive staging |

______________________________________________________________________

## 1. τ²-bench + AgentNoiseBench (`submit_tau2_nb_eval.sh`)

### Built-In GPU Topologies

| `--gpus` | Layout & Concurrency                                                                                                                          | When to Use                                        |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `1`      | Serial by user on 1 H200 (User + optional local Judge + 4B Policy; `nb_par=4`, `nb_conc=10`)                                                  | Single stray GPU slot                              |
| `2`      | Split: GPU 0 = User (+ local Judge), GPU 1 = Policy (`0.80`); `glm-4.7-flash` moves local Judge to GPU 1 (`nb_par=10`, `nb_conc=14`)          | Default for 2-GPU backfill slots (`0111` / `1745`) |
| `3`      | Parallel: GPUs 0–1 = Users (+ local Judge), GPU 2 = Policy (`nb_par=12`, `nb_conc=14`)                                                        | Fast single-checkpoint pass on 3 GPUs              |
| `4`      | Parallel: `external` → 3 User GPUs + 1 Policy GPU; `local-*` → 2 User GPUs + 1 dedicated Judge GPU + 1 Policy GPU (`nb_par=14`, `nb_conc=16`) | Post-train full checkpoint curve + Unseen-4        |
| `8`      | 2×4-GPU concurrent shards (`port-offset=0` and `4000`), sharding by checkpoints when `>=2` ckpts else by users                                | Full multi-checkpoint sweep on an idle 8xH200      |

### Judge Modes (`--judge-mode`)

Both τ²-bench (`NL_ASSERTION`) and AgentNoiseBench (`make_noisy.py` /
`deviation_audit.py`) share the same selected Judge backend:

- `external` (default): connects to remote `Qwen/Qwen3.8-27B-BF16` gateway
  (`--judge-url http://100.96.66.174:23010/v1`, auto-falls back to `local-fp8` if
  unreachable unless `--no-judge-fallback` is set).
- `local-fp8`: hosts local `Qwen/Qwen3.8-27B-FP8` with `enable_thinking=false`.
- `local-8b`: hosts lightweight local `meta-llama/Llama-3.1-8B-Instruct` (~16 GiB BF16,
  no Qwen `enable_thinking` injection; override snapshot via `--judge-path`).

### Recipes (default is `--dry-run`; append `--submit` to launch)

```bash
# 2-GPU full Seen-3 + Unseen-4 eval of a checkpoint with external 27B judge
bash scripts/eval/submit_tau2_nb_eval.sh \
  --gpus 2 --judge-mode external --mode ckpt \
  --ckpts mixed-m1-uacritic-emalen-w30mem-step120 \
  --node-tag node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn --priority 2

# 4-GPU self-contained eval using local Llama-3.1-8B-Instruct judge
bash scripts/eval/submit_tau2_nb_eval.sh \
  --gpus 4 --judge-mode local-8b --mode custom \
  --ckpts retail-m1-uacritic-bal-step120 \
  --users qwen3-4b,qwen35-4b,qwen38-27b \
  --out-root /root/phai-data/lgx/eval-runs/llama8b-judge-check

# 8-GPU 2x4-GPU sharded eval across all saved steps of a τ² arm
bash scripts/eval/submit_tau2_nb_eval.sh \
  --gpus 8 --judge-mode local-fp8 --mode custom \
  --arm-run-root /root/phai-data/lgx/ppo-runs/user-aware-ppo/mixed-m1-uacritic-emalen-w30mem \
  --users qwen3-4b,qwen35-4b,qwen38-27b \
  --out-root /root/phai-data/lgx/eval-runs/20261129-unified-tau2-noisebench \
  --skip-nb
```

______________________________________________________________________

## 2. ColBench-Backend (`submit_colbench_eval.sh`)

### Built-In GPU Topologies

| `--gpus`        | Stage-1 (Seen-3) Layout                                                                         | Stage-2 (Unseen-5) Layout                                        | Concurrency                    |
| --------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------ |
| `4` *(default)* | **3 User GPUs (`0.82` each) + 1 Policy GPU (`bs=192`)** — ~2.5–5 min/ckpt                       | **3 User GPUs (all 5 Unseen in 1 parallel wave) + 1 Policy GPU** | Stage-1: `160`, Stage-2: `192` |
| `3`             | **2 User GPUs (`27B=0.82`; `3.5-4B=0.54 + 3-4B=0.28`) + 1 Policy GPU (`bs=192`)**               | **2 User GPUs (2 parallel waves) + 1 Policy GPU**                | Stage-1: `160`, Stage-2: `192` |
| `2`             | **1 User GPU (`0.48/0.26/0.14`) + 1 Policy GPU (`bs=192`)**                                     | **1 User GPU (serial `0.78`) + 1 Policy GPU**                    | `128`                          |
| `1`             | Standalone serial via `eval_colbench_backend.py` (`policy=0.26 bs=128`, `qwen35-4b=0.50 bs=96`) | Same serial loop for `unseen5` / `all`                           | `64`                           |

### Recipes

```bash
# 4-GPU full two-stage arm eval (Seen-3 curve -> prune best+latest -> Stage-2 Unseen-5)
bash scripts/eval/submit_colbench_eval.sh \
  --gpus 4 --stage both --arm colbench-base-1user-27b-whiten --priority 5

# 3-GPU Stage-2 Unseen-5 only on an already-pruned arm
bash scripts/eval/submit_colbench_eval.sh \
  --gpus 3 --stage unseen --arm colbench-base-3user-whiten --priority 4

# 1-GPU standalone eval of explicit checkpoints on a specific user pool
bash scripts/eval/submit_colbench_eval.sh \
  --gpus 1 --user-pool unseen5 --ckpts base-sft-step0 \
  --out-root /root/phai-data/lgx/eval-runs/20261211-colbench-backend
```

______________________________________________________________________

## Maintenance Rules

1. Do **not** add new one-off `submit_*_rjob.sh` copies for specific hosts, models, or
   GPU counts; pass flags to `submit_tau2_nb_eval.sh` or `submit_colbench_eval.sh`.
1. All multi-GPU RJobs claim physical GPUs atomically via
   `/dev/shm/.eval-gpu-claim.lock` so concurrent pods on the same 8xH200 never collide.
1. Checkpoint selection (`best`) is strictly computed from **Seen-3 macro** scores;
   Unseen scores are never used for selection.
