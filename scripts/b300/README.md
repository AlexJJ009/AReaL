# B300 One-Click Bootstrap & `pueue` Training/Eval Entrypoints (`scripts/b300/`)

Single-host B300 (8× NVIDIA B300 SXM6 AC, 268.6 GiB HBM3e/GPU, `sm_103`, CUDA 13.2)
tooling built alongside the existing H200 `rjob` primitives without breaking H200
compatibility.

## 1. One-Click Bootstrap (run after every Pod allocation / restart)

```bash
cd /root/phai-data/lgx/Areal
bash scripts/b300/bootstrap_b300.sh
# Health check only (fast, exits non-zero if any dataset/model/venv is missing):
bash scripts/b300/bootstrap_b300.sh --check-only
```

All paths derive from a single parent directory `AREAL_WORKSPACE_ROOT` (default:
`/root/phai-data/lgx`), preserving the exact relative layout (`Areal/`, `sglang-b300/`,
`datasets/`, `models/`, `benchmark/`, `ppo-runs/`, `eval-runs/`).

## 2. Recommended B300 GPU Layouts

| `--gpus`        | GPU Assignment                                                                    | When to Use                                                                                                      |
| --------------- | --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `1`             | GPU 0: User sim(s) + colocated SGLang/FSDP (`d1+d1`)                              | Fast smoke / single-card validation (`pueue -g g1`)                                                              |
| `2` *(default)* | GPU 0: 3 Seen users (52%) + Policy SGLang (38%); GPU 1: dedicated FSDP (`d1p1t1`) | **Sweet spot for 4B & 8B** — zero inter-GPU FSDP comm; 4 concurrent runs per 8×B300 (`g01`, `g23`, `g45`, `g67`) |
| `3`             | GPU 0: 3 Seen users; GPU 1: Policy SGLang (`0.82`); GPU 2: FSDP (`d1p1t1`)        | Zero user/policy contention on heavy multi-turn rollouts                                                         |
| `4`             | GPU 0: 3 Seen users; GPU 1: Policy SGLang (`0.85`); GPU 2–3: FSDP (`d2p1t1`)      | Max single-job throughput for large-batch 8B runs                                                                |

## 3. Measured 2×B300 vs 4×H200 Throughput (Identical Formal Hyperparameters)

Formal ColBench-Backend 3-user runs (`Qwen3-4B-Instruct-2507`,
`train_batch_episodes=128`, identical LR, temperature, clipping, and dialogue-round
settings; W&B 4×H200 baselines vs 2×B300 on `pueue -g g01` with `flash_attention_4`,
`trtllm_mha`, official pre-quantized `Qwen3.8-27B-FP8`, `gradient_checkpointing=false`,
`pad_to_maximum=true`, co-resident warm Actor+Critic allocators `mb=8192`,
`AREAL_SKIP_INTER_ROLE_EMPTY_CACHE=1`, and local `RTensor` fast-path + 512-shard
concurrent fetch):

### ColBench 3-User PPO (`3user_whiten`, `128 × 1` episodes/step)

| Metric (steady-state non-ckpt)            | 4×H200 (2 rollout + 2 trainer) |  2×B300 (1 rollout + 1 trainer) |
| ----------------------------------------- | -----------------------------: | ------------------------------: |
| Pure Rollout (128 ep, steady-state)       |                     ~8.4–10.4s |                 **4.82–6.64 s** |
| `timeperf/rollout` (wait after overlap)   |                         0.14 s |                      **0.14 s** |
| `timeperf/critic_values`                  |                         2.28 s |                      **1.86 s** |
| `timeperf/train_step` (Actor fwd+bwd+opt) |                         5.42 s |                      **4.82 s** |
| `timeperf/critic_train_step`              |                         4.16 s |      4.64 s *(3.55 s pure GPU)* |
| Pure GPU Compute (`logp+cval+atrn+ctrn`)  |                   ~11.8–13.2 s |                      **9.47 s** |
| Total `TRAIN_SUM` (incl. RPC/packing)     |                        13.21 s |               **13.20–13.43 s** |
| Wall-clock step time                      |                     **15.8 s** |               **15.28–15.74 s** |
| Node throughput (per 8-GPU pod)           |              2 concurrent jobs | **4 concurrent jobs (>2×/GPU)** |

### ColBench 3-User GRPO (`grpo_3user_groupmixed`, `16 × 8 = 128` episodes/step)

| Metric (steady-state non-ckpt)             | 4×H200 (2 rollout + 2 trainer) | 2×B300 (1 rollout + 1 trainer) |
| ------------------------------------------ | -----------------------------: | -----------------------------: |
| Rollout (Step 0 cold / steady-state 128ep) |                20.09 s / ~8.4s |       **16.50 s / 3.31–5.53s** |
| Gradient Update (`logp + train_step`)      |                         5.04 s |                **4.56–5.37 s** |
| Wall-clock step time                       |                     **9.43 s** |                **6.90–7.60 s** |

## 4. Unified `pueue` Training & Eval Recipes (no `rjob`)

The submission script only enqueues jobs into `pueue` and returns immediately:

- **Auto slice & queue selection (`--gpu-ids auto`, default)**: inspects live
  `pueue status --json` and `nvidia-smi` across all candidate slices
  (`g01`/`g23`/`g45`/`g67` for 2 GPUs; `g0123`/`g4567` for 4 GPUs), choosing an idle
  slice first or the shortest-queue slice otherwise. Explicit `--gpu-ids 0,1` or
  `--pueue-group g01` pins to a specific slice.
- **Priority & wait-in-queue**: `--priority N` forwards directly to
  `pueue add --priority N` (higher integer runs sooner). If an overlapping group
  temporarily holds a GPU when dequeued, `b300_require_gpus_idle` waits cleanly until
  the GPUs become free (`--gpu-wait-sec 0`, default).
- **Automatic GPU release**: every job installs an `EXIT INT TERM` trap
  (`cleanup_and_release_gpus`) that stops slice user simulators and terminates its
  entire descendant PID tree so GPUs are guaranteed to be released on completion, error,
  or `pueue kill`.

```bash
# 2-GPU B300 ColBench VAPO with auto slice selection & priority (append --submit to enqueue)
bash scripts/b300/submit_b300_train.sh \
  --benchmark colbench --algo vapo --arm 3user_ensemble \
  --actor-model qwen3-8b --gpus 2 --priority 10 --dry-run

# Or route directly from the existing unified CLI via --card b300 (or --card auto):
bash scripts/train/submit_colbench_train.sh \
  --card b300 --gpus 2 --priority 10 --arm grpo_3user_groupmixed --dry-run

bash scripts/train/submit_tau2_train.sh \
  --card auto --gpus 2 --priority 5 --domain retail --arm uacritic_emalen --dry-run

# Custom checkpoint parent directory (relative layout preserved):
bash scripts/b300/submit_b300_train.sh \
  --benchmark colbench --algo ppo --arm 3user_whiten \
  --ppo-runs-root /workspace/lgx-runs --gpus 2 --gpu-ids 0,1 --dry-run
```
