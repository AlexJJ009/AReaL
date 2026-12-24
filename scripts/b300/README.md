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
| `2` *(default)* | GPU 0: 3 Seen users (46%) + Policy SGLang (36%); GPU 1: dedicated FSDP (`d1p1t1`) | **Sweet spot for 4B & 8B** — zero inter-GPU FSDP comm; 4 concurrent runs per 8×B300 (`g01`, `g23`, `g45`, `g67`) |
| `3`             | GPU 0: 3 Seen users; GPU 1: Policy SGLang (`0.82`); GPU 2: FSDP (`d1p1t1`)        | Zero user/policy contention on heavy multi-turn rollouts                                                         |
| `4`             | GPU 0: 3 Seen users; GPU 1: Policy SGLang (`0.85`); GPU 2–3: FSDP (`d2p1t1`)      | Max single-job throughput for large-batch 8B runs                                                                |

## 3. Unified `pueue` Training & Eval Recipes (no `rjob`)

```bash
# 2-GPU B300 ColBench VAPO (dry-run by default; append --submit to enqueue)
bash scripts/b300/submit_b300_train.sh \
  --benchmark colbench --algo vapo --arm 3user_ensemble \
  --actor-model qwen3-8b --gpus 2 --gpu-ids 0,1 --dry-run

# Or route directly from the existing unified CLI via --card b300:
bash scripts/train/submit_colbench_train.sh \
  --card b300 --gpus 2 --gpu-ids 2,3 --arm grpo_3user_groupmixed --dry-run

bash scripts/train/submit_tau2_train.sh \
  --card b300 --gpus 2 --gpu-ids 4,5 --domain retail --arm uacritic_emalen --dry-run

# Custom checkpoint parent directory (relative layout preserved):
bash scripts/b300/submit_b300_train.sh \
  --benchmark colbench --algo ppo --arm 3user_whiten \
  --ppo-runs-root /workspace/lgx-runs --gpus 2 --gpu-ids 0,1 --dry-run
```
