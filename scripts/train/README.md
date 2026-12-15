# Unified Training Primitives (`scripts/train/`)

Both ColBench-Backend and τ²-bench training now follow the **same 4-stage lifecycle**
via thin, composable orchestrators over the underlying train, eval, and prune
primitives:

1. **Pure Training (`--online-eval 0`)**: no in-training online eval overhead; save
   checkpoints every `--checkpoint-every` steps (default: `20`) and disable mid-training
   Google Drive uploads so intermediate steps are not uploaded before pruning.
1. **Offline Seen-3 Curve Eval**: evaluate all saved Actor checkpoints on the 3 Seen
   Qwen users (`qwen3-4b`, `qwen35-4b`, `qwen38-27b`) using the fast multi-GPU eval
   primitive (`3+1` on ColBench, `4`-GPU parallel on τ²).
1. **Prune to `best + latest` & Archive**: select `best` (strictly by 3-Seen-user macro
   score) and `latest`, delete all other Actor (`default/`), Critic (`critic/`), and
   `recover_checkpoint` directories to keep GPFS free, and trigger
   `checkpoint_stage_sweeper.sh finalize` so **only `best + latest`** upload to Google
   Drive.
1. **Unseen Eval on Retained `best + latest`**: run Stage-2 Unseen evaluation (`unseen5`
   on ColBench; Seen-3 AgentNoiseBench + Unseen-4 τ²/AgentNoiseBench on τ²).

## Canonical Entrypoints

| Script                                   | Benchmark                                              | GPUs                                            | Default Cadence                                    |
| ---------------------------------------- | ------------------------------------------------------ | ----------------------------------------------- | -------------------------------------------------- |
| `scripts/train/submit_colbench_train.sh` | ColBench-Backend (10k train / 1k test)                 | `4` (1 User + 3 Train → 3 User + 1 Policy eval) | 160 steps, save every 20                           |
| `scripts/train/submit_tau2_train.sh`     | τ²-bench (`retail` 632 or `mixed` Airline+Retail 1982) | `6` (2 User + 4 Train → 4-GPU eval)             | 120 steps (+ shared 30-step warmup), save every 20 |

______________________________________________________________________

## VAPO training and evaluation

Use the existing VAPO submitters for the full run. Each launches the post-training
evaluators by default. Use the [standalone evaluation scripts](../eval/README.md) only
when a separate evaluation is needed.

| Benchmark        | Train and evaluate                                          | Standalone evaluation                       |
| ---------------- | ----------------------------------------------------------- | ------------------------------------------- |
| ColBench-Backend | [4-GPU VAPO](../colbench/submit_colbench_vapo_4gpu_rjob.sh) | [ColBench](../eval/submit_colbench_eval.sh) |
| τ² Retail        | [6-GPU VAPO](../tau2/submit_tau2_vapo_6gpu_rjob.sh)         | [τ²](../eval/submit_tau2_nb_eval.sh)        |

For the ColBench three-user actor ablation, the following command previews the run and
its output directory. Remove `--no-adv-center` to preview the baseline.

```bash
bash scripts/colbench/submit_colbench_vapo_4gpu_rjob.sh \
  --arm 3user_ensemble --critic-input blind --require-answer-format 1 \
  --warmup-steps 30 --train-steps 160 --checkpoint-every 20 \
  --no-adv-center --dry-run
```

The `-nocenter` trial reuses the completed blind warmup. Its actor divides each raw
advantage by the same masked batch sample standard deviation plus epsilon as the
baseline. Keep `mean_level=batch` to compute that standard deviation. Setting
`mean_level=null` would change the denominator. This comparison keeps length-adaptive
GAE and cannot be combined with `--actor-gae-lambda 1.0`. The main run, lock, and
evaluation outputs are separate from the baseline. For a standalone evaluation, pass the
full trial name `colbench-vapo-3user-w30-fmt-nocenter` to `--arm`.

## Recipes (default is `--dry-run`; append `--submit` after approval)

### ColBench-Backend (`submit_colbench_train.sh`)

```bash
# Single-user standard PPO baseline (train -> 3+1 Seen-3 -> prune -> Unseen-5)
bash scripts/train/submit_colbench_train.sh \
  --arm 1user_whiten --checkpoint-every 20 --online-eval 0 \
  --post-train-eval 1 --unseen-eval 1 --priority 2

# UA-PPO arm with causal per-user EMA length normalization
bash scripts/train/submit_colbench_train.sh \
  --arm uacritic_emalen --checkpoint-every 20 \
  --node-tag node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn --priority 2
```

Supported `--arm` presets: `1user_whiten`, `3user_whiten`, `uacritic_emalen`,
`uacritic_userseq128`, `uacritic_bal`, `uacritic_3arms`, `warmup`, `all`.

### ColBench GiGPO

```bash
bash scripts/train/submit_colbench_train.sh --arm gigpo_3user_groupmixed --dry-run
```

The `colbench-gigpo-3user-groupmixed-fmt` trial uses the three-user GRPO schedule (16
prompts × 8 trajectories, 160 updates, no critic or warmup). It requires an explicit
answer tag for training, Seen-3 selection and Unseen-5 evaluation.

Following
[verl-agent's GiGPO implementation](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/gigpo/core_gigpo.py),
each action contributes its trajectory's terminal pass fraction to the prompt
statistics. Within each prompt, the step term groups actions by the exact user message
preceding them, including repeat visits within a trajectory. The first message is the
task. Discount the terminal score by 0.95 per remaining action. Center each term
separately and divide by its sample standard deviation plus 1e-6. Constant groups
contribute zero. Add the terms with equal weight and apply the result to each generated
token in that turn.

The `gigpo/` metrics count actions and nonzero step advantages, and sum absolute step
advantages before token expansion. `first` covers opening turns, `later_cross` covers
subsequent observations shared across trajectories, and `later_revisit` covers
subsequent observations repeated only within one trajectory. Later singletons contribute
to `actions` only.

### τ²-bench (`submit_tau2_train.sh`)

```bash
# Dual-Domain (Airline + Retail) UA-PPO with aligned post-train Seen-3 prune + Unseen-4
bash scripts/train/submit_tau2_train.sh \
  --domain mixed --arm uacritic_emalen --checkpoint-every 20 \
  --online-eval 0 --post-train-eval 1 --unseen-eval 1 \
  --judge-mode external \
  --node-tag node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn --priority 2

# Retail-only control arm with local Llama-3.1-8B-Instruct judge for post-train eval
bash scripts/train/submit_tau2_train.sh \
  --domain retail --arm uacritic_bal --checkpoint-every 20 \
  --judge-mode local-8b \
  --node-tag node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn --priority 2
```

Supported `--arm` presets: `uacritic_emalen`, `uacritic_userseq128`, `uacritic_bal`,
`base_1user_27b_whiten`, `base_3user_whiten`, `grpo_3user_groupmixed`, `warmup`.

## Decoupled vs. Single-Pod Mode

- **Single-pod (default, `--post-train-eval 1`)**: trains, evaluates, prunes, and runs
  Unseen eval inside one RJob allocation so GPFS never accumulates unpruned intermediate
  checkpoints and cards are not lost between stages.
- **Pure-train decoupled (`--post-train-eval 0`)**: exits right after training so you
  can attach an independent `scripts/eval/submit_tau2_nb_eval.sh` or
  `scripts/eval/submit_colbench_eval.sh` job on another host or GPU count.
