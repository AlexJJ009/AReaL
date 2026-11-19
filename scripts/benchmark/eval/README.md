# τ²-bench + AgentNoiseBench evaluation harness

Runs the official τ²-bench and the AgentNoiseBench 12-condition noise matrix against an
OpenAI-compatible endpoint that is already serving the model under test. Nothing here
serves a model, downloads data, or calls a paid API: every model call -- agent, user
simulator, NL-assertions judge, noise generator, deviation audit -- goes to the one
endpoint the serve profile declares.

Brought into the repository on 2026-11-19; it was maintained in a run directory on GPFS
until then, which meant a new run started by copying the previous run's scripts.

## Scripts and outputs are separate

|         | Where                                            | Why                                                        |
| ------- | ------------------------------------------------ | ---------------------------------------------------------- |
| Scripts | this directory, in the repository                | reviewed, versioned, the same for every run                |
| Outputs | `$AREAL_WORKSPACE_ROOT/eval-runs/<date>-<name>/` | large, disposable, and the repository checkout stays clean |

Every script therefore **requires `RUN_DIR`** and refuses to guess one; `$BIN` (this
directory) is where the scripts find each other. Results land in
`$RUN_DIR/{taubench,noisebench,bench}/`, timings in `$RUN_DIR/timings.tsv`.

## Use

```bash
# on the worker, through areal-ssh (the workspace environment sets $D)
R=$D/eval-runs/$(date +%Y%m%d)-qwen3-4b
B=$REPO/scripts/benchmark/eval/bin

RUN_DIR=$R bash $B/launch-eval.sh qwen3-4b            # health-wait, then the full matrix
RUN_DIR=$R python3 $B/summarize.py $R                 # two Markdown tables
RUN_DIR=$R bash $B/bench-tps.sh qwen3-4b sweep        # output-token throughput sweep
```

Queue a long run instead of holding the SSH session:

```bash
areal-ssh "pueue add -- env RUN_DIR=$R bash $B/launch-eval.sh qwen3-4b"
```

| Script                                                                              | Does                                                                     |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `launch-eval.sh <profile> [alias]`                                                  | waits for the endpoint to answer, then runs `run-all.sh`                 |
| `run-all.sh <profile> [alias]`                                                      | τ²-bench per domain plus the 12 NoiseBench conditions, recording timings |
| `run-taubench.sh <domain> <label> [tasks] [trials]`                                 | one official τ²-bench domain                                             |
| `run-noisebench.sh <domain> <label> <noise_category> <user_noise> [tasks] [trials]` | one NoiseBench condition                                                 |
| `summarize.py [RUN_DIR]`                                                            | reads the two result directories, prints the tables                      |
| `bench-tps.sh` / `restart-and-bench.sh`                                             | output-token throughput of a serve profile                               |
| `tau2_cli_sglang.py`                                                                | τ²-bench CLI entry that routes litellm at the local endpoint             |

## What they expect on the machine

- **Benchmarks**: `$D/benchmark/tau2-bench` (official, with its `.venv`) and
  `$D/benchmark/agentnoisebench` (fork, `tau2-bench-main/.venv`). Override with
  `OFFICIAL` / `NB`.
- **A served model**: the endpoint and the served name come from the serve profile
  itself (`$SERVE_BIN/serve.env` + `profiles/<profile>.env`), so an evaluation cannot be
  pointed at a different model than the one running. `SERVE_BIN` defaults to the
  workspace's SGLang stack.
- **A gateway key** at `$SGLANG_KEY_FILE`. The per-alias `models-<alias>.yaml` that
  NoiseBench reads is generated into `$RUN_DIR` at mode 0600 because it embeds that
  bearer token -- it is a run artifact and never belongs in the repository.
