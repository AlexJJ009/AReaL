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

## Optional: the official task split

`TASK_SPLIT=<key>` on either runner restricts the run to the ids the domain's
`data/tau2/domains/<domain>/split_tasks.json` lists under that key, passed to tau2 as
`--task-ids`. It composes with the positional task count: tau2 filters to the split
first and then takes the first *N*.

Only telecom needs it. A domain's default task set already **is** its official `base`
split for airline (50 tasks) and retail (114), so `TASK_SPLIT=base` is a no-op there and
earlier runs stay comparable. Telecom's default task set is the 2285-task pool instead,
of which the first 114 -- what `--num-tasks 114` would have taken -- are all
`[mobile_data_issue]` and overlap the official base by 16. `TASK_SPLIT=base` is what
makes a telecom number comparable to a published one.

An unreadable split file or an unknown key exits 1 before tau2 starts, rather than
silently running the whole pool.

## Optional: a remote user simulator

Both `run-taubench.sh` and `run-noisebench.sh` can send only the **user simulator** to a
second, remote OpenAI-compatible model (e.g. DeepSeek/GLM/Kimi on Volcano Ark) while the
agent, the NL-assertions judge, and (for NoiseBench) the noise generator and deviation
audit keep talking to the local endpoint. This lets an eval compare a local Qwen agent
against a stronger or differently-biased remote user, without touching the agent's own
endpoint.

Set these env vars together (all required once you set the first one):

| Var                     | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `USER_SIM_ALIAS`        | the string passed to `--user-llm`. For `run-noisebench.sh` this is an arbitrary key you choose for the generated `models-<alias>.yaml`. For `run-taubench.sh` this is a full litellm model id, e.g. `openai/deepseek-v4-1-flash-261017` (Ark's chat endpoint is OpenAI-compatible, so the `openai/` provider prefix is correct even for a non-OpenAI model).                                                                                                                                            |
| `USER_SIM_MODEL`        | the provider's model id, e.g. `deepseek-v4-1-flash-261017`.                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `USER_SIM_BASE_URL`     | a **plain** base URL, the same shape you would put in `OPENAI_API_BASE` (no `/chat/completions` suffix) -- e.g. the Volcano Ark pay-as-you-go base `https://ark.cn-beijing.volces.com/api/v3`. `run-noisebench.sh` appends `/chat/completions` itself when writing the YAML (its NoiseBench fork POSTs to `base_url` literally); `run-taubench.sh` passes it straight through as litellm's `api_base` (the OpenAI client appends the suffix itself, same as the existing `OPENAI_API_BASE` convention). |
| `USER_SIM_KEY_ENV_FILE` | path to a dotenv file holding the key (mode 600), e.g. a `volc-ark-*.env` file on the dev machine.                                                                                                                                                                                                                                                                                                                                                                                                      |
| `USER_SIM_KEY_ENV`      | the variable name to read from that file, e.g. `ARK_API_KEY`.                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `USER_SIM_MAX_TOKENS`   | optional, default `8192`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `USER_SIM_TEMPERATURE`  | optional, default `0.0`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

The key is sourced from `USER_SIM_KEY_ENV_FILE` in a subshell, so only the one named
variable escapes into the script -- never the rest of that file's environment, and never
printed or written to a log. `run-noisebench.sh` writes it into the per-run
`models-<alias>.yaml` (mode 0600), the same mechanism the script already used for the
local gateway key. `run-taubench.sh` never puts it in argv at all: it exports the value
under `USER_SIM_API_KEY` and passes `"api_key": "os.environ/USER_SIM_API_KEY"` in
`--user-llm-args`, which is litellm's own `os.environ/<VAR>` kwarg-resolution convention
(`litellm/utils.py`, the `client` decorator around `completion()`) -- the argv only ever
contains the variable *name*.

Leaving `USER_SIM_ALIAS` unset is a no-op: both scripts fall back to the single local
alias/model for both agent and user, byte-identical to before this feature existed.
Setting `USER_SIM_ALIAS` without the other `USER_SIM_*` vars fails immediately with a
clear message (`set USER_SIM_BASE_URL ... when USER_SIM_ALIAS is set`, etc.) rather than
silently sending the user simulator to the local endpoint.

Set `DRY_RUN=1` on either script to print the generated config (NoiseBench) and the
resolved `tau2` argv with every secret redacted, then exit without invoking `tau2` --
useful to confirm `--agent-llm`/`--user-llm` and the two `base_url` values before
spending a paid API call.
