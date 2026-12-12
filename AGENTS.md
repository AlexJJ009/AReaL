<!-- Go-to brief for AI coding agents working on AReaL. -->

# AGENTS.md -- AReaL Agent Operations Guide

## Research fork `codex/sao-math`

This fork studies interactive RL on τ²-bench with PPO, a script-aware critic and
user-simulator effects. Research records are indexed in `docs/research/tau2/README.md`.
The research rules here take precedence over the upstream guidance below. Machine
availability, paths and launch tools belong in the current workspace instructions.

### Research decisions

- The user chooses the method: reward, advantage, loss, critic inputs, new components
  and non-default hyperparameters. Explain the goal, the difference from standard
  practice and a numeric example, then wait for approval before implementation. Use the
  paper or standard configuration as the starting point.
- Before a GPU run, evaluation or paid API job, present its question, reference run,
  changed variable, expected evidence, time and resource cost, and stop condition.
  Propose runs whose outcomes can change a decision, and wait for the user's approval.
- Report observed results, interpretations and pending checks separately. Define the
  metrics and state the evaluation settings and exclusions.
- Handle infrastructure fixes, focused smoke checks and documentation within the
  approved task.

### Code, checks and records

- Use `codex/<topic>` branches based on `codex/sao-math`. Keep run outputs and temporary
  artifacts outside the source checkout.
- Review changes and relevant checks before committing or merging research branches.
  GitHub publishing requires the user's approval and a secret scan of the diff.
- Run pre-commit on changed files only (`pre-commit run --files <changed>`).
- Check skill examples and expert advice against the current implementation. Prefer
  compatible upstream fixes; keep local corrections small when upstream is unchanged.
- Update existing research records and indexes. Add a document when a distinct
  experiment or decision needs its own record; link to results instead of copying them.
  Date status updates and keep historical observations tied to their run and settings.
  Delete completed cleanup plans, disposable prompts and obsolete backups after use;
  keep reusable instructions and unique experimental evidence.

### Where the work runs

- **Write and commit locally, sync via git.** Edit code, run `pre-commit`, commit, and
  run small CPU checks in WSL; move changes to AiLab through git remote `ailab`
  (`$D/AReaL.git` -> `git fetch ailab && git merge --ff-only ailab/<branch>`). No patch
  files, no code edits or commits over SSH, and no remote Codex dispatch.
- **Never build or run test suites on the shared dev host.** `uv sync`, CUDA installs,
  and `pytest` suites must not run on the AiLab dev host (low CPU/RAM cgroup shared with
  phai-relay).
- **Run heavy jobs detached on a GPU worker.** Hostnames, GPFS paths, launch tools
  (`areal-ssh`, `areal-wait`, `pueue`, `run-job.sh`, `bootstrap.sh`), and guard rules
  live in the workspace `AGENTS.md` (WSL outer `AGENTS.md` and
  `scripts/ailab/AGENTS-workspace.md`).

### LLM APIs for users and judges

- Use the approved DeepSeek models: `deepseek-flash` on the official API, or
  `deepseek-v4-1-flash-261017` on the Volcano plan. Model or endpoint changes need the
  user's approval. `deepseek-v4-pro`, Volcano pay-as-you-go and a colleague's keys are
  outside the approved setup.
- Resolve credentials from the current workspace configuration and keep key values
  private. Check the shared official API balance before and after large jobs.
- Stop on quota or balance exhaustion. Record the returned model name (`raw_data.model`)
  and stop if the provider changes it.

______________________________________________________________________

## Quick reference

**Tech stack**: Python 3.11-3.12 | PyTorch | FSDP2 / Megatron / Archon | SGLang / vLLM

```bash
# Environment
uv sync --extra cuda            # CUDA + SGLang inference (default); for vLLM: cp pyproject.vllm.toml pyproject.toml && cp uv.vllm.lock uv.lock && uv sync --extra cuda
uv sync --extra sandbox         # Daytona cloud sandbox backend (optional)
source .venv/bin/activate        # activate venv BEFORE pre-commit or git commit if venv exists
pre-commit install --install-hooks  # hooks: Ruff, clang-format, mdformat, nbstripout, conventional-commits
pre-commit run --files <changed files>  # this fork: changed files only, never --all-files

# Tests
uv run pytest tests/test_<topic>.py

# CLI docs
uv run python docs/generate_cli_docs.py

# Docs build (canonical, release-aligned)
./docs/build_all.sh
# Do NOT use `jupyter-book build docs/en|docs/zh` directly for final preview/release,
# because it skips AReaL-specific static setup and output packaging.
```

**Hard rules** -- never violate:

- No wildcard imports (`from x import *`).
- No hardcoded secrets, paths, or endpoints.
- No skipping pre-commit hooks.
- No guessing cluster configs or rebuilding CUDA/driver stacks.
- No builds or test suites on the AiLab dev machine (see *Where the work runs*).
- Check each test's hardware and service requirements; explain unavailable checks.

**Always do**:

- Read relevant files before modifying code.
- Run pre-commit on the changed files before committing.
- Follow existing code patterns in the same module.
- Add tests for new functionality.
- Ask for decisions and clarifications with short, structured options instead of broad
  open-ended questions. Use the platform's native question/clarification tool if
  available.

**Ask first** before:

- Modifying config structures in `areal/api/cli_args.py`.
- Adding new dependencies.
- Changing launcher or scheduler logic.
- Deleting or renaming public APIs.

When unsure, leave a `TODO(agent)` comment and note the constraint in your response.

______________________________________________________________________

## Repository map

```
areal/                     Core Python package
|-- api/                   Config dataclasses, contracts, IO structs
|-- dataset/               Stateful dataset loaders (GSM8K, Geometry3K, CLEVR, ...)
|-- engine/                Training backends (FSDP2, Megatron) + inference adapters
|-- experimental/          Prototype engines/workflows (Archon MoE engine)
|-- infra/                 Launchers (Local/Ray/Slurm), schedulers, utilities
|-- models/                Model adapters (Megatron-Core, Transformers, custom heads)
|-- reward/                Built-in reward functions + math parsers
|-- trainer/               High-level orchestrators (PPOTrainer, SFTTrainer)
|-- utils/                 Cross-cutting helpers (logging, data, checkpoints, RL ops)
+-- workflow/              RolloutWorkflow implementations (RLVR, multi-turn, vision)

docs/                      Jupyter Book docs (https://areal-project.github.io/AReaL/)
examples/                  Training scripts and launcher recipes
tests/                     Unit/integration test suites
```

______________________________________________________________________

## Code style & patterns

- **Composition over inheritance** -- keep hierarchies \<= 2 levels; prefer delegation.

| Type             | Pattern         | Example                                   |
| ---------------- | --------------- | ----------------------------------------- |
| Config dataclass | `XxxConfig`     | `GRPOConfig`, `FSDPEngineConfig`          |
| Engine class     | `XxxEngine`     | `FSDPEngine`, `ArchonEngine`              |
| Workflow class   | `XxxWorkflow`   | `RLVRWorkflow`, `MultiTurnWorkflow`       |
| Reward function  | `xxx_reward_fn` | `gsm8k_reward_fn`, `geometry3k_reward_fn` |

**Logging**: `areal.utils.logging.getLogger(name)` with **PascalCase** names -- never
`print` or `getLogger(__name__)`. Per-rank format: `[{Component} Rank {N}]`. Register
new loggers in `areal/utils/logging.py` (see `.claude/rules/code-style.md` for color
categories and level guidelines).

**Performance**: no GPU-CPU sync in hot paths (`.item()`, `.tolist()`, `print(tensor)`);
prefer batch ops over Python loops; explicit `dtype`/`device` and `torch.Size` checks.

**Typing & imports**: explicit type hints; reuse `areal/api/cli_args.py` dataclasses; no
wildcard imports; heavy optional deps inside functions.

**Async**: rollout workflows must stay non-blocking (`await` + `aiofiles`); no sync I/O
in `arun_episode`.

______________________________________________________________________

## Domain experts & skills

Fire the appropriate **expert subagent** or **load a skill** based on what you're
working on. Experts are read-only consultants with deep domain knowledge; skills are
step-by-step implementation guides.

| Working on...                | Fire subagent               | Load skill          |
| ---------------------------- | --------------------------- | ------------------- |
| FSDP engine code             | `fsdp-engine-expert`        | --                  |
| Archon engine / new model    | `archon-engine-expert`      | `add-archon-model`  |
| Megatron engine code         | `megatron-engine-expert`    | --                  |
| RL algorithms / PPO / GRPO   | `algorithm-expert`          | --                  |
| Launcher / scheduler / infra | `launcher-scheduler-expert` | `debug-distributed` |
| New reward function          | --                          | `add-reward`        |
| New dataset loader           | --                          | `add-dataset`       |
| New rollout workflow         | --                          | `add-workflow`      |
| Unit tests                   | --                          | `add-unit-tests`    |
| Distributed debugging        | --                          | `debug-distributed` |
| Dependency upgrade           | --                          | `upgrade-deps`      |
| Translating a doc to Chinese | --                          | `translate-doc-zh`  |

Those subagent names match the `name:` field of `.claude/agents/*.md`. OpenCode and
Codex register shorter aliases (`fsdp-expert`, `archon-expert`, `megatron-expert`,
`launcher-expert`, `algorithm-expert`). `upgrade-deps` and `translate-doc-zh` live only
under `.agents/skills/`.

**How to invoke experts and skills** (platform-specific):

| Platform             | Fire expert subagent                                                                | Load skill                                                           |
| -------------------- | ----------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| Claude Code          | Subagent by `name:` (auto-routed or explicit via `.claude/agents/*.md`)             | `/<name>` or `.claude/skills/<name>/SKILL.md` / `.agents/skills/...` |
| Antigravity / Gemini | Subagent with `.claude/agents/<name>.md` (or read file directly)                    | Read `.agents/skills/<name>/SKILL.md`                                |
| OpenCode             | `task(subagent_type="<alias>", load_skills=[], run_in_background=true, prompt="…")` | `skill(name="<name>")` or `load_skills=["<name>"]`                   |
| Codex                | Invoke registered subagent by alias (see `.codex/config.toml`)                      | Reference `.agents/skills/<name>/SKILL.md`                           |

**Harness layout**:

| Platform             | Root instructions          | Agent configs                                          | Skills                                 | Path rules                          |
| -------------------- | -------------------------- | ------------------------------------------------------ | -------------------------------------- | ----------------------------------- |
| Claude Code          | `CLAUDE.md` (`@AGENTS.md`) | `.claude/agents/*.md`                                  | `.claude/skills/`, `.agents/skills/`   | `.claude/rules/*.md` (auto-loaded)  |
| Antigravity / Gemini | `AGENTS.md`                | `.claude/agents/*.md`                                  | `.agents/skills/<name>/SKILL.md`       | Read `.claude/rules/*.md` on demand |
| OpenCode             | `AGENTS.md`                | `.opencode/agents/*.md`                                | `.opencode/skills/`, `.agents/skills/` | Read `.claude/rules/*.md` on demand |
| Codex                | `AGENTS.md`                | `.codex/config.toml` + `.codex/agents/*.toml` + `*.md` | `.agents/skills/<name>/SKILL.md`       | Read `.claude/rules/*.md` on demand |

Implementation and maintenance skills live in `.agents/skills/`. For local review,
inspect the diff with the relevant domain expert and run the focused verification checks
before committing or merging.

______________________________________________________________________

## Core concepts

**Trainer** orchestrator (`areal/trainer/`, `PPOTrainer`, `SFTTrainer`): manages the
training loop, dataset loading, and workflow execution. Entry point:
`examples/math/gsm8k_rl.py`.

**Rollout workflows** (`areal/workflow/`, `RolloutWorkflow.arun_episode`): define how
episodes are generated. Use `add-workflow` skill for step-by-step guide.

**Engines**: *Inference engines* handle async generation via `engine.agenerate()` and
manage weight updates. *Training engines* consume rollout tensors, compute PPO/GRPO
updates, and broadcast weight versions (FSDP2, Megatron, or Archon).

**Weight versioning**: async workflows require version alignment via `WeightUpdateMeta`
(defined in `areal/api/io_struct.py`). Critical for correctness across distributed
training.

**Observability**: emit metrics via `stats_tracker.get()`, persist trajectories under
`fileroot` with `dump_to_file`, checkpoint via `areal/utils/saver.py` / `recover.py`.

**Launcher / scheduler**: training requires cluster setup (local / Ray / Slurm) via
configs in `areal/infra/launcher/`. See `launcher-scheduler-expert` (Codex/OpenCode:
`launcher-expert`) for deployment guidance.

______________________________________________________________________

## Path-scoped rules

Claude Code auto-loads `.claude/rules/*.md` via `paths:` frontmatter. Antigravity /
Gemini, Codex, and OpenCode agents should read the matching file before editing those
paths:

| Paths                                      | Rule file                      | Covers                                                                 |
| ------------------------------------------ | ------------------------------ | ---------------------------------------------------------------------- |
| `**/*.py`                                  | `.claude/rules/code-style.md`  | Logger palette, tensor shapes, in-place ops, naming & imports          |
| `areal/api/**`                             | `.claude/rules/api-config.md`  | Dataclass field ordering, `__post_init__`, backward compat, CLI fields |
| `areal/engine/**`, `areal/experimental/**` | `.claude/rules/distributed.md` | Process groups, DeviceMesh/DTensor, collectives, NCCL debug            |
| `**/tests/**`, `*_test.py`, `test_*.py`    | `.claude/rules/testing.md`     | Pytest markers (`slow`/`ci`), GPU skips, `fake_pg`, `assert_close`, CI |

______________________________________________________________________

## Collaboration & review

- **Branches**: review `codex/<topic>` changes before merging into `codex/sao-math`. Use
  separate worktrees for concurrent work. GitHub publishing requires approval.
- **Commits**: Conventional Commits (e.g., `feat:`, `fix:`, `docs:`, `style:`), ~72 char
  subject, imperative voice; load the `commit-conventions` skill before `git commit`.
- **Pre-merge**: pre-commit on the changed files; doc-only edits need at least mdformat.

______________________________________________________________________

## Reference material

- **Docs portal**: <https://areal-project.github.io/AReaL/>
- **Quickstart**: `docs/en/tutorial/quickstart.md`
- **Architecture**: `docs/en/tutorial/gsm8k_grpo.md`
- **Customization**: `docs/en/customization/*.md`
- **Algorithms**: `docs/en/algorithms/*.md`
- **Best practices**: `docs/en/best_practices/*.md`
- **CLI reference**: `docs/en/cli_reference.md`
- **Agent workflow**: `docs/en/customization/agent.md`
