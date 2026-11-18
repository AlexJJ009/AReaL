# SLE GPU worker — machine rules for the AReaL workspace

Rules for every agent (Codex, Claude) working in the AReaL workspace on the AiLab SLE
GPU worker. Code conventions and the research rules are in the repository's `AGENTS.md`,
which Codex reads inside the worktree; **this file holds what only the machine decides**
(hardware limits, drivers, disk, network, model endpoints). It is installed as
`$AREAL_WORKSPACE_ROOT/AGENTS.md` by `install.sh` and prepended to every Codex prompt by
`bin/dispatch.sh`, because Codex only discovers `AGENTS.md` files inside its worktree
and cannot see this file.

The machine is an AiLab GPU worker pod, `ws-f7d3b33ab4592aac-worker-79pg6` (hostname
`gpu-lg-cmc-h-h200-1745`) in quota group `llmagent_sle_gpu`: 128 CPU, 1.4 TiB RAM, eight
H200 with 140 GiB each. It is entered from WSL with `phai-ssh-gpu`. The **pod is
disposable**: its rootfs is tmpfs, there is no init system, background processes die
with the pod, and the platform may reclaim it (it was started 2026-11-17 with
`sleep 604800`, but the recorded `garbage-collection-seconds` is 86400). Nothing worth
keeping may live only on the pod — everything goes to the workspace on GPFS.

The second machine is the **dev machine** `science-agent` (dev root `/root/phai-dev`,
entered with `phai-ssh`): 6 cores, 13 GiB. It mounts the same GPFS and is the only way
out to the internet, but it is **not for heavy compute** — no training, no evaluation
sweeps, no `uv sync` of the CUDA extra.

The workspace root is `/root/phai-data/lgx` on both machines: `/root/phai-data` is a
symlink to the GPFS mount `/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs`, so a
mount change is one symlink. The root is declared once, in `bin/workspace.env`
(`AREAL_WORKSPACE_ROOT`); never write a second copy of it into a script. The primary
checkout is `/root/phai-data/lgx/Areal` on branch `codex/sao-math`, with `alex` pointing
at the public GitHub fork. Worktrees, artifacts and notes live alongside it under
`/root/phai-data/lgx` because they must stay outside any git worktree.

**CUDA does not see the cards by default**: `/lib` and `/bin` point into the pod's
shared rootfs (`/.nfs-root`), where the 21 `libnvidia*`/`libcuda*` files under
`/lib/x86_64-linux-gnu` and `/bin/nvidia-smi` are 0-byte placeholders; the real driver
(595.71.05) and the real `nvidia-smi` are mounted at `/usr/lib/x86_64-linux-gnu` and
`/usr/bin/nvidia-smi`. `bin/lib.sh` puts that directory on `LD_LIBRARY_PATH`; call the
driver's own binary as `/usr/bin/nvidia-smi`. The structural fix is recorded in the dev
root's backlog (328).

Only the workspace is ours. `/root/phai-data` also holds colleagues' directories
(`zjy/`, `nzy/`, `zzx/`, `xwh/`) and the PHAI Relay data (`phai-relay/`): read what the
task needs, write nothing. Never touch `/root/.ssh`, `/root/.codex`, or the SGLang
service state and its gateway key (below). Temporary files go to `tmp/` (`TMPDIR`, set
by `bin/lib.sh`), not `/tmp`; files worth keeping go to the task's artifact directory.

## Layout

| Path                                 | Contents                                                                                        |
| ------------------------------------ | ----------------------------------------------------------------------------------------------- |
| `Areal/`                             | Primary checkout on `codex/sao-math` (remote `alex`: the public GitHub fork)                    |
| `_worktrees/<slug>/`                 | One worktree per branch; `<slug>` is the branch name with `/` → `-`                             |
| `_artifacts/<slug>/<task>/`          | Task outputs: `BRIEF.md`, `logs/`, `REPORT.md`, evidence, run outputs (see below)               |
| `_notes/`                            | Long-lived records that outlive any single task: backlog, grants, decision logs (see below)     |
| `bin/`                               | Workspace tools, installed from `Areal/scripts/astro/`; each script's header says how to use it |
| `home/`, `tmp/`                      | `HOME` of the dev tools (uv cache, `CODEX_HOME`), and `TMPDIR`                                  |
| `benchmark/`, `datasets/`, `models/` | Benchmark checkouts (τ²-bench, AgentNoiseBench), their data and model weights                   |
| `eval-runs/<date>-<name>/`           | One evaluation campaign per directory: its runner scripts, outputs and `README.md`              |
| `sglang-qwen38-serve/`               | The self-hosted SGLang service on GPUs 4–7: `bin/serve.sh`, `serve.env`, state. Off limits      |

The `<slug>` for the primary checkout (`Areal/`) is derived from its branch name, e.g.
`codex-sao-math` — not `main`.

`bin/` currently holds only `uv`, `uvx`, `pueue`, `pueued` and `workspace.env`; the rest
of the table above, and the workspace `AGENTS.md`, appear when
`scripts/astro/install.sh` has been run. `codex` (0.170.0) is already on `PATH` as
`/usr/local/bin/codex`, a symlink into a colleague's read-only release directory — treat
it as borrowed, not ours.

### `_artifacts` vs `_notes`

**`_artifacts/<slug>/<task>/`** — everything a single task produces. Each task gets its
own subdirectory under the branch slug. Contents: the brief that started the task, Codex
logs, the task's REPORT, evidence files, run outputs. **Cleanup**: delete a task's
directory once its findings are committed or recorded elsewhere. Smoke tests, failed
experiments and disposable probes should be cleaned up promptly; don't let them
accumulate.

**`_notes/`** — records that are not tied to a single task and outlive any one branch:
the backlog, grants, decision logs, cross-task references. These are outside every
worktree so they survive branch deletion. Keep them current; delete completed items.

## Branches, worktrees and jobs

- Create worktrees only with `bin/new-worktree.sh <branch> [<base>]`. Branches are
  `codex/<topic>`, merged back into `codex/sao-math`.
- A worktree holds source changes only. Run outputs, data copies and logs go to the
  artifact directory.
- Claude starts Codex with WSL `areal-codex` (runs `bin/dispatch.sh` detached) and waits
  with `areal-wait codex <branch> <task>`. Long jobs start with
  `bin/run-job.sh <branch> <task> -- <command>` and report through `bin/check.sh job`.
- Codex leaves its changes uncommitted and runs focused tests; Claude reviews and
  commits. Codex never pushes, never opens PRs and never uses `gh`.
- A Python environment is rebuilt with the workspace's `uv` and the
  `UV_PYTHON_INSTALL_DIR` from `bin/workspace.env`, so the interpreter it records lives
  on GPFS and works from both machines. `Areal/.venv` predates the current root: its
  console scripts (`sglang`, `tau2`, `pre-commit`, …) still carry a dead shebang and
  only `.venv/bin/python` works — rebuild it with `uv sync --extra cuda` before relying
  on AReaL's own launchers.

## GPUs

The eight H200 are local to the pod. **GPUs 4–7 are held by the self-hosted SGLang
service** (Qwen3.8-27B, ~118 GiB resident per card): never stop or reconfigure it to
free a card. GPUs 0–3 are the ones our training may use, but the worker is shared and
they are not idle by default — on 2026-11-18 all four carried a 131 GiB job. **Read
`/usr/bin/nvidia-smi` and claim only what is actually free**; a run sized for four cards
can find none. A GPU run, GPU evaluation or paid API job needs the user's approval first
(see the repository `AGENTS.md`); Codex states in its REPORT what it would run, and
Claude decides.

## Disk

The GPFS mount holding the workspace is 1.0 TB with ~585 GB free (2026-11-18) and is
shared with colleagues' directories, so free space is not ours alone. The pod's own
rootfs is tmpfs and vanishes with the pod — never write data there. Check
`df -h /root/phai-data` before writing anything large; any script writing GB-scale
output must stop below 40 GB free.

## Network and keys

- The worker has **no public internet and no platform proxy**: GitHub, PyPI, HuggingFace
  and every other outside host time out. What it can reach is the dev machine, by its
  stable DNS name `science-agent.zhangzhixia-p.ailab-llmagent.svc.pjlab.local` and not
  by the pod IP, which changes: Nexus on `:18080` for dependencies, and the egress relay
  on `:23787` as an HTTP proxy for anything that must leave the cluster (with
  `https_proxy` pointing at it, `https://github.com` answers 200, 2026-11-18). The dev
  machine itself exits through `httpproxy-headless.kubebrain.svc.pjlab.local:3128`.
- Models for agents, user simulators and judges are reached through the CPA on the dev
  machine: `http://science-agent.zhangzhixia-p.ailab-llmagent.svc.pjlab.local:8317/v1`
  from the worker (the DNS name is stable, the pod IP is not),
  `http://127.0.0.1:8317/v1` on the dev machine itself. It returns 401 without a key.
  Which models are approved for users and judges is the repository `AGENTS.md`'s
  decision, not this file's; never switch model or endpoint without the user's approval.
- The self-hosted SGLang endpoint (Qwen3.8-27B-FP8, 262144 context) is
  `http://127.0.0.1:23000/v1` on the worker and `http://<worker IP>:23000/v1` from the
  dev machine (`100.104.135.1` on 2026-11-18; it changes with the worker), with bearer
  auth. Its key is on the dev machine at
  `/root/phai-dev/home/.config/phai-keys/sglang-gateway.key`.
- Never print a key value and never write one into the repository or an artifact.
