# SLE GPU worker — machine rules for the AReaL workspace

Rules for every agent (Codex, Claude) working in the AReaL workspace on the AiLab SLE
GPU worker. Code conventions and the research rules are in the repository's `AGENTS.md`,
which Codex reads inside the worktree; **this file holds what only the machine decides**
(hardware limits, drivers, disk, network, model endpoints). It is installed as
`$AREAL_WORKSPACE_ROOT/AGENTS.md` by `install.sh` and prepended to every Codex prompt by
`bin/dispatch.sh`, because Codex only discovers `AGENTS.md` files inside its worktree
and cannot see this file.

The machine is an AiLab GPU worker pod in quota group `llmagent_sle_gpu`, entered from
WSL with `areal-ssh` (`--on gpu`, the default). **Which pod, and how many cards,
changes**: as of 2026-11-22 (second pod that day) it is
`ws-f7d3b33ab4592aac-worker-wzl5j` (hostname `gpu-l-lg-cmc-h-h200-0111`) with 128 CPU,
1024 GiB RAM and eight H200 of 140 GiB. Its predecessors were very different machines --
`t9m2w` earlier the same day had 12 CPU and 64 GiB, and the 2026-11-19 pod had 48 CPU,
97 GiB and only four cards. **Never plan from the numbers in this paragraph** -- run
`/usr/bin/nvidia-smi` and `bin/doctor.sh`. The pod is named in exactly one place, the
`areal-gpu` entry of WSL's `~/.ssh/config`.

**Check which resource is scarce before planning; it is not the same on every pod.** On
the small pods host RAM bound everything, and that failure is worth knowing because it
is silent: the per-pod cgroup limit is `/sys/fs/cgroup/memory/memory.limit_in_bytes`,
there is no swap, `torch_memory_saver` offload shows up as RssShmem at ~12 GiB per
training process for a colocated 4B critic, and exceeding the limit kills one worker
while the remaining ranks keep running -- the job reports an error minutes later, when a
collective finds the dead peer. That is how the 2026-11-22 run on `t9m2w` (64 GiB) died.
Read such kills with `dmesg -T | grep -i oom-kill` and match `oom_memcg` against the
pod's cgroup. On `wzl5j` it is not the constraint: a 5-GPU PPO run with a colocated
critic peaked near 41 GiB of 1024 and load average 11 of 128 cores. **Disk is**: the
shared GPFS fileset is 2.0 TB at 89 % full, mostly colleagues' data, and one 2-step PPO
arm writes 108 GB (16 GB of actor + critic weights per save, plus a 92 GB
`recover_checkpoint` overwritten in place). Check `df` on the fileset, not on `/`, which
is a 1 TB tmpfs and always looks empty.

The **pod is disposable**: its rootfs is tmpfs, there is no init system, background
processes die with the pod, and the platform may reclaim it. Nothing worth keeping may
live only on the pod -- everything goes to the workspace on GPFS. After a pod change run
`scripts/ailab/bootstrap.sh` (`--no-codex` on an evaluation-only worker): the workspace
survives, but the pueue daemon and anything else that was a process do not.

The second machine is the **dev machine** `science-agent` (dev root `/root/phai-dev`,
entered with `areal-ssh --on dev`): 6 cores, 13 GiB. It mounts the same GPFS and is the
only way out to the internet, but it is **not for heavy compute** — no training, no
evaluation sweeps, no `uv sync` of the CUDA extra.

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

| Path                                 | Contents                                                                                                |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| `Areal/`                             | Primary checkout on `codex/sao-math` (remote `alex`: the public GitHub fork)                            |
| `AReaL.git`                          | Bare repository: the common source every checkout here fetches from (WSL remote `ailab`)                |
| `_worktrees/<slug>/`                 | One worktree per branch; `<slug>` is the branch name with `/` → `-`                                     |
| `_artifacts/<slug>/<task>/`          | Task outputs: `BRIEF.md`, `logs/`, `REPORT.md`, evidence, run outputs (see below)                       |
| `_notes/`                            | Long-lived records that outlive any single task: backlog, grants, decision logs (see below)             |
| `bin/`                               | Workspace tools, installed from `Areal/scripts/ailab/`; each script's header says how to use it         |
| `home/`, `tmp/`                      | `HOME` of the dev tools (uv cache, `CODEX_HOME`), and `TMPDIR`                                          |
| `benchmark/`, `datasets/`, `models/` | Benchmark checkouts (τ²-bench, AgentNoiseBench), their data and model weights                           |
| `eval-runs/<date>-<name>/`           | One evaluation campaign per directory: **outputs only**; the harness is `Areal/scripts/benchmark/eval/` |
| `sglang-qwen38-serve/`               | The self-hosted SGLang service on GPUs 4–7: `bin/serve.sh`, `serve.env`, state. Off limits              |

The `<slug>` for the primary checkout (`Areal/`) is derived from its branch name, e.g.
`codex-sao-math` — not `main`.

`bin/` holds the binaries that must survive a pod change (`uv`, `uvx`, `pueue`,
`pueued`) plus the tooling `scripts/ailab/install.sh` copies in; `bootstrap.sh` runs
that install and starts the pueue daemon. `codex` (0.170.0) is already on `PATH` as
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

- **Code arrives by git, it is not edited over SSH.** `AReaL.git` next to the checkout
  is a bare repository and the common source for every checkout here; WSL has it as
  remote `ailab`. The flow is `git push ailab <branch>` in WSL, then
  `git fetch ailab && git merge --ff-only ailab/<branch>` here. Both sides are shallow
  clones, so the bare repository has `receive.shallowUpdate true`. The one exception is
  a Codex task dispatched with `bin/dispatch.sh`, which edits inside its own worktree
  and leaves the result uncommitted for review.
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
  only `.venv/bin/python` works — rebuild it before relying on AReaL's own launchers.
- **Rebuild with the fork's extra, `uv sync --locked --extra sao-math --group dev`**
  (what `scripts/sao/bootstrap_env.sh` runs), not upstream's `--extra cuda`. ADR 0008
  trains the FSDP actor and critic with `flash_attention_2`, and only `sao-math` carries
  the prebuilt `flash-attn` 2.8.3 wheel. A `--extra cuda` venv leaves `flash-attn-4`
  (which ships `flash_attn/cute` and nothing else) owning the `flash_attn` name, so
  transformers' lazy `from flash_attn import flash_attn_func` raises `ImportError` the
  moment the first FSDP engine initialises — the 2026-11-22 selfcheck smoke died there.
  AReaL passes `cu_seq_lens_*` with `attention_mask=None`, so `attn_impl: sdpa` is not a
  workaround: it would attend across packed-episode boundaries and train on silently
  wrong attention instead of failing.

## GPUs

The cards are local to the pod and **shared**: on the current four-H200 pod all four
were carrying ~120 GiB of a colleague's SGLang service on 2026-11-19. That Qwen3.8-27B
service is another project's; do not stop or reconfigure it to free a card unless the
user says so. **Read `/usr/bin/nvidia-smi` and claim only what is actually free** -- a
run sized for four cards can find none, and `nvidia-smi` called without the real driver
directory on `LD_LIBRARY_PATH` prints nothing and exits 0 rather than failing. A GPU
run, GPU evaluation or paid API job needs the user's approval first (see the repository
`AGENTS.md`); Codex states in its REPORT what it would run, and Claude decides.

## Disk

The GPFS mount holding the workspace had ~1.38 TB free on 2026-11-19 and is shared with
colleagues' directories, so free space is not ours alone. The pod's own rootfs is tmpfs
and vanishes with the pod — never write data there. Check `df -h /root/phai-data` before
writing anything large; any script writing GB-scale output must stop below 40 GB free.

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
- **Set `AREAL_PORT_RANGE=10000:29999` for every AReaL run on this pod.** kube-proxy
  runs in IPVS mode and claims the whole Kubernetes NodePort range on the node-reachable
  addresses, while AReaL's default pool is `10000:32767` and overlaps it. The failure is
  silent: a worker Guard binds `0.0.0.0:<port>` and answers on `127.0.0.1`, but IPVS
  answers first on the host IP that `gethostip()` advertises and refuses the connection
  because the service has no backends, so `LocalScheduler._configure_worker` — which has
  no timeout — spins forever with no error in any log. Measured 2026-11-22 on
  `gpu-lg-cmc-h-h200-0111`: every IPVS service on the node addresses is in 30016..32736
  and none is below 30000. Check with
  `grep -E '^(TCP|UDP)' /proc/net/ip_vs | awk '{print $2}'` (addr:port in hex).
