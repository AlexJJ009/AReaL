# AReaL workspace tools (AiLab SLE)

Tools for the AReaL workspace on the AiLab SLE GPU worker (`phai-ssh-gpu`: 128 CPU, 1.4
TiB RAM, 8 × H200, quota group `llmagent_sle_gpu`) and its dev machine `science-agent`
(`phai-ssh`: 6 cores, 13 GiB, the only machine with a route out). The workspace itself
is on GPFS at `/root/phai-data/lgx` — a symlink to
`/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs/lgx` — so it survives any pod. The
machine-side copy under `/root/phai-data/lgx/bin` is disposable; this directory is the
source and `install.sh` puts it back.

## What the machines can and cannot do (measured 2026-11-18)

| Item       | Result                                                                                                                                                                                                                                                                                 |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU worker | Pod `ws-f7d3b33ab4592aac-worker-79pg6` (`gpu-lg-cmc-h-h200-1745`), root, user namespaces permitted. Rootfs is tmpfs and the platform may reclaim the pod: keep nothing of value on it                                                                                                  |
| Drivers    | `/lib` and `/bin` point into the pod's shared rootfs, where 21 `libnvidia*`/`libcuda*` files and `nvidia-smi` are 0 bytes; the real driver (595.71.05) is at `/usr/lib/x86_64-linux-gnu` (`bin/lib.sh` adds it to `LD_LIBRARY_PATH`). Then 8 × 140 GiB                                 |
| GPUs       | 4–7 are held by the self-hosted SGLang service (Qwen3.8-27B-FP8); 0–3 are for training but shared — read `/usr/bin/nvidia-smi` before claiming a card                                                                                                                                  |
| Network    | The worker reaches no public host: dependencies through the dev machine's Nexus `:18080`, egress through its relay `:23787` (an HTTP proxy) — both at the dev machine's stable DNS name, not its pod IP. The dev machine exits via `httpproxy-headless.kubebrain.svc.pjlab.local:3128` |
| Models     | CPA on the dev machine, `…science-agent….svc.pjlab.local:8317/v1` from the worker; SGLang gateway `127.0.0.1:23000/v1` on the worker (bearer auth)                                                                                                                                     |
| Disk       | GPFS 1.0 TB, ~585 GB free, shared with colleagues' directories. Stop below the 40 GB floor                                                                                                                                                                                             |

## Layout on the machine (`/root/phai-data/lgx`)

`Areal/` checkout (the primary working directory), `_worktrees/`, `_artifacts/`,
`_notes/`, `bin/` (this directory), `home/` (HOME, uv cache,
`CODEX_HOME=home/.codex-cpa`), `tmp/` (TMPDIR), plus the data this workspace
accumulates: `benchmark/`, `datasets/`, `models/`, `eval-runs/` and
`sglang-qwen38-serve/` (the serving stack on GPUs 4–7, off limits). The machine-level
agent rules are `AGENTS-workspace.md`, installed as `/root/phai-data/lgx/AGENTS.md`. SSH
and Codex land in `Areal/` (the repo checkout), not the parent directory.

The workspace root is declared once, in `workspace.env`; everything else reads
`AREAL_WORKSPACE_ROOT` from it. Changing GPFS mounts means repointing the
`/root/phai-data` symlink, not editing scripts.

## Install and check

After every pod change, one command:

```bash
areal-ssh --raw 'cd /root/phai-data/lgx/Areal && scripts/ailab/bootstrap.sh --no-codex'
```

`bootstrap.sh` checks the GPFS mount and the real NVIDIA driver, installs the pueue
config and starts the daemon (both gone with the old pod), then runs `install.sh`, the
guard tests and `doctor.sh`. It is idempotent. `--raw` is needed only before the first
install, because that is what puts `bin/lib.sh` on the machine; afterwards plain
`areal-ssh` works. Drop `--no-codex` on a machine that will run Codex -- it then also
wants `home/.codex-cpa/config.toml`.

```bash
areal-ssh 'scripts/ailab/install.sh'   # tooling only, after editing scripts/ailab/
areal-ssh doctor.sh                    # before any long job
```

`install.sh` never overwrites an existing `home/.codex-cpa/config.toml`. The config sets
the CPA provider and keeps `*KEY*` out of the environment Codex's commands see; its
`base_url` must match the machine the job runs on (loopback on the dev machine, the dev
machine's DNS name from the worker). `uv` is installed in `home/.local/bin` (and
`bin/`); `codex` must be the whole standalone release directory, not a lone binary: the
binary starts, but every tool call then fails because `codex-code-mode-host` is missing,
and `doctor.sh` checks for it. Both machines already have `/usr/local/bin/codex`
(0.170.0) pointing into a colleague's read-only release directory, which satisfies that
check; a copy of our own belongs in `home/.local/lib/codex/` with a symlink in
`home/.local/bin`. The dispatch tooling under `bin/` is not installed as of 2026-11-18 —
run `install.sh` before using the dispatch path.

## Models

Nothing in this directory runs a model gateway. The CPA used by Codex runs on the dev
machine (`/root/phai-cpa`, port 8317) and is reached from the worker at
`http://science-agent.zhangzhixia-p.ailab-llmagent.svc.pjlab.local:8317/v1`; the DNS
name is stable, the pod IP is not. The SGLang service on GPUs 4–7 is driven by
`/root/phai-data/lgx/sglang-qwen38-serve/bin/serve.sh start|stop|status` on the worker
(settings in `serve.env`), which is the workspace's own state, not this toolkit's.

## WSL entry points (`wsl/`, installed in `~/.local/bin`)

`phai-ssh` and `phai-ssh-gpu` are the phai-relay project's general entry points to the
same two machines. The tools below are this project's: they add the AReaL workspace
environment and the job protocol on top of the same SSH route, and each project keeps
its own copy because the names and the working directory differ.

| Tool                                                       | Use                                                                                                                           |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `areal-ssh [--on gpu\|dev] [--deadline S] [--raw] 'cmd'`   | run a command with the workspace environment (`bin/lib.sh`); verifies where it landed, retries only connection-setup failures |
| `areal-codex [--on …] <branch> <task> <brief> [session]`   | upload the brief and start `bin/dispatch.sh` detached; the CPA key goes over SSH stdin                                        |
| `areal-wait [--on …] [--every S] [--max S] codex\|job ...` | poll `bin/check.sh` until the job ends; run it in the background                                                              |

`--on gpu` (the default) is the GPU worker, `--on dev` the dev machine; both mount this
workspace, so either can read and edit the checkout. The SSH hosts are the
`~/.ssh/config` entries `areal-gpu` and `phai-ailab` (override with `AREAL_GPU_HOST` /
`AREAL_DEV_HOST`, or `AREAL_SSH_HOST` for both); the remote workspace root defaults to
`/root/phai-data/lgx` (`AREAL_REMOTE_ROOT`). **When the platform gives us a different
worker, edit the `areal-gpu` entry's `User` and nothing else.**

### Landing checks

Before the remote command runs, in the same SSH session:

- `--on dev` requires the hostname to be `science-agent`. The platform's HA selector has
  answered "backup" while the primary was healthy, which silently lands calls on the
  stale `science-agent-bak` dev root; a mismatch exits **99** rather than reading or
  writing the wrong machine's state. Pin a pod for `--on gpu` with `AREAL_GPU_LANDING`
  when it matters; pods rotate and their id is already in the SSH user, so nothing is
  expected there by default.
- Both targets require `$AREAL_REMOTE_ROOT/Areal/.git` to exist, or the call exits
  **98**. A missing GPFS mount is what a wrong landing looks like in practice.

`areal-wait` stops immediately on 98/99 and tolerates eight consecutive "cannot tell"
polls before giving up, because a worktree being created and a broken job look the same
for one poll.

```bash
areal-ssh 'new-worktree.sh codex/<topic>'
areal-codex codex/<topic> <task> ./brief.md
areal-wait codex codex/<topic> <task>          # run_in_background
areal-ssh 'run-job.sh codex/<topic> <task> -- uv run pytest -q tests/test_x.py'
areal-wait job codex/<topic> <task>
```

## Moving code between WSL and the workspace

The checkout's remote `alex` is the public GitHub fork. The WSL clone also has the
remote `ailab` (`phai-gpu-dp4:/root/phai-data/lgx/Areal`), which is the workspace
checkout itself, so branches move with plain git:

```bash
git fetch ailab                                   # see what the workspace has
git push ailab <branch>:refs/heads/sync/<branch>  # hand a branch over
areal-ssh 'git -C "$REPO" merge --ff-only sync/<branch> && git -C "$REPO" branch -d sync/<branch>'
```

Pushing to the branch the workspace has checked out is refused by git, which is why the
hand-over goes through `sync/<branch>`. Re-run `install.sh` after changing anything in
`scripts/ailab/`; nothing re-runs it automatically.
