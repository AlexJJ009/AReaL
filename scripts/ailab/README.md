# AReaL workspace tools (AiLab SLE)

Tools for the AReaL workspace on the AiLab SLE GPU worker (`areal-ssh`, quota group
`llmagent_sle_gpu`) and the shared dev machine `zhangzhixia` (`areal-ssh --on dev`: 3
cores, 6.0 GiB cgroup RAM limit, the only machine with a route out). The workspace
itself is on GPFS at `/root/phai-data/lgx` — a symlink (owned by phai-relay) to
`/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs/lgx` — so it survives any pod or
dev host rebuild. The machine-side copy under `/root/phai-data/lgx/bin` is disposable;
this directory is the source and `install.sh` puts it back.

## What the machines can and cannot do (updated 2026-11-28)

| Item       | Result                                                                                                                                                                                                                                                                                          |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU worker | Pod `ws-ea43b9c5d0d0de2e-worker-tvcdn` (account `shangjunlin`, 128 CPU, 1024 GiB RAM, 8 × H200). Rootfs is tmpfs and the platform may reclaim the pod: keep nothing of value on it                                                                                                              |
| Drivers    | `/lib` and `/bin` point into the pod's shared rootfs, where 21 `libnvidia*`/`libcuda*` files and `nvidia-smi` are 0 bytes; the real driver is at `/usr/lib/x86_64-linux-gnu` (`bin/lib.sh` adds it to `LD_LIBRARY_PATH`). Call `/usr/bin/nvidia-smi`                                            |
| Network    | The worker reaches no public host and no platform proxy. When phai-relay's shared services are up on `$AREAL_DEV_DNS` (`zhangzhixia.shangjunlin.ailab-llmagent.svc.pjlab.local`), dependencies use Nexus `:18080` and egress uses relay `:23787` (`$AREAL_EGRESS_PROXY`). Dev exits via `:3128` |
| Models     | Self-hosted SGLang gateway `127.0.0.1:23000/v1` on the worker (bearer auth); remote Codex / CPA (`:8317`) is owned by phai-relay and disabled here (`--no-codex`)                                                                                                                               |
| Disk       | GPFS 4.0 TB (~989 GiB free as of 2026-11-28), shared with colleagues' directories. Stop below the 40 GB floor                                                                                                                                                                                   |

## Layout on the machine (`/root/phai-data/lgx`)

`Areal/` checkout (the primary working directory), `AReaL.git` (bare repo, WSL remote
`ailab`), `_worktrees/`, `_artifacts/`, `_notes/`, `bin/` (this directory), `home/`
(HOME, uv cache), `tmp/` (TMPDIR), plus the data this workspace accumulates:
`benchmark/`, `datasets/`, `models/`, `eval-runs/` and `sglang-qwen38-serve/`. The
machine-level agent rules are `AGENTS-workspace.md`, installed as
`/root/phai-data/lgx/AGENTS.md`. SSH lands in `Areal/` (the repo checkout), not the
parent directory.

The workspace root and dev-host topology are declared once, in `workspace.env`; both WSL
(`wsl/install-wsl.sh` → `~/.config/areal-ailab/workspace.env`) and machine-side scripts
read from it. Changing GPFS mounts means repointing `/root/phai-data`, and changing the
dev machine means editing `workspace.env` once and re-running `wsl/install-wsl.sh` +
`install.sh --no-codex`.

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

Nothing in this directory runs a model gateway. Shared dev-host services (CPA `:8317`,
Nexus `:18080`, egress relay `:23787`) are owned by phai-relay and reached from the
worker via `$AREAL_DEV_DNS` declared in `workspace.env`. The self-hosted SGLang service
is driven by `/root/phai-data/lgx/sglang-qwen38-serve/bin/serve.sh start|stop|status` on
the worker (settings in `serve.env`), which is the workspace's own state, not this
toolkit's.

## WSL entry points (`wsl/`, installed via `wsl/install-wsl.sh`)

`phai-ssh` and `phai-ssh-gpu` are the phai-relay project's general entry points to the
same two machines. The tools below are this project's: run
`AReaL/scripts/ailab/wsl/install-wsl.sh` to install them into `~/.local/bin` and sync
`~/.config/areal-ailab/workspace.env`.

| Tool                                                              | Use                                                                                                                           |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `areal-ssh [--on gpu\|dev] [--deadline S] [--raw] 'cmd'`          | run a command with the workspace environment (`bin/lib.sh`); verifies where it landed, retries only connection-setup failures |
| `areal-codex [--on …] <branch> <task> <brief> [session]`          | (currently unused; `--no-codex`) upload brief and start `bin/dispatch.sh` detached                                            |
| `areal-wait [--on …] [--every S] [--max S] codex\|job\|pueue ...` | poll `bin/check.sh` until the job ends; run it in the background                                                              |

`--on gpu` (the default) is the GPU worker, `--on dev` the dev machine; both mount this
workspace, so either can read and edit the checkout. The SSH hosts are the
`~/.ssh/config` entries `areal-gpu` and `phai-ailab` (override with `AREAL_GPU_HOST` /
`AREAL_DEV_HOST`, or `AREAL_SSH_HOST` for both); the remote workspace root and dev
hostname come from `workspace.env`. **When the platform gives us a different worker,
edit the `areal-gpu` entry's `User` and nothing else.**

### Landing checks

Before the remote command runs, in the same SSH session:

- `--on dev` requires the hostname to match `AREAL_DEV_HOSTNAME` (declared in
  `workspace.env`, currently `zhangzhixia`). The platform's HA selector has previously
  answered "backup" while the primary was healthy (2026-11-19); a mismatch exits **99**
  rather than reading or writing the wrong machine's state. Pin a pod for `--on gpu`
  with `AREAL_GPU_LANDING` when it matters; pods rotate and their id is already in the
  SSH user, so nothing is expected there by default.
- Both targets require `$AREAL_REMOTE_ROOT/Areal/.git` to exist, or the call exits
  **98**. A missing GPFS mount is what a wrong landing looks like in practice.

`areal-wait` stops immediately on 98/99 and tolerates eight consecutive "cannot tell"
polls before giving up, because a worktree being created and a broken job look the same
for one poll.

```bash
areal-ssh 'new-worktree.sh codex/<topic>'
areal-ssh 'pueue add -- uv run pytest -q tests/test_x.py'
areal-wait pueue <id>                                      # run_in_background
areal-ssh 'run-job.sh codex/<topic> <task> -- uv run pytest -q tests/test_x.py'
areal-wait job codex/<topic> <task>
```

## Moving code between WSL and the workspace

The checkout's remote `alex` is the public GitHub fork. Both sides sync through the bare
repository `$D/AReaL.git` (WSL remote `ailab` =
`phai-ailab:/root/phai-data/lgx/AReaL.git`):

```bash
git push ailab codex/<topic>                                              # WSL
areal-ssh 'git fetch ailab && git merge --ff-only ailab/codex/<topic>'    # $D/Areal
```

Re-run `install.sh --no-codex` (and `wsl/install-wsl.sh` on WSL when `wsl/` or
`workspace.env` changes) after editing `scripts/ailab/`; nothing re-runs them
automatically.
