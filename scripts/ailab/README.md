# AReaL workspace tools (AiLab SLE)

Tools for the AReaL workspace on the AiLab SLE GPU worker (`areal-ssh`, quota group
`llmagent_sle_gpu`) and the shared dev machine `zhangzhixia` (`areal-ssh --on dev`: 3
cores, 6.0 GiB cgroup RAM limit, the only machine with a route out). The workspace
itself is on GPFS at `/root/phai-data/lgx` — a symlink (owned by phai-relay) to
`/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs/lgx` — so it survives any pod or
dev host rebuild. The machine-side copy under `/root/phai-data/lgx/bin` is disposable;
this directory is the source and `install.sh` puts it back.

## What the machines can and cannot do (updated 2026-11-28)

| Item       | Result                                                                                                                                                                                                                                                                                                                                                   |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU worker | A disposable pod under account `shangjunlin`; its name lives only in `~/.ssh/config` (`areal-gpu`). Cores, RAM and card count change with the pod and the cards are shared, so they are not recorded here -- read them from `/usr/bin/nvidia-smi` and `bin/doctor.sh`. Rootfs is tmpfs and the platform may reclaim the pod: keep nothing of value on it |
| Drivers    | `/lib` and `/bin` point into the pod's shared rootfs, where 21 `libnvidia*`/`libcuda*` files and `nvidia-smi` are 0 bytes; the real driver is at `/usr/lib/x86_64-linux-gnu` (`bin/lib.sh` adds it to `LD_LIBRARY_PATH`). Call `/usr/bin/nvidia-smi`                                                                                                     |
| Network    | The worker reaches no public host and no platform proxy. When phai-relay's shared services are up on `$AREAL_DEV_DNS` (`zhangzhixia.shangjunlin.ailab-llmagent.svc.pjlab.local`), dependencies use Nexus `:18080` and egress uses relay `:23787` (`$AREAL_EGRESS_PROXY`). Dev exits via `:3128`                                                          |
| Models     | Self-hosted SGLang gateway `127.0.0.1:23000/v1` on the worker (bearer auth)                                                                                                                                                                                                                                                                              |
| Disk       | GPFS, shared with colleagues' directories. Free space moves and is not recorded here -- check `df -h /root/phai-data`; stop below the 40 GB floor                                                                                                                                                                                                        |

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
`install.sh`.

## Install and check

After every pod change, one command:

```bash
areal-ssh --raw 'cd /root/phai-data/lgx/Areal && scripts/ailab/bootstrap.sh'
```

`bootstrap.sh` checks the GPFS mount and the real NVIDIA driver, installs the pueue
config and starts the daemon (both gone with the old pod), then runs `install.sh` and
`doctor.sh`. It is idempotent. `--raw` is needed only before the first install, because
that is what puts `bin/lib.sh` on the machine; afterwards plain `areal-ssh` works.
`bootstrap.sh` and `install.sh` take no arguments and reject unexpected flags.

```bash
areal-ssh 'scripts/ailab/install.sh'   # tooling only, after editing scripts/ailab/
areal-ssh doctor.sh                    # before any long job
```

`uv` is installed in `home/.local/bin` (and `bin/`).

## Models

Nothing in this directory runs a model gateway. Shared dev-host services (CPA `:8317`,
Nexus `:18080`, egress relay `:23787`) are owned by phai-relay and reached from the
worker via `$AREAL_DEV_DNS` declared in `workspace.env`. The self-hosted SGLang service
is driven by `/root/phai-data/lgx/sglang-qwen38-serve/bin/serve.sh start|stop|status` on
the worker (settings in `serve.env`), which is the workspace's own state, not this
toolkit's.

## WSL entry points (`wsl/`, installed via `wsl/install-wsl.sh`)

`phai-ssh-h200` and `phai-wait` are the phai-relay project's general entry points. The
tools below are this project's: run `AReaL/scripts/ailab/wsl/install-wsl.sh` to install
them into `~/.local/bin` and sync `~/.config/areal-ailab/workspace.env`.

| Tool                                                                                                  | Use                                                                                                                               |
| ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `areal-ssh [--on gpu\|h200\|dev] [--deadline S] [--raw] 'cmd'`                                        | run a command with the workspace environment (`bin/lib.sh`); verifies landing + workspace, retries only connection-setup failures |
| `areal-wait [--on gpu\|h200\|dev] [--every S] [--max S] [--stall S] [--fail-on REGEX] pueue\|job ...` | inline Python probe over `areal-ssh`: waits for `pueue <id...>` (any group), `job <log>` (atomic `.rc`), or `job <branch> <task>` |

`--on gpu` (default, alias `--on h200`) targets the active H200 Pod
(`AREAL_GPU_HOST=phai-h200` from `workspace.env`, resolved via
`~/.ssh/config.d/phai-h200.conf` shared with `phai-relay`); `--on dev` targets the
legacy AiLab dev controller (`phai-ailab`). **When the dynamic H200 Pod is re-rented,
update only `~/.ssh/config.d/phai-h200.conf` (IP / Port / HostKeyAlias).**

### Landing checks

Before the remote command runs, in the same SSH session:

- Landing hostname check: verified when `AREAL_GPU_LANDING` / `AREAL_H200_LANDING` (for
  `gpu|h200`) or `AREAL_DEV_LANDING` / `AREAL_DEV_HOSTNAME` (for `dev`) is set. Mismatch
  exits **99**.
- Workspace check: `$AREAL_REMOTE_ROOT/Areal/.git` must exist, or the call exits **98**.

`areal-wait` stops immediately on 98/99, exits **4** on `--stall`, **5** on `--fail-on`,
**3** on `--max` timeout, and **2** after eight consecutive unknown polls.

```bash
areal-ssh 'pueue status'
areal-ssh 'pueue add -g cpu -- uv run pytest -q tests/test_x.py'
areal-wait pueue <id> --stall 600 --fail-on 'Traceback|CUDA out of memory'   # run_in_background
areal-wait job /path/to/run.log                                              # atomic run.log.rc receipt
areal-wait job codex/<topic> <task>                                          # legacy run-job.sh receipt
```

## Moving code between WSL and the workspace

The checkout's remote `alex` is the public GitHub fork. Both sides sync through the bare
repository `$D/AReaL.git` (WSL remote `ailab` =
`phai-ailab:/root/phai-data/lgx/AReaL.git`):

```bash
git push ailab codex/<topic>                                              # WSL
areal-ssh 'git fetch ailab && git merge --ff-only ailab/codex/<topic>'    # $D/Areal
```

Re-run `install.sh` (and `wsl/install-wsl.sh` on WSL when `wsl/` or `workspace.env`
changes) after editing `scripts/ailab/`; nothing re-runs them automatically.
