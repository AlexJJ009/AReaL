# Local patches for the benchmark checkouts

These patch the benchmark checkouts under `$AREAL_WORKSPACE_ROOT/benchmark/`, which are
not part of this repository. They are kept here so a run is reproducible on a fresh
workspace. Apply from the checkout root with `git apply`, and re-run the verification
noted below.

## `agentnoisebench-infra-error.patch`

Applies to `benchmark/agentnoisebench` (upstream `keven-cyber/agentnoisebench@d24517c`).

**Problem.** One bad model reply discarded a whole condition. Qwen3-4B on `telecom`
calls the user-side device tools it has no access to (`check_network_status`,
`check_apn_settings`, ...); SGLang drops the incomplete tool call, the assistant message
arrives with neither content nor tool calls, and `Message.validate()` raises
`ValueError`. The fork's `_run` logged it and then `raise e`, which propagated through
`executor.map` and threw away every simulation still in flight. `_save` only runs on
success, so those runs were never written. All 12 telecom conditions of the 2026-11-18
run exited 1 having saved only 2-4 of 15 tasks each, as did `retail/tool_induce` and
`retail/tool_redundant`.

**Fix**, backported from the official `tau2-bench` checkout next to it:

1. `TerminationReason.INFRASTRUCTURE_ERROR` plus a `SimulationRun.info` field for the
   error.
1. `_run` records and saves a failed `SimulationRun` instead of re-raising (no retry:
   our failure is deterministic at temperature 0, so retrying only burns time).
1. `to_df` tolerates `reward_info is None` (upstream `simulation.py:1703`).
1. `get_metrics_df` excludes those rows and warns with the count (upstream
   `agent_metrics.py:140-145`), so a serving failure cannot deflate the pass rate.
1. Removes a stray fork-local debug `print` in `compute_metrics` that dereferenced
   `reward_info` on a loop variable leaked from the previous loop.

**The trap in step 4.**
`df.termination_reason == TerminationReason.INFRASTRUCTURE_ERROR` on a pandas object
Series silently evaluates to **all-False** — the scalar comparison is `True`, the Series
comparison is not. It raises nothing and filters nothing, so the exclusion reads as
applied while the rows stay in. Compare on `.value` instead. Upstream
`agent_metrics.py:145` has the member-comparison form; check it before trusting it
there.

**Verification** (do not trust the code shape, make the number move):

```bash
# previously: exit 1, 4 of 15 simulations saved
RUN_DIR=$D/eval-runs/<run> SGLANG_ENDPOINT=... SGLANG_MODEL=... MODEL_ALIAS=... CONCURRENCY=5 \
  bash run-noisebench.sh telecom check others original 5 1
```

Expect exit 0, all 5 tasks present, some as `infrastructure_error`, and
`Excluding N infrastructure error simulation(s) from metrics.` in the log. On the 5-task
telecom check, `pass^1` must read 1/3 (the 3 evaluated runs), not 1/5 — 0.200 is the
unfiltered number and means step 4 is not firing.

**Reporting rule.** Infrastructure errors are excluded from pass rates and reported
separately as a count per condition. They are a property of the serving stack and the
agent's tool hallucination, not of the task, and they must never be folded into a reward
average.
