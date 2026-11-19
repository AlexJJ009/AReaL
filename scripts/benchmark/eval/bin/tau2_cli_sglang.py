"""Official τ²-bench CLI with the NL-assertions judge pointed at a local endpoint.

tau2 1.0.1 hardcodes the judge model (`DEFAULT_LLM_NL_ASSERTIONS = "gpt-4.1-2025-04-14"`,
tau2/config.py) and offers no CLI flag for it, so a plain `tau2 run` sends the judge calls
to OpenAI. AReaL's own runner solves this by rebinding the name in
tau2.evaluator.evaluator_nl_assertions (examples/tau2/agent.py:389); this wrapper does the
same for the standalone CLI.

Env:
  TAU2_JUDGE_MODEL  litellm model id for the judge (required)
  TAU2_JUDGE_ARGS   optional JSON merged into the judge's completion kwargs
The agent/user LLMs keep coming from the CLI flags.
"""

import json
import os
import sys

from tau2.evaluator import evaluator_nl_assertions as nl

judge = os.environ.get("TAU2_JUDGE_MODEL")
if not judge:
    sys.exit("TAU2_JUDGE_MODEL is required")
args = {"temperature": 0.0}
args.update(json.loads(os.environ.get("TAU2_JUDGE_ARGS", "{}")))
nl.DEFAULT_LLM_NL_ASSERTIONS = judge
nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = args
print(f"[wrapper] NL-assertions judge -> {judge} args={sorted(args)}", flush=True)

from tau2.cli import main  # noqa: E402  (import after the rebind)

main()
