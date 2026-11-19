# SPDX-License-Identifier: Apache-2.0

"""Dump each tau2 domain's agent system prompt and tool schemas to JSON.

The `lite` self-check variant replays an episode's own message list, which
means it must reproduce the system block and tool schemas the policy ran with
byte for byte -- that is what keeps the shared prefix cached and what lets the
model judge `verifiability`.  Those come from the tau2 registry, so they are
dumped once where tau2 is installed and read from the file everywhere else.

Requires `TAU2_DATA_DIR` to point at the pinned official data.  Example::

    TAU2_DATA_DIR=$D/datasets/tau2-data \\
      python scripts/tau2/dump_agent_context.py \\
        --domains airline retail telecom --output $D/selfcheck/agent-context.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def dump(domains: list[str]) -> dict[str, dict]:
    if not os.environ.get("TAU2_DATA_DIR"):
        raise SystemExit("set TAU2_DATA_DIR to the pinned official tau2 data")
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    from tau2.registry import registry

    out: dict[str, dict] = {}
    for domain in domains:
        env = registry.get_env_constructor(domain)()
        out[domain] = {
            "system_prompt": SYSTEM_PROMPT.format(
                domain_policy=env.get_policy(), agent_instruction=AGENT_INSTRUCTION
            ),
            "tools": [tool.openai_schema for tool in env.get_tools()],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    payload = dump(args.domains)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    for domain, context in payload.items():
        print(
            f"{domain}: {len(context['system_prompt'])} prompt chars, "
            f"{len(context['tools'])} tools"
        )
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
