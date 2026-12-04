"""`mesh` CLI.

mesh plan                 print every request body (no AWS calls)
mesh provision            create/update the four agents
mesh ask "question"       run one session; MESH_OFFLINE=1 uses the in-memory simulator
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from bedrock_managed_agent.launch_session import EnterpriseAgentRunConfig, build_run_manifest
from hermes_bedrock.crew import context_from_env, run_question
from hermes_bedrock.managed.provision import DEFAULT_REGISTRY, provision
from hermes_bedrock.managed.session import RunResult
from hermes_bedrock.managed.simulator import FakeManagedAgents
from hermes_bedrock.managed.transport import HttpTransport, Transport
from hermes_bedrock.tools.kb_mcp_client import make_retriever


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())


def offline() -> bool:
    return os.environ.get("MESH_OFFLINE", "0") == "1"


def make_transport(cfg: EnterpriseAgentRunConfig) -> Transport:
    if offline():
        return FakeManagedAgents()
    return HttpTransport(cfg.region, os.environ.get("AWS_PROFILE") or None)


def summarise(result: RunResult) -> dict[str, object]:
    b = result.budget
    return {
        "session_id": result.session_id,
        "stop_reason": result.stop_reason,
        "error": result.error,
        "subagent_threads": result.threads_created,
        "tool_calls": [{"name": c.name, "is_error": c.is_error} for c in result.tool_calls],
        "tokens": {"input": b.input_tokens, "output": b.output_tokens} if b else None,
        "cost_usd_estimate": b.cost_usd if b else None,
    }


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="mesh")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("provision")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    cfg = EnterpriseAgentRunConfig.from_env()
    cfg.validate(live=not offline() and args.cmd == "ask")
    if args.cmd == "plan":
        print(json.dumps(build_run_manifest(cfg), indent=2))
        return 0

    transport = make_transport(cfg)
    registry = DEFAULT_REGISTRY if not offline() else Path(".mesh") / "agents.offline.json"
    if offline():
        registry.unlink(missing_ok=True)  # the simulator forgets agents between runs
    ids, actions = provision(cfg, transport, registry)
    if args.cmd == "provision":
        print("\n".join(actions))
        return 0

    result = run_question(args.question, cfg, transport, ids, context_from_env(make_retriever()))
    if args.json:
        print(json.dumps({"answer": result.final_text, **summarise(result)}, indent=2))
    else:
        print(result.final_text or "(no answer)")
        print("\n" + json.dumps(summarise(result), indent=2), file=sys.stderr)
    return 0 if result.stop_reason == "end_turn" else 2


if __name__ == "__main__":
    raise SystemExit(main())
