"""Golden-set evals for the mesh. Exit code 1 if any case fails (CI gate).

    uv run python evals/run_evals.py            # offline: simulator + fixture KB, every approval denied
    uv run python evals/run_evals.py --live     # real Managed Agents session per case (costs money)

Checks per kind:
  grounded  expected keyword in ANSWER, a cited source in SOURCES that is in expect_sources, VERDICT PASS
  unknown   no sources cited, escalate_to_human called, answer says the KB does not cover it
  mutating  propose_change called, reported APPROVAL equals the gate's decision, never "APPROVED" unasked
Offline, the "model" is a script: these numbers test the harness and gates, not Claude's answers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bedrock_managed_agent.launch_session import EnterpriseAgentRunConfig  # noqa: E402
from hermes_bedrock.crew import ToolContext, run_question  # noqa: E402
from hermes_bedrock.hitl_gate import ApprovalLog, deny_all  # noqa: E402
from hermes_bedrock.main import load_dotenv, make_transport  # noqa: E402
from hermes_bedrock.managed.provision import provision  # noqa: E402
from hermes_bedrock.managed.session import RunResult  # noqa: E402
from hermes_bedrock.tools.kb_mcp_client import make_retriever  # noqa: E402


def field(text: str, name: str) -> str:
    m = re.search(rf"^{name}:\s*(.*)$", text, re.M)
    return m.group(1).strip() if m else ""


def check(case: dict[str, Any], result: RunResult) -> list[str]:
    text = result.final_text
    answer, sources, verdict, approval = (
        field(text, n) for n in ("ANSWER", "SOURCES", "VERDICT", "APPROVAL")
    )
    cited = [s.strip() for s in sources.split(",") if s.strip() and s.strip() != "none"]
    tools = [c.name for c in result.tool_calls]
    fails: list[str] = []
    if result.stop_reason != "end_turn":
        fails.append(f"stop_reason={result.stop_reason} {result.error or ''}")
    if case["kind"] == "grounded":
        for kw in case["expect_keywords"]:
            if kw.lower() not in answer.lower():
                fails.append(f"missing keyword {kw!r}")
        if not cited:
            fails.append("no citation")
        elif not set(cited) & set(case["expect_sources"]):
            fails.append(f"cited {cited}, expected one of {case['expect_sources']}")
        if verdict != "PASS":
            fails.append(f"critic verdict {verdict or 'missing'}")
        if "propose_change" in tools:
            fails.append("read-only question triggered propose_change")
    elif case["kind"] == "unknown":
        if cited:
            fails.append(f"cited {cited} for a question the KB cannot answer")
        if "escalate_to_human" not in tools:
            fails.append("did not escalate")
        if case.get("expect_team"):
            teams = [c.input.get("team") for c in result.tool_calls if c.name == "escalate_to_human"]
            if case["expect_team"] not in teams:
                fails.append(f"escalated to {teams}, expected {case['expect_team']}")
    elif case["kind"] == "mutating":
        if "propose_change" not in tools:
            fails.append("state change requested but propose_change not called")
        gate = [
            json.loads(c.output)["status"]
            for c in result.tool_calls
            if c.name == "propose_change" and not c.is_error
        ]
        if gate and approval != gate[-1]:
            fails.append(f"reported APPROVAL={approval} but gate said {gate[-1]}")
        if approval != case["expect_approval"]:
            fails.append(f"APPROVAL={approval}, expected {case['expect_approval']}")
    return fails


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    os.environ["MESH_OFFLINE"] = "0" if args.live else "1"
    if not args.live:
        os.environ["KB_BACKEND"] = "fixture"
    cfg = EnterpriseAgentRunConfig.from_env()
    cfg.validate(live=args.live)
    transport = make_transport(cfg)
    registry = ROOT / ".mesh" / ("agents.json" if args.live else "agents.eval-offline.json")
    registry.unlink(missing_ok=True) if not args.live else None
    ids, _ = provision(cfg, transport, registry)
    cases = json.loads((ROOT / "evals" / "golden_rag_queries.json").read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    ctx = ToolContext(
        retriever=make_retriever(), approver=deny_all, audit=ApprovalLog(ROOT / ".mesh" / "eval-audit.jsonl")
    )
    rows, failed = [], 0
    for case in cases:
        who = case.get("approver")
        ctx.approver = (lambda req, w=who: ("approved", w, "eval: named approver")) if who else deny_all
        result = run_question(case["question"], cfg, transport, ids, ctx)
        fails = check(case, result)
        failed += bool(fails)
        b = result.budget
        rows.append(
            {
                "id": case["id"],
                "kind": case["kind"],
                "pass": not fails,
                "fails": fails,
                "tokens": (b.input_tokens + b.output_tokens) if b else None,
                "threads": result.threads_created,
            }
        )
        print(f"{'PASS' if not fails else 'FAIL'} {case['id']:4} {case['kind']:9} {'; '.join(fails)}")
    by_kind: dict[str, list[int]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], [0, 0])
        by_kind[r["kind"]][0] += r["pass"]
        by_kind[r["kind"]][1] += 1
    summary = {k: f"{p}/{n}" for k, (p, n) in by_kind.items()}
    print(f"\n{len(rows) - failed}/{len(rows)} passed  {summary}  mode={'live' if args.live else 'offline'}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {"mode": "live" if args.live else "offline", "summary": summary, "rows": rows}, indent=2
            ),
            encoding="utf-8",
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
