"""The Hermes crew on Claude Managed Agents: a coordinator delegating to Researcher, Builder and
Gauntlet Critic subagents. This module owns the client side of the custom tools, which is where the
shared KB lookup, the guardrail and the human approval gate run."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bedrock_managed_agent.launch_session import EnterpriseAgentRunConfig, load_yaml
from hermes_bedrock.hitl_gate import ApprovalLog, ApprovalRequest, Approver, request_human_approval
from hermes_bedrock.managed.session import Budget, RunResult, SessionRunner, ToolHandler
from hermes_bedrock.managed.transport import Transport
from hermes_bedrock.tools.bedrock_guardrails_tool import check_guardrail
from hermes_bedrock.tools.kb_mcp_client import Retriever

AUDIT_PATH = Path(".mesh") / "audit.jsonl"


@dataclass
class ToolContext:
    retriever: Retriever
    approver: Approver | None = None
    guardrail_id: str = ""
    guardrail_version: str = "DRAFT"
    audit: ApprovalLog = field(default_factory=lambda: ApprovalLog(AUDIT_PATH))
    escalations: list[dict[str, str]] = field(default_factory=list)


def build_handlers(ctx: ToolContext) -> dict[str, ToolHandler]:
    def kb_retrieve(args: dict[str, Any]) -> str:
        k = max(1, min(int(args.get("k", 3)), 5))
        hits = ctx.retriever(str(args["query"]), k)
        if not hits:
            return json.dumps({"passages": [], "note": "no relevant passages"})
        return json.dumps(
            {"passages": [{"source": h.source, "text": h.text, "score": h.score} for h in hits]}
        )

    def guardrail_check(args: dict[str, Any]) -> str:
        res = check_guardrail(str(args["text"]), "OUTPUT", ctx.guardrail_id, ctx.guardrail_version)
        return json.dumps({"status": res.status, "detail": res.detail})

    def propose_change(args: dict[str, Any]) -> str:
        req = ApprovalRequest(
            action=str(args["action"]),
            target=str(args["target"]),
            justification=str(args["justification"]),
            requested_by="mesh-builder",
        )
        decision = request_human_approval(req, ctx.approver, ctx.audit)
        status = "APPROVED" if decision.approved else "REJECTED"
        # Even when approved this repo executes nothing: the approval record is the hand-off to a
        # change pipeline, which is out of scope for the demo.
        return json.dumps(
            {
                "status": status,
                "request_id": req.request_id,
                "approver": decision.approver,
                "reason": decision.reason,
                "executed": False,
            }
        )

    def escalate_to_human(args: dict[str, Any]) -> str:
        item = {"team": str(args["team"]), "question": str(args["question"])}
        ctx.escalations.append(item)
        ctx.audit.append("escalation", dict(item))
        return json.dumps({"status": "QUEUED", **item})

    return {
        "kb_retrieve": kb_retrieve,
        "guardrail_check": guardrail_check,
        "propose_change": propose_change,
        "escalate_to_human": escalate_to_human,
    }


def render_task(question: str, requester: str = "an engineer") -> str:
    template = str(load_yaml("tasks.yaml")["task"]["template"])
    return template.format(question=question.strip(), requester=requester)


def make_budget(cfg: EnterpriseAgentRunConfig) -> Budget:
    return Budget(
        cfg.max_total_tokens,
        cfg.max_tool_rounds,
        cfg.max_cost_usd,
        cfg.price_input_per_mtok,
        cfg.price_output_per_mtok,
    )


def run_question(
    question: str,
    cfg: EnterpriseAgentRunConfig,
    transport: Transport,
    agent_ids: dict[str, str],
    ctx: ToolContext,
) -> RunResult:
    runner = SessionRunner(transport, build_handlers(ctx), make_budget(cfg))
    return runner.run(agent_ids["coordinator"], cfg.runtime_arn or "offline-runtime", render_task(question))


def context_from_env(retriever: Retriever, approver: Approver | None = None) -> ToolContext:
    return ToolContext(
        retriever=retriever,
        approver=approver,
        guardrail_id=os.environ.get("BEDROCK_GUARDRAIL_ID", ""),
        guardrail_version=os.environ.get("BEDROCK_GUARDRAIL_VERSION", "DRAFT"),
    )
