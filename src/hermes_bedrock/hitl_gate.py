"""Human-in-the-loop gate for every state-changing action an agent proposes.

The Managed Agents preview has no approval primitive for custom tools, so the gate sits in the client
that executes them: the agent can *propose* a change, only a named human can let it through.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

APPROVAL_TTL = timedelta(hours=24)
Decision = Literal["approved", "rejected"]


@dataclass(frozen=True)
class ApprovalRequest:
    action: str
    target: str
    justification: str
    requested_by: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True)
class ApprovalDecision:
    request_id: str
    decision: Decision
    approver: str
    reason: str
    decided_at: str

    @property
    def approved(self) -> bool:
        return self.decision == "approved"


Approver = Callable[[ApprovalRequest], tuple[Decision, str, str]]
"""Returns (decision, approver name, reason)."""


def terminal_approver(req: ApprovalRequest) -> tuple[Decision, str, str]:
    print(f"\n[APPROVAL NEEDED] {req.action} -> {req.target}\n  why: {req.justification}")
    name = input("  your name (blank = reject): ").strip()
    if not name:
        return "rejected", "nobody", "no approver identified"
    answer = input("  approve? [y/N]: ").strip().lower()
    return ("approved", name, "approved at terminal") if answer == "y" else ("rejected", name, "rejected")


def deny_all(req: ApprovalRequest) -> tuple[Decision, str, str]:
    return "rejected", "auto-deny", "MESH_AUTO_DENY=1 (CI / unattended run)"


def default_approver() -> Approver:
    return deny_all if os.environ.get("MESH_AUTO_DENY", "0") == "1" else terminal_approver


class ApprovalLog:
    """Append-only JSONL audit of requests and decisions."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, kind: str, record: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": kind, **record}) + "\n")


_NOT_A_PERSON = {"", "none", "nobody", "auto-deny", "system", "admin", "root", "agent", "bot"}


def is_named_human(who: str, requested_by: str) -> bool:
    name = who.strip().casefold()
    return (
        name not in _NOT_A_PERSON and name != requested_by.strip().casefold() and not name.startswith("mesh-")
    )


def request_human_approval(
    req: ApprovalRequest, approver: Approver | None = None, log: ApprovalLog | None = None
) -> ApprovalDecision:
    """Block until a human decides. A decision without a named approver is always a rejection."""
    approver = approver or default_approver()
    if log:
        log.append("request", asdict(req))
    decision, who, reason = approver(req)
    if decision == "approved" and not is_named_human(who, req.requested_by):
        decision, reason = "rejected", "approval needs a named person other than the requester"
    result = ApprovalDecision(req.request_id, decision, who, reason, datetime.now(UTC).isoformat())
    if log:
        log.append("decision", asdict(result))
    return result


def is_expired(decision: ApprovalDecision, now: datetime | None = None) -> bool:
    now = now or datetime.now(UTC)
    return now - datetime.fromisoformat(decision.decided_at) > APPROVAL_TTL
