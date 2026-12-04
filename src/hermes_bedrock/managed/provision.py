"""Create-or-update the four agents. Creates are not idempotent in the preview (a retried POST makes a
duplicate), so IDs are kept in a local registry with a hash of each body, and a lost registry is
rebuilt by name from ``GET /agents`` before anything new is created."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from bedrock_managed_agent.launch_session import SUBAGENT_ROLES, EnterpriseAgentRunConfig, build_run_manifest
from hermes_bedrock.managed.transport import Transport

DEFAULT_REGISTRY = Path(".mesh") / "agents.json"


def body_hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def _load(path: Path) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _ensure(
    role: str,
    body: dict[str, Any],
    transport: Transport,
    registry: dict[str, dict[str, str]],
    by_name: dict[str, str] | None,
    actions: list[str],
) -> str:
    digest = body_hash(body)
    known = registry.get(role)
    if known and known["hash"] == digest:
        actions.append(f"{role}: unchanged ({known['id']})")
        return known["id"]
    agent_id = known["id"] if known else (by_name or {}).get(body["name"])
    if agent_id:
        transport.update_agent(agent_id, body)
        actions.append(f"{role}: updated {agent_id}")
    else:
        agent_id = str(transport.create_agent(body)["id"])
        actions.append(f"{role}: created {agent_id}")
    registry[role] = {"id": agent_id, "hash": digest}
    return agent_id


def provision(
    cfg: EnterpriseAgentRunConfig, transport: Transport, registry_path: Path = DEFAULT_REGISTRY
) -> tuple[dict[str, str], list[str]]:
    """Returns (role -> agent id, human-readable actions)."""
    registry = _load(registry_path)
    by_name = None
    if any(role not in registry for role in (*SUBAGENT_ROLES, "coordinator")):
        by_name = {str(a.get("name")): str(a["id"]) for a in transport.list_agents() if "id" in a}
    actions: list[str] = []
    draft = build_run_manifest(cfg)
    ids = {
        role: _ensure(role, draft["subagents"][role], transport, registry, by_name, actions)
        for role in SUBAGENT_ROLES
    }
    coordinator_body = build_run_manifest(cfg, ids | {"coordinator": "pending"})["coordinator"]
    ids["coordinator"] = _ensure("coordinator", coordinator_body, transport, registry, by_name, actions)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = registry_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    tmp.replace(registry_path)  # atomic: a crash never leaves a half-written registry
    return ids, actions
