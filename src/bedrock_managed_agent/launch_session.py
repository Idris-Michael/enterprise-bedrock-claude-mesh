"""Pure builders for Claude Managed Agents on Bedrock request bodies.

Nothing here calls AWS. `build_run_manifest` is what `mesh plan` prints, what provisioning sends,
and what the tests pin, so the wire shapes live in one place.

Wire facts (AWS + Anthropic docs, 2026-12-04, preview API `managed-agents-2026-04-01`):
* agents: name, model (geo-prefixed inference profile id), system, tools, multiagent (coordinator only)
* sessions: agent (id), environment_id (AgentCore Runtime ARN); there is no environments API
* custom tools: {"type": "custom", name, description, input_schema}
* subagents: coordinator lists up to 20 {"type": "agent", "id": ...}; a subagent has no multiagent list
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "hermes_bedrock" / "config"
API_BETA = "managed-agents-2026-04-01"
SUBAGENT_ROLES = ("researcher", "builder", "critic")
MAX_SUBAGENTS = 20
_GEO_PREFIXED = re.compile(r"^(us|eu|apac|jp|au|ca|global)\.anthropic\.claude-[a-z0-9.\-]+$")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class EnterpriseAgentRunConfig:
    region: str
    model: str
    subagent_model: str
    runtime_arn: str = ""
    session_role_arn: str = ""
    gateway_arn: str = ""
    max_total_tokens: int = 200_000
    max_tool_rounds: int = 12
    max_cost_usd: float = 1.0
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> EnterpriseAgentRunConfig:
        env = dict(os.environ) if env is None else env

        def num(key: str) -> float | None:
            raw = env.get(key, "").strip()
            return float(raw) if raw else None

        return cls(
            region=env.get("AWS_REGION", "eu-west-2"),
            model=env.get("MESH_MODEL", "eu.anthropic.claude-sonnet-5-5"),
            subagent_model=env.get("MESH_SUBAGENT_MODEL", "eu.anthropic.claude-haiku-5-5"),
            runtime_arn=env.get("MESH_RUNTIME_ARN", ""),
            session_role_arn=env.get("MESH_SESSION_ROLE_ARN", ""),
            gateway_arn=env.get("MESH_GATEWAY_ARN", ""),
            max_total_tokens=int(env.get("MESH_MAX_TOTAL_TOKENS", "200000")),
            max_tool_rounds=int(env.get("MESH_MAX_TOOL_ROUNDS", "12")),
            max_cost_usd=float(env.get("MESH_MAX_COST_USD", "1.0")),
            price_input_per_mtok=num("MESH_PRICE_INPUT_PER_MTOK"),
            price_output_per_mtok=num("MESH_PRICE_OUTPUT_PER_MTOK"),
        )

    def validate(self, live: bool) -> None:
        for m in (self.model, self.subagent_model):
            if not _GEO_PREFIXED.match(m):
                hint = "e.g. eu.anthropic.claude-sonnet-5-5"
                raise ConfigError(f"model {m!r} must be a geo-prefixed inference profile id, {hint}")
        if self.max_total_tokens <= 0 or self.max_tool_rounds <= 0:
            raise ConfigError("budgets must be positive")
        if live and not self.runtime_arn.startswith("arn:aws:bedrock-agentcore:"):
            raise ConfigError("MESH_RUNTIME_ARN must be an AgentCore Runtime ARN for live sessions")


def load_yaml(name: str, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    data = yaml.safe_load((config_dir / name).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{name} must be a mapping")
    return data


def custom_tool(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "custom",
        "name": name,
        "description": spec["description"],
        "input_schema": spec["input_schema"],
    }


def agent_body(
    role: str, agents: dict[str, Any], tools: dict[str, Any], cfg: EnterpriseAgentRunConfig
) -> dict[str, Any]:
    spec = agents[role]
    model = cfg.model if spec["model_env"] == "MESH_MODEL" else cfg.subagent_model
    unknown = [t for t in spec["tools"] if t not in tools]
    if unknown:
        raise ConfigError(f"{role} references undefined tools {unknown}")
    return {
        "name": spec["name"],
        "model": model,
        "system": spec["system"].strip(),
        "tools": [custom_tool(t, tools[t]) for t in spec["tools"]],
    }


def build_run_manifest(
    cfg: EnterpriseAgentRunConfig,
    agent_ids: dict[str, str] | None = None,
    config_dir: Path = CONFIG_DIR,
) -> dict[str, Any]:
    """Every request body for one mesh: three subagents, the coordinator, and the session template."""
    agents = load_yaml("agents.yaml", config_dir)
    tools = load_yaml("tasks.yaml", config_dir)["tools"]
    ids = agent_ids or {r: f"<{r}-agent-id>" for r in SUBAGENT_ROLES} | {
        "coordinator": "<coordinator-agent-id>"
    }
    subagents = {role: agent_body(role, agents, tools, cfg) for role in SUBAGENT_ROLES}
    coordinator = agent_body("coordinator", agents, tools, cfg)
    members = [{"type": "agent", "id": ids[r]} for r in SUBAGENT_ROLES]
    if len(members) > MAX_SUBAGENTS:
        raise ConfigError("coordinator can list at most 20 agents")
    coordinator["multiagent"] = {"type": "coordinator", "agents": members}
    session = {"agent": ids["coordinator"], "environment_id": cfg.runtime_arn or "<agentcore-runtime-arn>"}
    return {
        "api_beta": API_BETA,
        "endpoint": f"https://bedrock.{cfg.region}.amazonaws.com/anthropic/v1",
        "subagents": subagents,
        "coordinator": coordinator,
        "session": session,
        "budgets": {
            "max_total_tokens": cfg.max_total_tokens,
            "max_tool_rounds": cfg.max_tool_rounds,
            "max_cost_usd": cfg.max_cost_usd,
        },
        "mutating_tools": sorted(n for n, s in tools.items() if s.get("mutating")),
    }
