# System topology

```mermaid
flowchart LR
    subgraph Dev["Engineer's machine"]
        CC["Claude Code<br/>(CLAUDE_CODE_USE_BEDROCK=1)"]
        MESH["mesh CLI<br/>session loop + custom tools"]
        MCPS["awslabs bedrock-kb-retrieval<br/>MCP server (stdio)"]
        GATE["hitl_gate<br/>named human approval"]
        AUDIT[(".mesh/audit.jsonl")]
    end

    subgraph AWS["AWS account, eu-west-2"]
        subgraph CMA["Claude Managed Agents (preview)"]
            COORD["mesh-coordinator"]
            R["mesh-researcher"]
            B["mesh-builder"]
            C["mesh-critic"]
        end
        RT["AgentCore Runtime<br/>(tool runner, environment_id)"]
        KB[("Bedrock Knowledge Base<br/>tag mcp-multirag-kb=true")]
        GR["Bedrock Guardrail"]
        GW["AgentCore Gateway<br/>(optional, production)"]
    end

    CC -- "MCP: QueryKnowledgeBases" --> MCPS
    MESH -- "kb_retrieve (KB_BACKEND=mcp)" --> MCPS
    MCPS -- "Retrieve" --> KB
    MESH -- "SigV4: POST /sessions, events, SSE stream" --> COORD
    COORD -- "multiagent: coordinator" --> R & B & C
    R -. "agent.custom_tool_use kb_retrieve" .-> MESH
    B -. "agent.custom_tool_use propose_change" .-> MESH
    C -. "agent.custom_tool_use guardrail_check" .-> MESH
    MESH --> GATE --> AUDIT
    MESH -- "ApplyGuardrail" --> GR
    COORD --- RT
    COORD -. "mcp_toolset (only via gateway)" .-> GW
```

## One knowledge base, two surfaces

| Surface | How it reaches the KB | Who decides what to ask |
|---|---|---|
| Claude Code on Bedrock | `QueryKnowledgeBases` on the awslabs MCP server (`mcp/claude-code-mcp.json.example`) | the engineer, interactively |
| Managed Agents mesh | researcher calls the custom tool `kb_retrieve`; the `mesh` client runs it through the same MCP server (`KB_BACKEND=mcp`) or `Retrieve` (`KB_BACKEND=boto3`) | the coordinator, per session |

Both read the same KB with the same tag filter, so an answer in the terminal and an answer from the agents cite the same documents.

## Why custom tools instead of MCP on the agents

On Bedrock, Managed Agents accept MCP servers only through an AgentCore Gateway, and Knowledge Bases are not a native agent attachment. Custom tools pause the session (`session.status_idle` with `stop_reason.type = requires_action`) and wait for this client to answer with `user.custom_tool_result`. That pause is where the KB lookup, the guardrail and the human approval gate run, inside code we test, with an audit log we own. The gateway route is described in `preview-and-governance-notes.md` for teams that want the tools hosted.

## Session loop

1. `POST /sessions` with the coordinator ID and the AgentCore Runtime ARN.
2. Open `GET /sessions/{id}/events/stream` (SSE) on a background thread, then send `user.message`.
3. On `agent.custom_tool_use`, remember the call; on `session.status_idle` + `requires_action`, run the listed calls and post one `user.custom_tool_result` per call.
4. Count `span.model_request_end.model_usage` tokens and tool rounds; past a ceiling, send `user.interrupt` and stop.
5. Finish on `session.status_idle` with `end_turn`; the coordinator's last `agent.message` is the answer.
