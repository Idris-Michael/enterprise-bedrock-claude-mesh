# Preview status and governance notes

## What is in preview

Claude Managed Agents for Amazon Bedrock entered **public preview on 1 December 2026**. It is built by Anthropic and run by AWS, governed as a Beta Service under the AWS Service Terms. The API version this repo targets is `anthropic-beta: managed-agents-2026-04-01` at `https://bedrock.{region}.amazonaws.com/anthropic/v1`. AWS says the API, IAM action names and endpoints can change before general availability.

Sources read on 4 December 2026:

- https://docs.aws.amazon.com/bedrock/latest/userguide/claude-managed-agents-bedrock.html (and the first-agent, account-setup, tools, limitations and API-reference pages)
- https://platform.claude.com/docs/en/managed-agents/amazon-bedrock
- https://claude.com/resources/articles/claude-managed-agents-for-amazon-bedrock

"Connected agents" is not a term in these docs. The feature used here is the **coordinator agent with subagents** (`"multiagent": {"type": "coordinator", ...}`).

## Preview limits that shaped the design

| Limit (Bedrock preview) | What this repo does |
|---|---|
| `budget` field refused | Token, tool-round and cost ceilings enforced in `SessionRunner`; breach sends `user.interrupt` |
| Creates are not idempotent | Local registry keyed by role with a body hash; lost registry rebuilt by name from `GET /agents` |
| MCP only through AgentCore Gateway; KBs not a native attachment | KB reached through a client-executed custom tool (same MCP server Claude Code uses) |
| No approval primitive for custom tools | `propose_change` is answered by `hitl_gate` only after a named human decides |
| Only the `coordinator` multi-agent type; a subagent cannot list subagents | Flat coordinator + three subagents |
| IAM role credentials only (IAM user → 403) | `HttpTransport` refuses credentials without a session token |
| No user isolation inside a project; no customer audit rights during preview | Use a dedicated account/project per environment; keep our own audit log |
| Session history and memory are stored in AWS-managed service storage | Do not put regulated personal data in prompts during the preview |
| `web_fetch` / `web_search` unavailable | Not needed; no built-in toolset is enabled at all |

## How a production deployment pairs the preview with controls

1. **IAM**: three roles. The caller (create/update agents and sessions, `iam:PassRole` only to the session role, explicit deny on `CreateAnthropicSessionConnection`), the session role (trusted by `bedrock.amazonaws.com`, tagged `ManagedAgentsExecutionRole=enabled`, `InvokeModel` on the two named inference profiles, `InvokeAgentRuntime` on one runtime) and the KB reader. Files in `infra/iam/`; a test fails on any service-wide wildcard.
2. **AgentCore Gateway** (optional): move `kb_retrieve` to a Lambda target behind a gateway, add `{"type": "aws_agentcore_gateway", ...}` to `mcp_servers` and an `mcp_toolset` with `permission_policy: always_ask` for anything that writes. The session role then also needs `bedrock-agentcore:InvokeGateway` (`infra/iam/agentcore-gateway-role.json`).
3. **CloudTrail**: management events for the agent and session APIs land in the central trail; correlate with the session IDs in `.mesh/audit.jsonl`.
4. **CloudWatch**: tool-runner logs from AgentCore Runtime; alarm on `session.error` counts and on budget interrupts.
5. **Evals**: `evals/run_evals.py` gates CI offline and is re-run with `--live` after any prompt, model or KB change.
6. **HITL**: every state change goes through `propose_change`; approval needs a named person, expires after 24 hours, and even an approval executes nothing in this repo: it is the hand-off record for a change pipeline.

## Not verified

- Exact `model_usage` field names on `span.model_request_end` (the client reads `input_tokens`, `cache_*_input_tokens`, `output_tokens` and ignores anything else).
- Whether the list-agents response is `{"data": [...], "next_page": ...}` on Bedrock (Anthropic's shape; used by `list_agents`).
- IAM action names beyond the four documented write actions; the caller policy uses `Get*Anthropic*` / `List*Anthropic*` read patterns for the rest.
- Whether subagent events other than blocking tool calls appear on the primary thread's stream.

These are checked in the live run; anything that differs is fixed in code and noted here.
