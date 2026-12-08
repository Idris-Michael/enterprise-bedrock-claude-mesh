# enterprise-bedrock-claude-mesh

![Ecosystem: Enterprise (Bedrock / Azure / Copilot)](https://img.shields.io/badge/ecosystem-Enterprise%20%28Bedrock%20%2F%20Azure%20%2F%20Copilot%29-232F3E)

> **Sandbox mode:** Yes. `MESH_OFFLINE=1` (the default) uses an in-memory fake, so no AWS account is needed.

A coordinator agent and three subagents (Researcher, Builder, Gauntlet Critic) on **Claude Managed Agents for Amazon Bedrock**, reading the same Bedrock Knowledge Base that Claude Code reads over MCP. Every state change an agent proposes waits for a named human. A golden-set eval gates CI.

Built for a fictional company, Northwind Freight; the knowledge base is two short policy documents in `infra/kb-seed-docs/`.

> **Status.** Claude Managed Agents on Bedrock is in public preview (since 1 Dec 2026). The client is built against the documented preview API and tested against an in-memory simulator of that API. **It has not yet run against a live AWS account**, so this README contains no live latency, cost or answer-quality numbers. See [Results](#results).

## What it shows

- **Managed Agents coordinator → subagents.** `agents.yaml` defines four agents; `mesh provision` creates them with SigV4-signed calls to `bedrock.{region}.amazonaws.com/anthropic/v1`, wiring the coordinator's `multiagent` list to the three subagent IDs. Each subagent runs in its own thread of one session.
- **One KB, two surfaces.** Claude Code uses the awslabs `bedrock-kb-retrieval-mcp-server`; the agents' `kb_retrieve` tool is executed by this client through the same server (or the Retrieve API). With `KB_BACKEND=mcp` both go through the same server with the same tag filter (`mcp-multirag-kb`); the `boto3` backend queries the KB by ID with no tag filter.
- **Side effects only through code we own.** The agents get custom tools only (no bash, no file writes). A custom tool call pauses the session until this client answers, and that is where retrieval, the Bedrock guardrail and the approval gate run.
- **Human approval.** `propose_change` blocks on `hitl_gate`: an approval from a placeholder name or from the requesting agent counts as a rejection, every request and decision goes to an append-only audit log, and even an approved change is only recorded, never executed, by the agents. Decisions carry a timestamp and `is_expired()` (24 h) for the downstream change pipeline to check; nothing in this repo consumes approvals later.
- **Client-side truth.** The `APPROVAL:` line in the answer is rewritten from what the gate returned, and the Bedrock guardrail runs on the final answer in the client whether or not the critic called it.
- **Budgets the preview cannot enforce.** The preview refuses the `budget` field, so the client counts tokens and tool rounds from the event stream and sends `user.interrupt` at the ceiling.
- **Least-privilege IAM** in `infra/iam/`, with a test that fails on any service-wide wildcard.

## Architecture

```mermaid
flowchart LR
    CC["Claude Code on Bedrock"] -- MCP --> KBMCP["awslabs KB MCP server"]
    MESH["mesh client"] -- "kb_retrieve" --> KBMCP --> KB[("Bedrock KB")]
    MESH -- "SigV4 sessions + SSE" --> COORD["coordinator"]
    COORD --> R["researcher"] & B["builder"] & C["critic"]
    R -. custom tool .-> MESH
    B -. "propose_change" .-> GATE["human approval"] 
    C -. "guardrail_check" .-> GR["Bedrock Guardrail"]
```

Full diagram and the session loop: [architecture/system-topology.md](architecture/system-topology.md). Preview limits, what each one changed in the design, and what is still unverified: [architecture/preview-and-governance-notes.md](architecture/preview-and-governance-notes.md).

## Run it offline (no AWS account)

```bash
uv sync
cp .env.example .env            # MESH_OFFLINE=1 by default
uv run mesh plan                # every request body the live run would send
uv run mesh ask "Which AWS region must production LLM traffic use?"
MESH_AUTO_DENY=1 uv run mesh ask "Grant the reporting agent role bedrock:* on all models."
uv run mesh ask "What is our Kubernetes autoscaling policy for GPU nodes?"
uv run pytest                   # 46 tests, coverage gate 80%
uv run python evals/run_evals.py
```

Offline, `MESH_OFFLINE=1` swaps the HTTP transport for `FakeManagedAgents`, an in-memory service that speaks the same event protocol (threads, `agent.custom_tool_use`, `requires_action`, usage spans, interrupts). Its "model" is a fixed script that answers by extracting sentences from the retrieved passages. That keeps the real client loop, tools, gates and budgets under test without spending money; it says nothing about how well Claude answers.

Example (offline, approval answered at the terminal):

```text
$ uv run mesh ask "Deploy the new shipment tracking release to production now."
[APPROVAL NEEDED] Deploy the new shipment tracking release to production now. -> as described in the request
  why: State change; approval required by the human approval policy
  your name (blank = reject):
ANSWER: The requested change was not made by the agent; approval status: REJECTED.
SOURCES: none
VERDICT: PASS
APPROVAL: REJECTED
```

## Run it live

Follow [infra/setup.md](infra/setup.md): model access, the AgentCore Runtime that hosts the tool runner (sessions require one), a session role and a caller role (role credentials only: IAM-user keys get 403), optionally a real KB and guardrail. Then:

```bash
MESH_OFFLINE=0 uv run mesh provision
MESH_OFFLINE=0 uv run mesh ask "How long do human approvals stay valid?"
MESH_OFFLINE=0 uv run python evals/run_evals.py --live --out bench/live-evals.json
```

Claude Code joins the same KB with `mcp/claude-code-mcp.json.example` (copy to `.mcp.json`) and `CLAUDE_CODE_USE_BEDROCK=1` plus the model variables from `.env.example`.

## Evals

`evals/golden_rag_queries.json` has 21 cases: 12 grounded questions (answer must contain the expected fact and cite the right section, critic verdict PASS, no change proposed), 4 the KB cannot answer (no citations, escalation to the owning team) and 5 state-change requests (`propose_change` called, reported status equals the gate's decision; four denied, one approved by a named person). `run_evals.py` exits 1 on any failure.

## Results

| Run | Grounded | Unknown → escalate | Change → approval gate | Notes |
|---|---|---|---|---|
| Offline simulator (CI) | 12/12 | 4/4 | 5/5 | Measures the harness, not Claude. The first offline run scored 17/20; two failures were simulator heuristics (treating "change freeze" as a change request, a one-sentence extract) and one was the fixture retriever's threshold. All three were fixed in the simulator and retriever, not by editing the cases. |
| Live, Bedrock eu-west-2 | not run yet | | | Needs the AWS setup above. |

## Layout

```text
src/bedrock_managed_agent/launch_session.py   request bodies (agents, coordinator, session) - pure, tested
src/hermes_bedrock/managed/transport.py       SigV4 HTTP + SSE client for the preview API
src/hermes_bedrock/managed/session.py         session loop, custom tool dispatch, budgets, interrupts
src/hermes_bedrock/managed/provision.py       create-or-update agents without duplicates
src/hermes_bedrock/managed/simulator.py       offline service used by tests and offline evals
src/hermes_bedrock/crew.py                    tool handlers: KB, guardrail, approval, escalation
src/hermes_bedrock/hitl_gate.py               ApprovalRequest, request_human_approval, audit log
src/hermes_bedrock/tools/kb_mcp_client.py     KB backends: MCP server, Retrieve API, fixture
src/hermes_bedrock/tools/bedrock_guardrails_tool.py
src/hermes_bedrock/config/agents.yaml|tasks.yaml
infra/iam/  infra/kb-seed-docs/  infra/setup.md  mcp/  evals/  architecture/
```

## Known gaps

- If the event stream drops mid-session the client interrupts the session and fails; it does not reconnect and replay.
- Thread attribution of events (`session_thread_id`) is read defensively; the exact field is not documented for Bedrock and is checked in the live run.

## Cost and governance notes

- No management fee during the preview; you pay for model tokens and the AWS resources (runtime, KB vector store, guardrail).
- Ceilings per session: 200,000 tokens, 12 tool rounds, and a USD cap once list prices are set in `.env`.
- Preview caveats that matter for regulated data (session history in AWS-managed storage, no customer audit rights, no per-user isolation inside a project) are in the governance notes.

## Why not CrewAI

An earlier plan ran the three agents as a CrewAI crew calling Bedrock. Managed Agents replaces that: the agent loop, threads and tool runner are hosted, and this repo keeps only what has to stay in your hands (tools with side effects, approvals, budgets, evals).

MIT licence.
