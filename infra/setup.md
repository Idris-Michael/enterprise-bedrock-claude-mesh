# Live setup (one AWS account, eu-west-2)

Everything below costs money except IAM. Do it in a sandbox account and tear it down after.

1. **Model access**: enable the Claude Sonnet 5.5 and Haiku 5.5 models in Bedrock for eu-west-2. If you switch to a Fable model, the account data-retention mode must first be set to `aws_review` (account-wide; read the AWS page before doing this).
2. **Tool-runner runtime**: follow AWS's *Account setup* page for Claude Managed Agents (https://docs.aws.amazon.com/bedrock/latest/userguide/claude-managed-agents-bedrock-account-setup.html) to create the AgentCore Runtime (platform V2) that hosts the tool runner, with its `CmaToolRunnerRuntimeRole`. Put its ARN in `MESH_RUNTIME_ARN`. The runtime, its ECR repository and every API call must be in the same region.
3. **Session role**: create `mesh-session-role` from `infra/iam/mesh-session-role.json` (trust policy, the `ManagedAgentsExecutionRole=enabled` tag, permissions). Replace `${ACCOUNT_ID}`, `${REGION}`, `${RUNTIME_ID}`.
4. **Caller role**: create a role with `infra/iam/bedrock-agent-least-privilege.json` and a CLI profile that assumes it (`role_arn` + `source_profile`, or SSO). IAM-user keys are refused by the service.
5. **Knowledge base** (optional; the fixture KB is used otherwise): create a Bedrock KB over `infra/kb-seed-docs/`, tag it `mcp-multirag-kb=true`, set `BEDROCK_KB_ID` and `KB_BACKEND=mcp`. A KB needs a vector store (OpenSearch Serverless or S3 Vectors), which has its own running cost: delete it after the run.
6. **Guardrail** (optional): create one, set `BEDROCK_GUARDRAIL_ID` / `BEDROCK_GUARDRAIL_VERSION`.
7. Copy `.env.example` to `.env`, set `MESH_OFFLINE=0`, keep `MESH_MAX_COST_USD=1.00` and fill the two price variables from the Bedrock pricing page so the cost stop is active.
8. `uv run mesh provision`, then `uv run mesh ask "..."`, then `uv run python evals/run_evals.py --live --out bench/live-evals.json`.

Teardown: archive the four agents (`POST /agents/{id}/archive`; agents cannot be deleted in the preview), delete the runtime, KB, vector store and guardrail.
