# Architecture Standards (fictional company: Northwind Freight Ltd)

Version 3.2, owned by the Platform Architecture Board. Fictional content written for this demo.

## Approved model access

All production LLM traffic goes through Amazon Bedrock in eu-west-2 (London) using cross-region inference profiles with the `eu.` prefix, so prompts and completions stay inside EU regions. Direct calls to third-party model APIs from production workloads are not allowed. Development accounts may use `global.` profiles for capacity testing only.

## Agent runtime pattern

Long-running agents run as Claude Managed Agents on Bedrock with a coordinator agent and at most five subagents. Each session runs as a dedicated session role; the tool runner runs on AgentCore Runtime in the workload account. Agents must not hold long-lived credentials; external systems are reached through AgentCore Gateway, which holds the credentials.

## Knowledge base standard

There is one shared Bedrock Knowledge Base per business domain. Every knowledge base used by agents carries the tag `mcp-multirag-kb=true`. Answers produced from a knowledge base must cite the source document and section. Chunks are 300 tokens with 20 percent overlap. Re-indexing runs nightly at 02:00 UTC.

## Service tiers

Tier 1 services (customer-facing shipment tracking, billing) need 99.95 percent monthly availability, multi-AZ deployment and a tested runbook. Tier 2 services (internal reporting, agent tooling) need 99.5 percent. Agent workloads are Tier 2 unless the Architecture Board signs off a Tier 1 classification.

## Data residency

Customer personal data must stay in eu-west-1 or eu-west-2. Logs containing prompts are kept for 30 days in CloudWatch Logs with KMS encryption, then deleted. Model invocation logging to S3 is enabled in production accounts with a 90-day lifecycle rule.

## Change windows

Production changes to Tier 1 services happen Tuesday to Thursday, 10:00 to 16:00 UK time. Freeze periods are the last five working days of each quarter and 20 December to 3 January. Emergency changes need the on-call Engineering Manager plus one Architecture Board member.
