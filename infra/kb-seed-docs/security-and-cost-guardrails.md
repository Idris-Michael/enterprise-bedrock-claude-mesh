# Security, Cost and Escalation Guardrails (fictional company: Northwind Freight Ltd)

Version 2.4, owned by the Security Office and FinOps. Fictional content written for this demo.

## IAM least privilege

Agent roles may only call the Bedrock actions they need, scoped to named inference profiles and knowledge base ARNs. Wildcard actions such as `bedrock:*` or `iam:*` are forbidden in agent roles. `iam:PassRole` must carry an `iam:PassedToService` condition. Access keys for IAM users are not issued to agents; agents use role sessions only.

## Human approval policy

Any agent action that changes state needs explicit human approval before it runs. This covers IAM or configuration changes, deployments, data deletion, sending email or messages to customers, and writes to the CRM. The approver must be a named person, not a shared account. Approvals expire after 24 hours. A rejected action must not be retried without a new request.

## Escalation when knowledge is missing

If the knowledge base does not contain an answer, the agent must say so and escalate to the owning team rather than guess. Architecture questions go to the Platform Architecture Board channel. Security questions go to the Security Office queue with a 4-hour response target. Cost questions go to FinOps.

## Token and cost budgets

Each agent session has a hard ceiling of 200,000 tokens and 12 tool rounds. The monthly Bedrock budget for agent workloads is 4,000 GBP per business unit, with AWS Budgets alerts at 50, 80 and 100 percent. A session that hits its ceiling stops and reports partial results; it does not restart itself.

## Guardrails

Bedrock Guardrails with the `northwind-standard` policy are applied to user input and model output in production. The policy blocks personal data (UK National Insurance numbers, payment card numbers), prompt attacks, and denied topics covering legal and tax advice. Guardrail interventions are logged and reviewed weekly.

## Audit and evidence

CloudTrail is enabled in all regions with log file validation, delivered to the central security account. Every agent session ID, approval decision and tool call is written to an append-only audit log kept for 13 months. Quarterly access reviews cover every agent role.
