"""Bedrock Guardrails check used by the Gauntlet Critic before an answer leaves the session."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

Status = Literal["passed", "intervened", "skipped"]


@dataclass(frozen=True)
class GuardrailResult:
    status: Status
    detail: str


def check_guardrail(
    text: str,
    source: Literal["INPUT", "OUTPUT"] = "OUTPUT",
    guardrail_id: str = "",
    guardrail_version: str = "DRAFT",
    client: Any = None,
) -> GuardrailResult:
    """Run ApplyGuardrail. With no guardrail configured the result says ``skipped`` - never ``passed``."""
    if not guardrail_id:
        return GuardrailResult("skipped", "BEDROCK_GUARDRAIL_ID not set; no guardrail was applied")
    if client is None:
        import boto3

        client = boto3.Session(
            profile_name=os.environ.get("AWS_PROFILE") or None,
            region_name=os.environ.get("AWS_REGION") or None,
        ).client("bedrock-runtime")
    resp = client.apply_guardrail(
        guardrailIdentifier=guardrail_id,
        guardrailVersion=guardrail_version,
        source=source,
        content=[{"text": {"text": text}}],
    )
    if resp.get("action") == "GUARDRAIL_INTERVENED":
        outputs = resp.get("outputs") or [{}]
        return GuardrailResult("intervened", str(outputs[0].get("text", "blocked by guardrail")))
    return GuardrailResult("passed", "no intervention")
