"""Shared Bedrock Knowledge Base access for the mesh.

Three backends behind one `retrieve()` call:

* ``mcp``     - the awslabs ``bedrock-kb-retrieval-mcp-server`` over stdio: the same server Claude Code
                uses, so both surfaces read one KB through one tool.
* ``boto3``   - ``bedrock-agent-runtime.retrieve`` directly.
* ``fixture`` - the seed documents on disk, scored by term overlap. Only allowed in offline mode so a
                misconfigured live run fails instead of quietly answering from fixtures.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEED_DIR = Path(__file__).resolve().parents[3] / "infra" / "kb-seed-docs"
MCP_SERVER_PACKAGE = "awslabs.bedrock-kb-retrieval-mcp-server@1.1.3"
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "should",
        "the",
        "to",
        "us",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


class KBError(RuntimeError):
    """Retrieval failed or is misconfigured. Never swallowed: the caller decides what to tell the user."""


class KBUnconfiguredError(KBError):
    """A live backend was requested without the settings it needs."""


@dataclass(frozen=True)
class Citation:
    """One retrieved chunk. ``source`` is what the answer must cite."""

    source: str
    text: str
    score: float


def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9][a-z0-9.\-]*", text.lower()) if t not in _STOPWORDS}


def load_seed_chunks(seed_dir: Path = SEED_DIR) -> list[tuple[str, str]]:
    """Split each seed doc on ``## `` headings into (``file#slug``, text) chunks."""
    chunks: list[tuple[str, str]] = []
    for path in sorted(seed_dir.glob("*.md")):
        for block in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            heading, _, body = block.partition("\n")
            slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
            chunks.append((f"{path.name}#{slug}", f"{heading}. {body.strip()}"))
    return chunks


def fixture_retrieve(query: str, k: int = 3, min_score: float = 0.3) -> list[Citation]:
    """Term-overlap retrieval over the seed docs; score = share of query terms found in the chunk."""
    q = _terms(query)
    if not q:
        return []
    scored = []
    for source, text in load_seed_chunks():
        score = len(q & _terms(text)) / len(q)
        if score >= min_score:
            scored.append(Citation(source=source, text=text, score=round(score, 3)))
    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[:k]


def boto3_retrieve(query: str, kb_id: str, k: int = 3, client: Any = None) -> list[Citation]:
    """Bedrock Retrieve API. ``client`` is injectable for tests."""
    if client is None:
        import boto3

        client = boto3.Session(
            profile_name=os.environ.get("AWS_PROFILE") or None,
            region_name=os.environ.get("AWS_REGION") or None,
        ).client("bedrock-agent-runtime")
    try:
        resp = client.retrieve(
            knowledgeBaseId=kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}},
        )
    except Exception as exc:
        raise KBError(f"Bedrock Retrieve failed for KB {kb_id}: {exc}") from exc
    return [_citation_from_result(r) for r in resp.get("retrievalResults", [])]


def _citation_from_result(r: dict[str, Any]) -> Citation:
    """Retrieve results and the MCP server's documents share the content/location/score shape."""
    loc = r.get("location") or {}
    source = "unknown-source"
    if isinstance(loc, dict):
        for value in loc.values():
            if isinstance(value, dict) and value.get("uri"):
                source = str(value["uri"])
                break
            if isinstance(value, dict) and value.get("url"):
                source = str(value["url"])
                break
    content = r.get("content") or {}
    text = content.get("text", "") if isinstance(content, dict) else str(content)
    score = r.get("score")
    return Citation(source=source, text=text, score=float(score) if isinstance(score, int | float) else 0.0)


def parse_mcp_documents(raw: str) -> list[Citation]:
    """The awslabs server returns one JSON document per paragraph (content, location, score)."""
    out = []
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        try:
            out.append(_citation_from_result(json.loads(block)))
        except json.JSONDecodeError as exc:
            raise KBError(
                f"KB MCP server returned something other than JSON documents: {block[:120]!r}"
            ) from exc
    return out


async def _mcp_query(query: str, kb_id: str, k: int, env: dict[str, str]) -> str:
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    params = StdioServerParameters(command="uvx", args=[MCP_SERVER_PACKAGE], env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool(
            "QueryKnowledgeBases",
            {"query": query, "knowledge_base_id": kb_id, "number_of_results": k},
        )
        if result.is_error:
            raise KBError(f"QueryKnowledgeBases error: {result.content}")
        return "\n\n".join(getattr(c, "text", "") for c in result.content)


def mcp_retrieve(query: str, kb_id: str, k: int = 3) -> list[Citation]:
    keep = (
        "AWS_PROFILE",
        "AWS_REGION",
        "KB_INCLUSION_TAG_KEY",
        "BEDROCK_KB_RERANKING_ENABLED",
        "PATH",
        "SYSTEMROOT",
        "USERPROFILE",
        "HOME",
        "APPDATA",
        "LOCALAPPDATA",
    )
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env["FASTMCP_LOG_LEVEL"] = "ERROR"
    try:
        raw = asyncio.run(_mcp_query(query, kb_id, k, env))
    except KBError:
        raise
    except Exception as exc:
        raise KBError(f"KB MCP server call failed: {_root_cause(exc)}") from exc
    return parse_mcp_documents(raw)


def _root_cause(exc: BaseException) -> str:
    """anyio wraps server failures in ExceptionGroups; report the first real error."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


Retriever = Callable[[str, int], Sequence[Citation]]


def make_retriever(env: dict[str, str] | None = None) -> Retriever:
    """Pick the backend from settings. Raises KBUnconfiguredError rather than falling back silently."""
    env = dict(os.environ) if env is None else env
    backend = env.get("KB_BACKEND", "fixture")
    offline = env.get("MESH_OFFLINE", "0") == "1"
    if backend == "fixture":
        if not offline:
            raise KBUnconfiguredError("KB_BACKEND=fixture is only allowed with MESH_OFFLINE=1")
        return lambda q, k: fixture_retrieve(q, k)
    kb_id = env.get("BEDROCK_KB_ID", "")
    if not kb_id:
        raise KBUnconfiguredError(f"KB_BACKEND={backend} needs BEDROCK_KB_ID")
    if backend == "boto3":
        return lambda q, k: boto3_retrieve(q, kb_id, k)
    if backend == "mcp":
        return lambda q, k: mcp_retrieve(q, kb_id, k)
    raise KBUnconfiguredError(f"Unknown KB_BACKEND {backend!r} (fixture|boto3|mcp)")
