"""Transport to the Claude Managed Agents API on Amazon Bedrock.

`HttpTransport` signs every call with SigV4 (service ``bedrock``) and talks to
``https://bedrock.{region}.amazonaws.com/anthropic/v1``. The preview only accepts IAM *role*
credentials, so static IAM-user keys are refused here with a clear message instead of a 403 later.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx

API_VERSION = "2023-06-01"
API_BETA = "managed-agents-2026-04-01"


class ManagedAgentsError(RuntimeError):
    pass


class Transport(Protocol):
    def create_agent(self, body: dict[str, Any]) -> dict[str, Any]: ...
    def update_agent(self, agent_id: str, body: dict[str, Any]) -> dict[str, Any]: ...
    def list_agents(self) -> list[dict[str, Any]]: ...
    def create_session(self, body: dict[str, Any]) -> dict[str, Any]: ...
    def get_session(self, session_id: str) -> dict[str, Any]: ...
    def send_events(self, session_id: str, events: list[dict[str, Any]]) -> None: ...
    def stream_events(self, session_id: str, connected: threading.Event) -> Iterator[dict[str, Any]]: ...
    def close_stream(self, session_id: str) -> None: ...


def parse_sse(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
    """Yield JSON payloads from an SSE line stream (multi-line ``data:`` fields joined)."""
    data: list[str] = []
    for line in lines:
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif line == "" and data:
            payload = "\n".join(data)
            data = []
            if payload and payload != "[DONE]":
                yield json.loads(payload)
    if data and (payload := "\n".join(data)) != "[DONE]":
        yield json.loads(payload)


class HttpTransport:
    def __init__(
        self,
        region: str,
        profile: str | None = None,
        timeout: float = 60.0,
        http: httpx.Client | None = None,
        credentials: Any = None,
    ) -> None:
        import boto3

        self.region = region
        self.base = f"https://bedrock.{region}.amazonaws.com/anthropic/v1"
        creds = credentials or boto3.Session(profile_name=profile, region_name=region).get_credentials()
        if creds is None:
            raise ManagedAgentsError("no AWS credentials found")
        frozen = creds.get_frozen_credentials()
        if not frozen.token:
            raise ManagedAgentsError(
                "Managed Agents on Bedrock needs IAM role credentials (a session token); "
                "these look like IAM user access keys. Use a profile that assumes a role."
            )
        self._creds = creds
        self._http = http or httpx.Client(timeout=timeout)
        self._streams: dict[str, httpx.Response] = {}

    def _signed_headers(self, method: str, url: str, body: bytes | None) -> dict[str, str]:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        headers = {"anthropic-version": API_VERSION, "anthropic-beta": API_BETA}
        if body is not None:
            headers["content-type"] = "application/json"
        req = AWSRequest(method=method, url=url, data=body, headers=headers)
        SigV4Auth(self._creds.get_frozen_credentials(), "bedrock", self.region).add_auth(req)
        return dict(req.headers.items())

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        url = self.base + path
        raw = json.dumps(body).encode() if body is not None else None
        resp = self._http.request(method, url, content=raw, headers=self._signed_headers(method, url, raw))
        if resp.status_code >= 400:
            raise ManagedAgentsError(f"{method} {path} -> {resp.status_code}: {resp.text[:500]}")
        return resp.json() if resp.content else {}

    def create_agent(self, body: dict[str, Any]) -> dict[str, Any]:
        return dict(self._call("POST", "/agents", body))

    def update_agent(self, agent_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return dict(self._call("POST", f"/agents/{agent_id}", body))

    def list_agents(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page: str | None = None
        while True:
            data = self._call("GET", "/agents" + (f"?{urlencode({'page': page})}" if page else ""))
            out.extend(data.get("data", []))
            page = data.get("next_page")
            if not page:
                return out

    def create_session(self, body: dict[str, Any]) -> dict[str, Any]:
        return dict(self._call("POST", "/sessions", body))

    def get_session(self, session_id: str) -> dict[str, Any]:
        return dict(self._call("GET", f"/sessions/{session_id}"))

    def send_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        self._call("POST", f"/sessions/{session_id}/events", {"events": events})

    def stream_events(self, session_id: str, connected: threading.Event) -> Iterator[dict[str, Any]]:
        url = f"{self.base}/sessions/{session_id}/events/stream"
        headers = self._signed_headers("GET", url, None) | {"accept": "text/event-stream"}
        with self._http.stream("GET", url, headers=headers, timeout=httpx.Timeout(30.0, read=None)) as resp:
            if resp.status_code >= 400:
                resp.read()
                raise ManagedAgentsError(f"stream -> {resp.status_code}: {resp.text[:500]}")
            self._streams[session_id] = resp
            connected.set()
            try:
                yield from parse_sse(resp.iter_lines())
            except httpx.StreamClosed:
                return  # close_stream() closed it on purpose
            finally:
                self._streams.pop(session_id, None)

    def close_stream(self, session_id: str) -> None:
        """Close the HTTP response so the reader thread unblocks now, not at the next event."""
        resp = self._streams.pop(session_id, None)
        if resp is not None:
            resp.close()

    def close(self) -> None:
        for sid in list(self._streams):
            self.close_stream(sid)
        self._http.close()
