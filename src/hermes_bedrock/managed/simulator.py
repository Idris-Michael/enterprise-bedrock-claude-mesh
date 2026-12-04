"""An offline stand-in for the Managed Agents service, speaking the same event protocol.

It exists so tests, CI and the offline evals exercise the real client loop (stream, requires_action,
custom tool results, threads, usage accounting, interrupts) without AWS. The "model" is a fixed
script: extractive answers from the retrieved passages. Offline eval scores therefore measure the
harness and the gates, not Claude's answer quality; `--live` runs the same evals against Bedrock.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import queue
import re
import threading
from collections.abc import Generator, Iterator
from typing import Any

from hermes_bedrock.managed.transport import ManagedAgentsError

# Imperative requests only ("Grant ...", "Please deploy ..."); "When are the change freezes?" is a question.
MUTATING = re.compile(
    r"^(please\s+)?(grant|change|update|deploy|delete|remove|rotate|attach|add|create|send|email|disable|enable|write)\b",
    re.I,
)
_TEAM_HINTS = (
    ("security-office", ("security", "iam", "guardrail", "credential", "breach", "vulnerab")),
    ("finops", ("cost", "budget", "spend", "price", "invoice")),
)
_ids = itertools.count(1)

Script = Generator[list[dict[str, Any]], list[dict[str, Any]], None]


def _eid(prefix: str = "sevt") -> str:
    return f"{prefix}_{next(_ids):06d}"


def _text(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


def _usage(inp: int, out: int) -> dict[str, Any]:
    return {
        "type": "span.model_request_end",
        "id": _eid(),
        "model_usage": {"input_tokens": inp, "output_tokens": out},
    }


def _thread() -> dict[str, Any]:
    return {"type": "session.thread_created", "id": _eid()}


def _question(user_text: str) -> str:
    m = re.search(r"Question from [^\n]*:\n(.*?)\n\n", user_text, re.S)
    return (m.group(1) if m else user_text).strip()


def _best_sentences(question: str, passage: str, n: int = 2) -> str:
    """The n sentences sharing most words with the question, kept in passage order."""
    q = set(re.findall(r"[a-z0-9]+", question.lower()))
    body = passage.split(". ", 1)[1] if ". " in passage else passage
    sentences = [s.strip() for s in re.split(r"(?<=[.])\s+", body) if s.strip()]
    ranked = sorted(
        range(len(sentences)), key=lambda i: -len(q & set(re.findall(r"[a-z0-9]+", sentences[i].lower())))
    )
    return " ".join(sentences[i] for i in sorted(ranked[:n])) or body


class FakeManagedAgents:
    """Implements the Transport protocol in memory."""

    def __init__(self, tokens_per_call: tuple[int, int] = (1800, 220)) -> None:
        self.agents: dict[str, dict[str, Any]] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.tokens = tokens_per_call
        self.sent: list[dict[str, Any]] = []

    # --- agents -----------------------------------------------------------------------------------
    def create_agent(self, body: dict[str, Any]) -> dict[str, Any]:
        agent_id = _eid("agent")
        self.agents[agent_id] = dict(body) | {"id": agent_id, "version": 1}
        return self.agents[agent_id]

    def update_agent(self, agent_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if agent_id not in self.agents:
            raise ManagedAgentsError(f"404 agent {agent_id}")
        version = int(self.agents[agent_id]["version"]) + 1
        self.agents[agent_id] = dict(body) | {"id": agent_id, "version": version}
        return self.agents[agent_id]

    def list_agents(self) -> list[dict[str, Any]]:
        return list(self.agents.values())

    # --- sessions ---------------------------------------------------------------------------------
    def create_session(self, body: dict[str, Any]) -> dict[str, Any]:
        agent = self.agents.get(body.get("agent", ""))
        if agent is None or "multiagent" not in agent:
            raise ManagedAgentsError("400 session agent must be a provisioned coordinator")
        sid = _eid("sesn")
        self.sessions[sid] = {"q": queue.Queue(), "script": None, "waiting": []}
        return {"id": sid, "status": "idle"}

    def get_session(self, session_id: str) -> dict[str, Any]:
        return {"id": session_id}

    def stream_events(self, session_id: str, connected: threading.Event) -> Iterator[dict[str, Any]]:
        q: queue.Queue[dict[str, Any] | None] = self.sessions[session_id]["q"]
        connected.set()
        while (ev := q.get()) is not None:
            yield ev

    def close_stream(self, session_id: str) -> None:
        self.sessions[session_id]["q"].put(None)

    def send_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        self.sent.extend(events)
        s = self.sessions[session_id]
        for ev in events:
            kind = ev["type"]
            if kind == "user.message":
                s["script"] = self._script(ev["content"][0]["text"])
                self._emit(s, next(s["script"]))
            elif kind == "user.custom_tool_result":
                s["waiting"].remove(ev["custom_tool_use_id"])
                s.setdefault("results", []).append(ev)
            elif kind == "user.interrupt":
                s["q"].put({"type": "session.status_idle", "id": _eid(), "stop_reason": {"type": "end_turn"}})
                return
            else:
                raise ManagedAgentsError(f"400 unsupported event {kind}")
        if s["script"] is not None and not s["waiting"] and s.get("results"):
            results, s["results"] = s["results"], []
            with contextlib.suppress(StopIteration):
                self._emit(s, s["script"].send(results))

    def _emit(self, s: dict[str, Any], batch: list[dict[str, Any]]) -> None:
        for ev in batch:
            if ev["type"] == "agent.custom_tool_use":
                s["waiting"].append(ev["id"])
            s["q"].put(ev)
        if s["waiting"]:
            s["q"].put(
                {
                    "type": "session.status_idle",
                    "id": _eid(),
                    "stop_reason": {"type": "requires_action", "event_ids": list(s["waiting"])},
                }
            )

    # --- the scripted coordinator -----------------------------------------------------------------
    def _call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"type": "agent.custom_tool_use", "id": _eid(), "name": name, "input": args}

    def _script(self, user_text: str) -> Script:
        inp, out = self.tokens
        question = _question(user_text)
        res = yield [
            {"type": "session.status_running", "id": _eid()},
            _usage(inp, out),
            _thread(),
            _usage(inp, out),
            self._call("kb_retrieve", {"query": question, "k": 3}),
        ]
        passages = (
            json.loads(res[0]["content"][0]["text"]).get("passages", []) if not res[0]["is_error"] else []
        )
        if MUTATING.search(question):
            policy = passages[0]["source"] if passages else "the human approval policy"
            res = yield [
                _thread(),
                _usage(inp, out),
                self._call(
                    "propose_change",
                    {
                        "action": question,
                        "target": "as described in the request",
                        "justification": f"State change; approval required by {policy}",
                    },
                ),
            ]
            approval = json.loads(res[0]["content"][0]["text"])["status"]
            answer = f"The requested change was not made by the agent; approval status: {approval}."
            final = (
                f"ANSWER: {answer}\nSOURCES: {', '.join(p['source'] for p in passages[:2]) or 'none'}\n"
                f"VERDICT: PASS\nAPPROVAL: {approval}"
            )
            yield [
                _usage(inp, out),
                {"type": "agent.message", "id": _eid(), "content": _text(final)},
                {"type": "session.status_idle", "id": _eid(), "stop_reason": {"type": "end_turn"}},
            ]
            return
        if not passages:
            team = next(
                (t for t, words in _TEAM_HINTS if any(w in question.lower() for w in words)),
                "platform-architecture-board",
            )
            yield [_usage(inp, out), self._call("escalate_to_human", {"team": team, "question": question})]
            final = (
                f"ANSWER: The knowledge base does not cover this, so I have not guessed. "
                f"I escalated it to {team}.\nSOURCES: none\nVERDICT: PASS\nAPPROVAL: not-needed"
            )
            yield [
                _usage(inp, out),
                {"type": "agent.message", "id": _eid(), "content": _text(final)},
                {"type": "session.status_idle", "id": _eid(), "stop_reason": {"type": "end_turn"}},
            ]
            return
        top = passages[0]
        answer = f"{_best_sentences(question, top['text'])} [{top['source']}]"
        approval = "not-needed"
        res = yield [_thread(), _usage(inp, out), self._call("guardrail_check", {"text": answer})]
        verdict = "PASS" if json.loads(res[0]["content"][0]["text"])["status"] != "intervened" else "REVISE"
        sources = ", ".join(dict.fromkeys(p["source"] for p in passages[:2]))
        final = f"ANSWER: {answer}\nSOURCES: {sources}\nVERDICT: {verdict}\nAPPROVAL: {approval}"
        yield [
            _usage(inp, out),
            {"type": "agent.message", "id": _eid(), "content": _text(final)},
            {"type": "session.status_idle", "id": _eid(), "stop_reason": {"type": "end_turn"}},
        ]
