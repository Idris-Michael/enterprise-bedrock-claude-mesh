"""Run one Managed Agents session to completion, executing custom tools locally.

Loop: open the event stream, send the user turn, and every time the session goes idle with
``requires_action`` run the blocked ``agent.custom_tool_use`` calls and post ``user.custom_tool_result``
events. Budgets are enforced here because the Bedrock preview refuses the ``budget`` field:
exceeding tokens, tool rounds or cost sends ``user.interrupt`` and stops.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hermes_bedrock.managed.transport import ManagedAgentsError, Transport

ToolHandler = Callable[[dict[str, Any]], str]


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class Budget:
    max_total_tokens: int
    max_tool_rounds: int
    max_cost_usd: float
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    tool_rounds: int = 0

    @property
    def cost_usd(self) -> float | None:
        if self.price_input_per_mtok is None or self.price_output_per_mtok is None:
            return None
        return (
            self.input_tokens * self.price_input_per_mtok + self.output_tokens * self.price_output_per_mtok
        ) / 1e6

    def add_usage(self, usage: dict[str, Any]) -> None:
        self.input_tokens += sum(
            int(usage.get(k) or 0)
            for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        )
        self.output_tokens += int(usage.get("output_tokens") or 0)

    def check(self) -> None:
        total = self.input_tokens + self.output_tokens
        if total > self.max_total_tokens:
            raise BudgetExceededError(f"token ceiling {self.max_total_tokens} exceeded ({total})")
        if self.tool_rounds > self.max_tool_rounds:
            raise BudgetExceededError(f"tool-round ceiling {self.max_tool_rounds} exceeded")
        cost = self.cost_usd
        if cost is not None and cost > self.max_cost_usd:
            raise BudgetExceededError(f"cost ceiling ${self.max_cost_usd:.2f} exceeded (${cost:.4f})")


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool


@dataclass
class RunResult:
    session_id: str
    final_text: str
    stop_reason: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    threads_created: int = 0
    usage_events: int = 0
    budget: Budget | None = None
    error: str | None = None
    approval: str = ""  # set by the client from the approval gate, never from model text
    guardrail: str = ""  # passed | intervened | skipped, from the client's own check


def _text_of(event: dict[str, Any]) -> str:
    content = event.get("content") or []
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


class SessionRunner:
    def __init__(
        self,
        transport: Transport,
        handlers: dict[str, ToolHandler],
        budget: Budget,
        idle_timeout_s: float = 600.0,
        connect_timeout_s: float = 30.0,
    ) -> None:
        self.transport = transport
        self.handlers = handlers
        self.budget = budget
        # Measured from the last event, not including time spent in tool handlers (a human approval
        # can take longer than this); queue.get only starts timing once the handler has returned.
        self.idle_timeout_s = idle_timeout_s
        self.connect_timeout_s = connect_timeout_s

    def _pump(
        self,
        session_id: str,
        out: queue.Queue[dict[str, Any] | BaseException | None],
        connected: threading.Event,
    ) -> None:
        try:
            for event in self.transport.stream_events(session_id, connected):
                out.put(event)
        except BaseException as exc:  # surfaced to the caller thread, never swallowed
            out.put(exc)
        finally:
            connected.set()  # unblock run() if the stream failed before connecting
            out.put(None)

    def run(self, coordinator_id: str, environment_id: str, user_text: str) -> RunResult:
        session = self.transport.create_session({"agent": coordinator_id, "environment_id": environment_id})
        sid = str(session["id"])
        result = RunResult(session_id=sid, final_text="", stop_reason="", budget=self.budget)
        events: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue()
        connected = threading.Event()
        pump = threading.Thread(target=self._pump, args=(sid, events, connected), daemon=True)
        pump.start()
        pending: dict[str, dict[str, Any]] = {}
        subagent_threads: set[str] = set()
        finished = False
        try:
            # Send the user turn only once the stream is attached, so no early event can be missed.
            if not connected.wait(self.connect_timeout_s):
                raise ManagedAgentsError(f"session {sid}: event stream did not connect")
            self.transport.send_events(
                sid, [{"type": "user.message", "content": [{"type": "text", "text": user_text}]}]
            )
            while not finished:
                try:
                    item = events.get(timeout=self.idle_timeout_s)
                except queue.Empty as exc:
                    raise ManagedAgentsError(f"session {sid}: no event for {self.idle_timeout_s}s") from exc
                if item is None:
                    raise ManagedAgentsError(f"session {sid}: stream closed before the session finished")
                if isinstance(item, BaseException):
                    raise ManagedAgentsError(f"session {sid}: stream failed: {item}") from item
                finished = self._handle(item, sid, pending, subagent_threads, result)
        except BudgetExceededError as exc:
            result.stop_reason, result.error = "budget_exceeded", str(exc)
        finally:
            if not finished:
                self._interrupt(sid, result)
            self.transport.close_stream(sid)
        return result

    def _interrupt(self, sid: str, result: RunResult) -> None:
        """Stop a session we are abandoning so it does not keep running (and billing) server-side."""
        try:
            self.transport.send_events(sid, [{"type": "user.interrupt"}])
        except Exception as exc:  # the original failure is already propagating; record this one too
            result.error = f"{result.error or ''} (interrupt also failed: {exc})".strip()

    @staticmethod
    def _thread_of(ev: dict[str, Any]) -> str | None:
        thread = ev.get("session_thread_id") or (ev.get("thread") or {}).get("id")
        return str(thread) if thread else None

    def _handle(
        self,
        ev: dict[str, Any],
        sid: str,
        pending: dict[str, dict[str, Any]],
        subagent_threads: set[str],
        result: RunResult,
    ) -> bool:
        """Process one event; True when the session is finished."""
        kind = ev.get("type", "")
        from_subagent = self._thread_of(ev) in subagent_threads
        if kind == "agent.message":
            text = _text_of(ev)
            if text and not from_subagent:
                result.final_text = text  # the coordinator's last message is the answer
        elif kind == "agent.custom_tool_use":
            pending[str(ev["id"])] = ev
        elif kind == "session.thread_created":
            result.threads_created += 1
            if thread := self._thread_of(ev):
                subagent_threads.add(thread)
        elif kind == "span.model_request_end":
            usage = ev.get("model_usage") or {}
            if usage:
                result.usage_events += 1
                self.budget.add_usage(usage)
                self.budget.check()
        elif kind == "session.error":
            err = ev.get("error") or {}
            if err.get("retry_status") != "retrying":
                raise ManagedAgentsError(f"session {sid} error: {err}")
        elif kind == "session.status_terminated":
            result.stop_reason = "terminated"
            return True
        elif kind == "session.status_idle":
            stop = ev.get("stop_reason") or {}
            stop_type = stop.get("type", "end_turn")
            if stop_type != "requires_action":
                if from_subagent:
                    return False  # a subagent finished its thread; the coordinator carries on
                result.stop_reason = stop_type
                return True
            wanted = [str(i) for i in stop.get("event_ids", [])]
            unseen = [i for i in wanted if i not in pending]
            if not wanted or unseen:
                raise ManagedAgentsError(
                    f"session {sid} is waiting on actions this client never saw: {unseen}"
                )
            self._run_tools(sid, [pending.pop(i) for i in wanted], result)
        return False

    def _run_tools(self, sid: str, calls: list[dict[str, Any]], result: RunResult) -> None:
        self.budget.tool_rounds += 1
        self.budget.check()
        replies = []
        for call in calls:
            name, args = str(call.get("name")), dict(call.get("input") or {})
            handler = self.handlers.get(name)
            if handler is None:
                output, is_error = f"unknown tool {name}", True
            else:
                try:
                    output, is_error = handler(args), False
                except Exception as exc:  # reported back to the agent as a tool error
                    output, is_error = f"{type(exc).__name__}: {exc}", True
            result.tool_calls.append(ToolCall(name, args, output, is_error))
            replies.append(
                {
                    "type": "user.custom_tool_result",
                    "custom_tool_use_id": call["id"],
                    "content": [{"type": "text", "text": output}],
                    "is_error": is_error,
                }
            )
        self.transport.send_events(sid, replies)
