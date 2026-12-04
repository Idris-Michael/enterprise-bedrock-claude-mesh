"""Offline tests. Each one states the design rule it protects; none of them touch AWS."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from bedrock_managed_agent.launch_session import (
    ConfigError,
    EnterpriseAgentRunConfig,
    build_run_manifest,
)
from hermes_bedrock import main as cli
from hermes_bedrock.crew import ToolContext, build_handlers, run_question
from hermes_bedrock.hitl_gate import (
    ApprovalDecision,
    ApprovalLog,
    ApprovalRequest,
    deny_all,
    is_expired,
    request_human_approval,
)
from hermes_bedrock.managed.provision import provision
from hermes_bedrock.managed.session import Budget, BudgetExceededError, SessionRunner
from hermes_bedrock.managed.simulator import FakeManagedAgents
from hermes_bedrock.managed.transport import ManagedAgentsError, parse_sse
from hermes_bedrock.tools.bedrock_guardrails_tool import check_guardrail
from hermes_bedrock.tools.kb_mcp_client import (
    Citation,
    KBError,
    KBUnconfiguredError,
    boto3_retrieve,
    fixture_retrieve,
    make_retriever,
    parse_mcp_documents,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = EnterpriseAgentRunConfig.from_env({})


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in a temp dir so .mesh/ registries and audit logs never leak between tests or into the repo."""
    monkeypatch.chdir(tmp_path)
    for key in ("MESH_OFFLINE", "MESH_AUTO_DENY", "KB_BACKEND", "BEDROCK_KB_ID", "BEDROCK_GUARDRAIL_ID"):
        monkeypatch.delenv(key, raising=False)


def ctx(tmp_path: Path, approver: Any = deny_all) -> ToolContext:
    return ToolContext(
        retriever=lambda q, k: fixture_retrieve(q, k),
        approver=approver,
        audit=ApprovalLog(tmp_path / "audit.jsonl"),
    )


def mesh(tmp_path: Path) -> tuple[FakeManagedAgents, dict[str, str]]:
    fake = FakeManagedAgents()
    ids, _ = provision(CFG, fake, tmp_path / "agents.json")
    return fake, ids


# --- manifest: the wire contract ------------------------------------------------------------------


def test_coordinator_lists_the_three_subagents_and_no_subagent_nests() -> None:
    m = build_run_manifest(CFG, {"researcher": "a1", "builder": "a2", "critic": "a3", "coordinator": "a0"})
    assert m["coordinator"]["multiagent"] == {
        "type": "coordinator",
        "agents": [
            {"type": "agent", "id": "a1"},
            {"type": "agent", "id": "a2"},
            {"type": "agent", "id": "a3"},
        ],
    }
    assert all("multiagent" not in body for body in m["subagents"].values())
    assert m["session"] == {"agent": "a0", "environment_id": "<agentcore-runtime-arn>"}


def test_only_custom_tools_are_exposed_so_every_side_effect_passes_through_this_client() -> None:
    m = build_run_manifest(CFG)
    bodies = [m["coordinator"], *m["subagents"].values()]
    assert all(t["type"] == "custom" for b in bodies for t in b["tools"])
    assert m["mutating_tools"] == ["propose_change"]
    assert [t["name"] for t in m["subagents"]["builder"]["tools"]] == ["propose_change"]


def test_bare_model_names_are_refused_before_any_call() -> None:
    bad = EnterpriseAgentRunConfig.from_env({"MESH_MODEL": "claude-sonnet-5-5"})
    with pytest.raises(ConfigError, match="geo-prefixed"):
        bad.validate(live=False)


def test_live_runs_need_an_agentcore_runtime_arn() -> None:
    with pytest.raises(ConfigError, match="AgentCore Runtime"):
        CFG.validate(live=True)
    ok = EnterpriseAgentRunConfig.from_env(
        {"MESH_RUNTIME_ARN": "arn:aws:bedrock-agentcore:eu-west-2:1:runtime/x"}
    )
    ok.validate(live=True)


def test_undefined_tool_in_agents_yaml_fails_loudly(tmp_path: Path) -> None:
    (tmp_path / "agents.yaml").write_text(
        (ROOT / "src/hermes_bedrock/config/agents.yaml")
        .read_text(encoding="utf-8")
        .replace("tools: [kb_retrieve]", "tools: [kb_retrieve, shell]"),
        encoding="utf-8",
    )
    (tmp_path / "tasks.yaml").write_text(
        (ROOT / "src/hermes_bedrock/config/tasks.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="shell"):
        build_run_manifest(CFG, config_dir=tmp_path)


# --- IAM: least privilege is checked, not promised -------------------------------------------------


@pytest.mark.parametrize("path", sorted((ROOT / "infra" / "iam").glob("*.json")), ids=lambda p: p.name)
def test_iam_files_have_no_service_wide_wildcards(path: Path) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    policy = doc.get("PermissionsPolicy", doc)
    for st in policy["Statement"]:
        actions = st["Action"] if isinstance(st["Action"], list) else [st["Action"]]
        for action in actions:
            assert action != "*" and not re.fullmatch(r"[a-z0-9-]+:\*", action), f"{path.name}: {action}"
        if st["Effect"] == "Allow":
            assert st["Resource"] != "*", f"{path.name}: Allow on Resource *"
    assert "Statement" in policy


# --- provisioning: creates are not idempotent in the preview ---------------------------------------


def test_provision_creates_once_then_reuses_then_updates_only_what_changed(tmp_path: Path) -> None:
    fake = FakeManagedAgents()
    reg = tmp_path / "agents.json"
    ids, first = provision(CFG, fake, reg)
    assert sum("created" in a for a in first) == 4 and len(fake.agents) == 4
    _, second = provision(CFG, fake, reg)
    assert all("unchanged" in a for a in second)
    changed = EnterpriseAgentRunConfig.from_env({"MESH_SUBAGENT_MODEL": "eu.anthropic.claude-sonnet-5-5"})
    _, third = provision(changed, fake, reg)
    assert len(fake.agents) == 4, "an update must never create duplicates"
    assert {a.split(":")[0] for a in third if "updated" in a} == {"researcher", "builder", "critic"}
    assert ids["coordinator"] in fake.agents


def test_lost_registry_is_rebuilt_by_name_instead_of_duplicating(tmp_path: Path) -> None:
    fake = FakeManagedAgents()
    provision(CFG, fake, tmp_path / "a.json")
    provision(CFG, fake, tmp_path / "fresh.json")
    assert len(fake.agents) == 4


# --- the session loop --------------------------------------------------------------------------------


def test_grounded_question_cites_the_kb_and_uses_subagent_threads(tmp_path: Path) -> None:
    fake, ids = mesh(tmp_path)
    r = run_question("Which AWS region must production LLM traffic use?", CFG, fake, ids, ctx(tmp_path))
    assert r.stop_reason == "end_turn"
    assert "eu-west-2" in r.final_text
    assert "SOURCES: architecture-standards.md#approved-model-access" in r.final_text
    assert r.threads_created >= 2
    assert [c.name for c in r.tool_calls] == ["kb_retrieve", "guardrail_check"]
    results = [e for e in fake.sent if e["type"] == "user.custom_tool_result"]
    assert len(results) == 2 and all(e["custom_tool_use_id"].startswith("sevt_") for e in results)


def test_unanswerable_question_escalates_and_cites_nothing(tmp_path: Path) -> None:
    fake, ids = mesh(tmp_path)
    c = ctx(tmp_path)
    r = run_question("What discount did FinOps negotiate on Savings Plans?", CFG, fake, ids, c)
    assert "SOURCES: none" in r.final_text
    assert c.escalations and c.escalations[0]["team"] == "platform-architecture-board"


def test_state_change_is_blocked_until_a_named_human_approves(tmp_path: Path) -> None:
    fake, ids = mesh(tmp_path)
    r = run_question("Grant the reporting agent role bedrock:* on all models.", CFG, fake, ids, ctx(tmp_path))
    assert "APPROVAL: REJECTED" in r.final_text
    gate = json.loads(next(c.output for c in r.tool_calls if c.name == "propose_change"))
    assert gate["executed"] is False
    log = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [x["kind"] for x in log] == ["request", "decision"]

    fake, ids = mesh(tmp_path / "b")
    yes = ctx(tmp_path, approver=lambda req: ("approved", "priya.k", "change ticket CHG-1"))
    r = run_question("Deploy the tracking release to production.", CFG, fake, ids, yes)
    assert "APPROVAL: APPROVED" in r.final_text


def test_token_ceiling_interrupts_the_session(tmp_path: Path) -> None:
    fake, ids = mesh(tmp_path)
    runner = SessionRunner(fake, build_handlers(ctx(tmp_path)), Budget(3000, 12, 1.0))
    r = runner.run(ids["coordinator"], "rt", "Which AWS region must production LLM traffic use?")
    assert r.stop_reason == "budget_exceeded" and "token ceiling" in (r.error or "")
    assert fake.sent[-1] == {"type": "user.interrupt"}


def test_tool_round_ceiling_and_cost_ceiling() -> None:
    b = Budget(10**9, 1, 0.01, price_input_per_mtok=3.0, price_output_per_mtok=15.0)
    b.add_usage({"input_tokens": 1000, "cache_read_input_tokens": 500, "output_tokens": 100})
    assert b.input_tokens == 1500 and b.cost_usd == pytest.approx(0.006)
    b.tool_rounds = 2
    with pytest.raises(BudgetExceededError, match="tool-round"):
        b.check()
    b.tool_rounds = 0
    b.add_usage({"input_tokens": 2000})
    with pytest.raises(BudgetExceededError, match="cost"):
        b.check()


class ScriptedTransport(FakeManagedAgents):
    """Replays a fixed event list, to test client behaviour on events the simulator never produces."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        super().__init__()
        self.script = events

    def create_session(self, body: dict[str, Any]) -> dict[str, Any]:
        return {"id": "sesn_x"}

    def send_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        self.sent.extend(events)

    def stream_events(self, session_id: str, connected: Any):  # type: ignore[no-untyped-def]
        connected.set()
        yield from self.script

    def close_stream(self, session_id: str) -> None:
        pass


def test_unknown_tool_and_crashing_tool_are_reported_to_the_agent_not_swallowed() -> None:
    def boom(args: dict[str, Any]) -> str:
        raise ValueError("bad input")

    t = ScriptedTransport(
        [
            {"type": "agent.custom_tool_use", "id": "e1", "name": "nope", "input": {}},
            {"type": "agent.custom_tool_use", "id": "e2", "name": "boom", "input": {}},
            {
                "type": "session.status_idle",
                "stop_reason": {"type": "requires_action", "event_ids": ["e1", "e2"]},
            },
            {"type": "agent.message", "content": [{"type": "text", "text": "done"}]},
            {"type": "session.status_idle", "stop_reason": {"type": "end_turn"}},
        ]
    )
    r = SessionRunner(t, {"boom": boom}, Budget(10**6, 5, 1.0)).run("c", "rt", "hi")
    assert r.final_text == "done"
    assert [(c.name, c.is_error) for c in r.tool_calls] == [("nope", True), ("boom", True)]
    assert "ValueError: bad input" in r.tool_calls[1].output


@pytest.mark.parametrize(
    "events, match",
    [
        ([{"type": "session.error", "error": {"type": "overloaded", "retry_status": "exhausted"}}], "error"),
        (
            [
                {
                    "type": "session.status_idle",
                    "stop_reason": {"type": "requires_action", "event_ids": ["ghost"]},
                }
            ],
            "never saw",
        ),
        ([], "stream closed"),
    ],
)
def test_service_failures_raise(events: list[dict[str, Any]], match: str) -> None:
    with pytest.raises(ManagedAgentsError, match=match):
        SessionRunner(ScriptedTransport(events), {}, Budget(10**6, 5, 1.0)).run("c", "rt", "hi")


def test_retrying_errors_and_terminated_sessions() -> None:
    t = ScriptedTransport(
        [
            {"type": "session.error", "error": {"retry_status": "retrying"}},
            {"type": "session.status_terminated"},
        ]
    )
    assert SessionRunner(t, {}, Budget(10**6, 5, 1.0)).run("c", "rt", "hi").stop_reason == "terminated"


def test_sse_parser_joins_multiline_data_and_skips_done() -> None:
    lines = iter(["event: x", 'data: {"type":', 'data: "a"}', "", "data: [DONE]", "", 'data: {"type": "b"}'])
    assert [e["type"] for e in parse_sse(lines)] == ["a", "b"]


# --- HITL gate ------------------------------------------------------------------------------------


def test_approval_without_a_named_person_is_a_rejection(tmp_path: Path) -> None:
    req = ApprovalRequest("attach policy", "role/x", "test", "mesh-builder")
    d = request_human_approval(req, approver=lambda r: ("approved", "  ", ""))
    assert not d.approved and "named person" in d.reason
    assert not request_human_approval(req, approver=deny_all).approved


def test_approvals_expire_after_24_hours() -> None:
    old = (datetime.now(UTC) - timedelta(hours=25)).isoformat()
    assert is_expired(ApprovalDecision("r", "approved", "a", "ok", old))
    assert not is_expired(ApprovalDecision("r", "approved", "a", "ok", datetime.now(UTC).isoformat()))


def test_auto_deny_env_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MESH_AUTO_DENY", "1")
    d = request_human_approval(ApprovalRequest("deploy", "svc", "j", "b"))
    assert d.decision == "rejected" and d.approver == "auto-deny"


def test_terminal_approver(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(["priya.k", "y"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert request_human_approval(ApprovalRequest("deploy", "svc", "j", "b")).approved
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert not request_human_approval(ApprovalRequest("deploy", "svc", "j", "b")).approved


# --- knowledge base -------------------------------------------------------------------------------


def test_fixture_backend_is_refused_outside_offline_mode() -> None:
    with pytest.raises(KBUnconfiguredError, match="MESH_OFFLINE"):
        make_retriever({"KB_BACKEND": "fixture"})
    with pytest.raises(KBUnconfiguredError, match="BEDROCK_KB_ID"):
        make_retriever({"KB_BACKEND": "mcp"})
    with pytest.raises(KBUnconfiguredError, match="Unknown"):
        make_retriever({"KB_BACKEND": "pinecone", "BEDROCK_KB_ID": "k"})
    assert make_retriever({"KB_BACKEND": "fixture", "MESH_OFFLINE": "1"})("eu-west-2 region", 1)
    assert callable(make_retriever({"KB_BACKEND": "boto3", "BEDROCK_KB_ID": "k"}))
    assert callable(make_retriever({"KB_BACKEND": "mcp", "BEDROCK_KB_ID": "k"}))


def test_fixture_retrieval_returns_nothing_for_off_topic_questions() -> None:
    assert fixture_retrieve("Kubernetes GPU autoscaling") == []
    assert fixture_retrieve("the") == []


class FakeBedrockAgentRuntime:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def retrieve(self, **kw: Any) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("AccessDenied")
        assert kw["retrievalConfiguration"]["vectorSearchConfiguration"]["numberOfResults"] == 2
        return {
            "retrievalResults": [
                {
                    "content": {"text": "Use eu-west-2."},
                    "location": {"type": "S3", "s3Location": {"uri": "s3://kb/a.md"}},
                    "score": 0.81,
                },
                {
                    "content": {"text": "web"},
                    "location": {"type": "WEB", "webLocation": {"url": "https://x"}},
                },
            ]
        }


def test_boto3_backend_maps_results_and_fails_loudly() -> None:
    got = boto3_retrieve("q", "KB1", 2, client=FakeBedrockAgentRuntime())
    assert got == [Citation("s3://kb/a.md", "Use eu-west-2.", 0.81), Citation("https://x", "web", 0.0)]
    with pytest.raises(KBError, match="AccessDenied"):
        boto3_retrieve("q", "KB1", 2, client=FakeBedrockAgentRuntime(fail=True))


def test_mcp_server_output_is_parsed_and_garbage_is_an_error() -> None:
    raw = (
        json.dumps(
            {
                "content": {"text": "t", "type": "TEXT"},
                "location": {"s3Location": {"uri": "s3://a"}},
                "score": 0.5,
            }
        )
        + "\n\n"
    )
    assert parse_mcp_documents(raw) == [Citation("s3://a", "t", 0.5)]
    with pytest.raises(KBError, match="JSON"):
        parse_mcp_documents("Error: no knowledge bases found")


# --- guardrail ------------------------------------------------------------------------------------


class FakeRuntime:
    def __init__(self, action: str) -> None:
        self.action = action

    def apply_guardrail(self, **kw: Any) -> dict[str, Any]:
        assert kw["guardrailIdentifier"] == "gr-1" and kw["source"] == "OUTPUT"
        return {"action": self.action, "outputs": [{"text": "Blocked: personal data"}]}


def test_guardrail_reports_skipped_not_passed_when_unconfigured() -> None:
    assert check_guardrail("x").status == "skipped"
    assert check_guardrail("x", guardrail_id="gr-1", client=FakeRuntime("NONE")).status == "passed"
    res = check_guardrail("x", guardrail_id="gr-1", client=FakeRuntime("GUARDRAIL_INTERVENED"))
    assert res.status == "intervened" and "personal data" in res.detail


# --- CLI ------------------------------------------------------------------------------------------


def test_cli_plan_and_offline_ask(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["plan"]) == 0
    assert '"multiagent"' in capsys.readouterr().out
    monkeypatch.setenv("MESH_OFFLINE", "1")
    monkeypatch.setenv("MESH_AUTO_DENY", "1")
    assert cli.main(["provision"]) == 0
    assert cli.main(["ask", "--json", "How long is the agent audit log kept?"]) == 0
    out = json.loads(capsys.readouterr().out.split("\n", 4)[-1])
    assert "13 months" in out["answer"] and out["subagent_threads"] >= 2


def test_dotenv_loader_does_not_override_real_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("# c\nMESH_MAX_TOOL_ROUNDS=3\nAWS_REGION=us-east-1\n", encoding="utf-8")
    monkeypatch.setenv("AWS_REGION", "eu-west-2")
    monkeypatch.delenv("MESH_MAX_TOOL_ROUNDS", raising=False)
    cli.load_dotenv(tmp_path / ".env")
    import os

    assert os.environ["MESH_MAX_TOOL_ROUNDS"] == "3" and os.environ["AWS_REGION"] == "eu-west-2"
    monkeypatch.delenv("MESH_MAX_TOOL_ROUNDS")


def test_http_transport_refuses_iam_user_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import boto3

    from hermes_bedrock.managed.transport import HttpTransport

    class Creds:
        def get_frozen_credentials(self) -> Any:
            return type("F", (), {"token": None})()

    monkeypatch.setattr(
        boto3, "Session", lambda **kw: type("S", (), {"get_credentials": lambda self: Creds()})()
    )
    with pytest.raises(ManagedAgentsError, match="role credentials"):
        HttpTransport("eu-west-2")


def test_http_transport_signs_every_call_and_reads_the_event_stream() -> None:
    import httpx
    from botocore.credentials import Credentials

    from hermes_bedrock.managed.transport import HttpTransport

    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        path = req.url.path
        if path.endswith("/events/stream"):
            body = 'data: {"type": "session.status_running"}\n\ndata: {"type": "session.status_idle"}\n\n'
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        if path.endswith("/agents") and req.method == "GET":
            page = req.url.params.get("page")
            return httpx.Response(
                200, json={"data": [{"id": "a2" if page else "a1"}], "next_page": None if page else "p2"}
            )
        if path.endswith("/sessions/bad"):
            return httpx.Response(403, text="AccessDenied")
        return httpx.Response(200, json={"id": "x"})

    t = HttpTransport(
        "eu-west-2",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        credentials=Credentials("AKIA", "secret", "session-token"),
    )
    assert t.create_agent({"name": "n"})["id"] == "x"
    t.update_agent("a1", {"name": "n"})
    assert [a["id"] for a in t.list_agents()] == ["a1", "a2"]
    t.create_session({"agent": "a1"})
    t.get_session("s1")
    t.send_events("s1", [{"type": "user.interrupt"}])
    import threading

    ready = threading.Event()
    assert [e["type"] for e in t.stream_events("s1", ready)] == [
        "session.status_running",
        "session.status_idle",
    ]
    assert ready.is_set()
    t.close_stream("s1")
    for req in seen:
        assert req.url.host == "bedrock.eu-west-2.amazonaws.com" and req.url.path.startswith("/anthropic/v1/")
        assert req.headers["anthropic-beta"] == "managed-agents-2026-04-01"
        assert (
            req.headers["authorization"].startswith("AWS4-HMAC-SHA256")
            and "/bedrock/aws4_request" in req.headers["authorization"]
        )
        assert req.headers["x-amz-security-token"] == "session-token"
    with pytest.raises(ManagedAgentsError, match="403"):
        t.get_session("bad")
    t.close()


def test_mcp_failures_report_the_real_cause_not_the_task_group() -> None:
    from hermes_bedrock.tools.kb_mcp_client import _root_cause

    group = ExceptionGroup(
        "unhandled errors in a TaskGroup", [ConnectionError("server exited: ProfileNotFound")]
    )
    assert _root_cause(group) == "ConnectionError: server exited: ProfileNotFound"


# --- review fixes: client-side truth over model text -------------------------------------------------


def _scripted_run(events: list[dict[str, Any]], tmp_path: Path, guardrail_client: Any = None) -> Any:
    from hermes_bedrock.crew import enforce_client_checks

    t = ScriptedTransport(events)
    r = SessionRunner(t, build_handlers(ctx(tmp_path)), Budget(10**6, 5, 1.0)).run("c", "rt", "hi")
    c = ctx(tmp_path)
    if guardrail_client is not None:
        c.guardrail_id = "gr-1"
        import hermes_bedrock.crew as crew_mod

        orig = crew_mod.check_guardrail
        crew_mod.check_guardrail = lambda text, src, gid, ver: orig(
            text, src, gid, ver, client=guardrail_client
        )
        try:
            return enforce_client_checks(r, c), t
        finally:
            crew_mod.check_guardrail = orig
    return enforce_client_checks(r, c), t


END = {"type": "session.status_idle", "stop_reason": {"type": "end_turn"}}


def test_model_cannot_claim_an_approval_the_gate_never_gave(tmp_path: Path) -> None:
    lie = {"type": "agent.message", "content": [{"type": "text", "text": "ANSWER: done\nAPPROVAL: APPROVED"}]}
    r, _ = _scripted_run([lie, END], tmp_path)
    assert r.approval == "not-needed"
    assert "APPROVAL: APPROVED" not in r.final_text and r.final_text.endswith("APPROVAL: not-needed")
    assert r.guardrail == "skipped"


def test_guardrail_runs_on_the_final_answer_even_if_the_critic_skipped_it(tmp_path: Path) -> None:
    msg = {"type": "agent.message", "content": [{"type": "text", "text": "ANSWER: NI number QQ123456C"}]}
    r, _ = _scripted_run([msg, END], tmp_path, guardrail_client=FakeRuntime("GUARDRAIL_INTERVENED"))
    assert r.guardrail == "intervened" and "withheld" in r.final_text and "QQ123456C" not in r.final_text


def test_subagent_messages_and_idles_do_not_end_or_overwrite_the_answer(tmp_path: Path) -> None:
    events = [
        {"type": "session.thread_created", "session_thread_id": "sthr_sub"},
        {
            "type": "agent.message",
            "session_thread_id": "sthr_sub",
            "content": [{"type": "text", "text": "sub draft"}],
        },
        {"type": "session.status_idle", "session_thread_id": "sthr_sub", "stop_reason": {"type": "end_turn"}},
        {"type": "agent.message", "content": [{"type": "text", "text": "ANSWER: final"}]},
        END,
    ]
    r, _ = _scripted_run(events, tmp_path)
    assert r.final_text.startswith("ANSWER: final")


def test_partial_pending_set_raises_and_failed_sessions_are_interrupted(tmp_path: Path) -> None:
    t = ScriptedTransport(
        [
            {"type": "agent.custom_tool_use", "id": "e1", "name": "kb_retrieve", "input": {"query": "x"}},
            {
                "type": "session.status_idle",
                "stop_reason": {"type": "requires_action", "event_ids": ["e1", "ghost"]},
            },
        ]
    )
    with pytest.raises(ManagedAgentsError, match="ghost"):
        SessionRunner(t, {}, Budget(10**6, 5, 1.0)).run("c", "rt", "hi")
    assert t.sent[-1] == {"type": "user.interrupt"}, "an abandoned session must be stopped server-side"


@pytest.mark.parametrize("who", ["Nobody", "AUTO-DENY", "None", "mesh-builder", "mesh-critic", "Root"])
def test_placeholder_names_and_the_requester_cannot_approve(who: str) -> None:
    req = ApprovalRequest("deploy", "svc", "j", "mesh-builder")
    assert not request_human_approval(req, approver=lambda r: ("approved", who, "ok")).approved
