"""Antigravity runner: ACP update mapping, permission policy, and usage math."""

import asyncio
from types import SimpleNamespace

from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    ContentToolCallContent,
    PermissionOption,
    TextContentBlock,
    ToolCallProgress,
    UsageUpdate,
)

from astrbot.core.agent.runners.antigravity.acp_connection import (
    _DispatchingClient,
    parse_server_config,
)
from astrbot.core.agent.runners.antigravity.antigravity_agent_runner import (
    AntigravityAgentRunner,
)
from astrbot.core.provider.entities import ProviderRequest


def _make_runner(provider_config: dict | None = None) -> AntigravityAgentRunner:
    runner = AntigravityAgentRunner()
    request = ProviderRequest(
        prompt="hi",
        contexts=[],
    )
    runner.req = request
    runner.streaming = True
    runner.final_llm_resp = None
    runner._state = runner._state if hasattr(runner, "_state") else None
    # reset() parses the full config; tests only exercise pure helpers, so
    # fill the attributes reset() would set.
    runner.permission_reply = "once"
    runner.session_mode = "auto"
    runner.show_tool_use = True
    runner.req.func_tool = None
    runner.run_context = SimpleNamespace(context=None)
    return runner


def _message_chunk(text: str) -> AgentMessageChunk:
    return AgentMessageChunk(content=TextContentBlock(text=text))


def _thought_chunk(text: str) -> AgentThoughtChunk:
    return AgentThoughtChunk(content=TextContentBlock(text=text))


def _tool_update(
    call_id: str,
    status: str,
    *,
    name: str = "run_command",
    title: str = "",
    raw_input: dict | None = None,
    content: list | None = None,
) -> ToolCallProgress:
    return ToolCallProgress(
        tool_call_id=call_id,
        status=status,
        name=name,
        title=title,
        raw_input=raw_input,
        content=content,
    )


def test_message_chunks_stream_and_accumulate():
    runner = _make_runner()
    state = runner._TurnState()
    responses = []
    for chunk in (_message_chunk("你好"), _message_chunk("，世界")):
        responses.extend(runner._handle_update(chunk, state))
    assert state.message_text == "你好，世界"
    assert [r.type for r in responses] == ["streaming_delta", "streaming_delta"]
    assert state.first_token_time > 0


def test_thought_chunks_never_reach_the_reply():
    runner = _make_runner()
    state = runner._TurnState()
    responses = runner._handle_update(_thought_chunk("thinking..."), state)
    assert responses == []
    assert state.reasoning_text == "thinking..."
    assert state.message_text == ""


def test_tool_lifecycle_records_arguments_and_output():
    runner = _make_runner()
    state = runner._TurnState()

    starts = runner._handle_update(
        _tool_update("c1", "in_progress", raw_input={"topic": "晚饭"}), state
    )
    # Repeat of the same status must stay quiet.
    repeats = runner._handle_update(
        _tool_update("c1", "in_progress", raw_input={"topic": "晚饭"}), state
    )
    done = runner._handle_update(
        _tool_update(
            "c1",
            "completed",
            content=[
                ContentToolCallContent(
                    type="content", content=TextContentBlock(text="result")
                )
            ],
        ),
        state,
    )

    assert any("🔧" in r.data["chain"].get_plain_text() for r in starts)
    assert repeats == []
    assert state.tool_calls["c1"]["arguments"] == {"topic": "晚饭"}
    assert state.tool_calls["c1"]["output"] == "result"
    assert state.succeeded_tools == {"run_command"}
    assert done == []


def test_failed_tool_marks_failed_and_stream_note():
    runner = _make_runner()
    state = runner._TurnState()
    responses = runner._handle_update(
        _tool_update("c1", "failed", name="read_file"), state
    )
    assert state.failed_tools["read_file"]
    assert state.tool_calls["c1"]["error"]
    assert any("⚠️" in r.data["chain"].get_plain_text() for r in responses)


def test_silent_and_nudge_detection():
    runner = _make_runner()
    silent = runner._TurnState()
    assert runner._turn_was_silent(silent)
    assert not runner._turn_needs_answer_nudge(silent)

    worked_no_text = runner._TurnState()
    worked_no_text.reasoning_text = "thought"
    worked_no_text.tool_names = {"c1": "run_command"}
    assert not runner._turn_was_silent(worked_no_text)
    assert runner._turn_needs_answer_nudge(worked_no_text)

    answered = runner._TurnState(message_text="final answer")
    assert not runner._turn_needs_answer_nudge(answered)

    errored = runner._TurnState(message_text="", error_message="boom")
    assert not runner._turn_needs_answer_nudge(errored)


def test_permission_option_policy():
    options = [
        PermissionOption(option_id="opt-allow", name="Allow once", kind="allow_once"),
        PermissionOption(option_id="opt-reject", name="Reject", kind="reject_once"),
    ]

    runner = _make_runner()
    runner.permission_reply = "once"
    assert runner._select_permission_option(options) == "opt-allow"

    runner.permission_reply = "reject"
    assert runner._select_permission_option(options) == ""

    always_options = [
        PermissionOption(option_id="opt-always", name="Always", kind="allow_always"),
        PermissionOption(option_id="opt-allow", name="Allow once", kind="allow_once"),
    ]
    runner.permission_reply = "always"
    assert runner._select_permission_option(always_options) == "opt-always"
    runner.permission_reply = "once"
    assert runner._select_permission_option(always_options) == "opt-allow"


def test_dispatching_client_routes_and_denies():
    client = _DispatchingClient()
    seen: list[str] = []
    client.register(
        "s1",
        on_update=lambda update: seen.append(update),
        on_permission=lambda tool_call, options: "opt-1",
    )

    # Unknown sessions update silently and permissions deny (never block).
    assert asyncio.run(client.session_update("s2", _message_chunk("x"))) is None
    denied = asyncio.run(
        client.request_permission(
            "s2",
            SimpleNamespace(tool_call_id="c", name="t", title=""),
            [PermissionOption(option_id="o", name="", kind="allow_once")],
        )
    )
    assert denied.outcome.outcome == "cancelled"

    allowed = asyncio.run(
        client.request_permission(
            "s1",
            SimpleNamespace(tool_call_id="c", name="t", title=""),
            [PermissionOption(option_id="opt-1", name="", kind="allow_once")],
        )
    )
    assert allowed.outcome.outcome == "selected"
    assert allowed.outcome.optionId == "opt-1"

    asyncio.run(client.session_update("s1", _message_chunk("hello")))
    assert [chunk.content.text for chunk in seen] == ["hello"]
    client.unregister("s1")
    asyncio.run(client.session_update("s1", _message_chunk("again")))
    assert [chunk.content.text for chunk in seen] == ["hello"]


def test_prompt_result_usage_splits_cache():
    runner = _make_runner()
    state = runner._TurnState()

    async def fake_prompt() -> object:
        return SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=16000,
                output_tokens=100,
                thought_tokens=200,
                cached_read_tokens=14000,
            )
        )

    async def drive():
        task = asyncio.create_task(fake_prompt())
        await asyncio.sleep(0)  # let the task finish before collecting
        await runner._collect_prompt_result(task, state)

    asyncio.run(drive())
    assert state.usage.input_cached == 14000
    assert state.usage.output == 100
    # Fresh input = total input + thought - cached reads.
    assert state.usage.input_other == 16000 + 200 - 14000


def test_prompt_result_without_cache_counts_all_input():
    runner = _make_runner()
    state = runner._TurnState()

    async def fake_prompt() -> object:
        return SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=11000,
                output_tokens=50,
                thought_tokens=30,
                cached_read_tokens=0,
            )
        )

    async def drive():
        task = asyncio.create_task(fake_prompt())
        await asyncio.sleep(0)  # let the task finish before collecting
        await runner._collect_prompt_result(task, state)

    asyncio.run(drive())
    assert state.usage.input_cached == 0
    assert state.usage.input_other == 11030


def test_parse_server_config_defaults(tmp_path):
    config = parse_server_config({"antigravity_workspace_dir": str(tmp_path)})
    assert config.executable == "agy"
    assert config.workspace == tmp_path
    assert config.extra_args == []
    assert config.startup_timeout == 30.0


def test_default_workspace_resolves_without_explicit_dir():
    """The lazy import inside _default_workspace must stay valid.

    A wrong module name there only explodes on the first turn using the
    default workspace (the production failure of 2026-11-20), so exercise the
    real function instead of always passing an explicit directory.
    """
    from astrbot.core.agent.runners.antigravity.acp_connection import (
        _default_workspace,
    )

    workspace = _default_workspace()
    assert workspace.is_absolute()
    assert workspace.name == "antigravity"


def test_context_file_written_with_persona(tmp_path):
    runner = _make_runner()
    runner.server_config = parse_server_config(
        {"antigravity_workspace_dir": str(tmp_path)}
    )
    runner.req.system_prompt = "你是大肥鱼"
    runner._sync_workspace_context()
    content = (tmp_path / "GEMINI.md").read_text(encoding="utf-8")
    assert "你是大肥鱼" in content
    assert "newline" in content  # the reply-formatting rule rides along


def test_run_turn_drains_trailing_chunks_on_immediate_prompt_return():
    """Chunks pushed right before prompt() resolves must never be dropped."""
    runner = _make_runner()
    runner.timeout = 10
    runner.session_id = "sess-drain"
    runner.stats = SimpleNamespace(start_time=0.0)
    client = _DispatchingClient()

    class FakeConn:
        async def prompt(self, session_id: str, prompt: list):
            await client.session_update(session_id, _message_chunk("hello "))
            await client.session_update(session_id, _message_chunk("world"))
            return SimpleNamespace(usage=None)

    runner.connection = SimpleNamespace(conn=FakeConn(), client=client, is_alive=True)
    state = runner._TurnState()

    async def drive():
        chunks = []
        async for resp in runner._run_turn(state, [TextContentBlock(text="hi")]):
            chunks.append(resp)
        return chunks

    chunks = asyncio.run(drive())
    assert state.message_text == "hello world"
    assert len(chunks) == 2


def test_apply_session_options_isolates_failures_and_falls_back_auto_mode():
    """Unavailable 'auto' mode falls back to 'accept-edits' without skipping other options."""
    from astrbot.core.agent.runners.antigravity.acp_connection import (
        AntigravityAcpConnection,
    )

    runner = _make_runner()
    runner.session_id = "sess-opts"
    runner.model_slug = "gemini-4-hydrogen"
    runner.thought_level = "medium"
    runner.session_mode = "auto"

    calls: list[tuple] = []

    class FakeConn:
        async def set_config_option(self, cid: str, sid: str, value: str):
            calls.append(("config", cid, value))
            if cid == "model":
                raise RuntimeError("transient model error")

        async def set_session_mode(self, sid: str, mode: str):
            calls.append(("mode", mode))

    conn = AntigravityAcpConnection(parse_server_config({}))
    conn.conn = FakeConn()
    conn.available_modes = {"default", "accept-edits", "plan"}
    runner.connection = conn

    asyncio.run(runner._apply_session_options())
    assert calls == [
        ("config", "model", "gemini-4-hydrogen"),
        ("config", "thought_level", "medium"),
        ("mode", "accept-edits"),
    ]


def test_context_file_not_rewritten_when_unchanged(tmp_path):
    runner = _make_runner()
    runner.server_config = parse_server_config(
        {"antigravity_workspace_dir": str(tmp_path)}
    )
    runner.req.system_prompt = "你是大肥鱼"
    runner._sync_workspace_context()
    target = tmp_path / "GEMINI.md"
    first_mtime_ns = target.stat().st_mtime_ns
    runner._sync_workspace_context()
    assert target.stat().st_mtime_ns == first_mtime_ns


def test_reset_current_span_swallows_cross_context_value_error():
    import contextvars

    from astrbot.core.utils.trace import _current_span, reset_current_span

    token = _current_span.set(SimpleNamespace(name="root"))
    ctx = contextvars.copy_context()
    # Resetting a token created in a different Context raises ValueError;
    # reset_current_span must absorb it cleanly.
    ctx.run(reset_current_span, token)
    # Clean up in the original context too.
    reset_current_span(token)


def test_usage_update_tracks_live_context_window_separately_from_cumulative_usage():
    from astrbot.core.agent.response import AgentStats
    from astrbot.core.provider.entities import TokenUsage

    runner = _make_runner()
    runner.stats = AgentStats()
    runner.session_id = "sess-ctx"
    runner._scope_id = "bot:GroupMessage:339075195"
    runner.reset_session_each_turn = False
    runner.timeout = 60
    stored_calls: list[tuple] = []

    async def fake_store(scope_id, session_id, last_used, last_input_tokens):
        stored_calls.append((scope_id, session_id, last_input_tokens))

    async def fake_done_hook():
        return None

    runner._store_session = fake_store
    runner._notify_agent_done_hook = fake_done_hook

    state = runner._TurnState(
        message_text="done",
        usage=TokenUsage(input_other=44000, input_cached=153000, output=2500),
    )
    runner._handle_update(UsageUpdate(used=32000, size=1048576), state)
    runner._handle_update(UsageUpdate(used=38500, size=1048576), state)
    assert state.context_tokens == 38500

    asyncio.run(runner._finalize(state))
    assert runner.stats.current_context_tokens == 38500
    assert runner.stats.token_usage.input == 197000
    assert stored_calls == [("bot:GroupMessage:339075195", "sess-ctx", 38500)]


def test_prompt_result_non_overlapping_agy_usage():
    runner = _make_runner()
    state = runner._TurnState()

    async def fake_prompt() -> object:
        return SimpleNamespace(
            usage=SimpleNamespace(
                total_tokens=30987,
                input_tokens=14537,
                output_tokens=155,
                thought_tokens=62,
                cached_read_tokens=16295,
            )
        )

    async def drive():
        task = asyncio.create_task(fake_prompt())
        await asyncio.sleep(0)
        await runner._collect_prompt_result(task, state)

    asyncio.run(drive())
    assert state.usage.input_other == 14537
    assert state.usage.input_cached == 16295
    assert state.usage.output == 155
    assert state.usage.total == 30987


def test_default_permission_mode_is_accept_edits():
    from astrbot.core.config.agent_runner import get_agent_runner_config_default

    defaults = get_agent_runner_config_default("antigravity")
    assert defaults["antigravity_permission_mode"] == "accept-edits"

    runner = AntigravityAgentRunner()
    asyncio.run(
        runner.reset(
            request=ProviderRequest(prompt="hi", contexts=[]),
            run_context=SimpleNamespace(context=None),
            agent_hooks=SimpleNamespace(),
            provider_config={},
        )
    )
    assert runner.session_mode == "accept-edits"
    assert runner.permission_reply == "once"


def test_stateful_session_deduplicates_unchanged_temp_extra_parts():
    import astrbot.core.agent.runners.antigravity.antigravity_agent_runner as agy_mod
    from astrbot.core.agent.message import TextPart

    agy_mod._session_injected_temp_hashes.clear()
    style_card = "<group-style-context>v1</group-style-context>"
    runner = _make_runner()
    runner.reset_session_each_turn = False
    runner.session_id = "acp-sess-1"
    runner.req = ProviderRequest(
        prompt="turn 1",
        extra_user_content_parts=[
            TextPart(text=style_card).mark_as_temp(),
            TextPart(text="per-turn non-temp note"),
        ],
    )

    first = runner._build_prompt_text()
    assert style_card in first
    assert "per-turn non-temp note" in first
    assert len(runner._pending_temp_hashes) == 1

    # Simulate successful turn completion recording the sent hash.
    agy_mod._session_injected_temp_hashes[runner.session_id] = set(
        runner._pending_temp_hashes
    )

    # Second turn in the same session: unchanged temp block is skipped, non-temp stays.
    runner.req = ProviderRequest(
        prompt="turn 2",
        extra_user_content_parts=[
            TextPart(text=style_card).mark_as_temp(),
            TextPart(text="per-turn non-temp note"),
        ],
    )
    second = runner._build_prompt_text()
    assert style_card not in second
    assert "per-turn non-temp note" in second

    # Updated temp block (e.g. daily refresh) is sent again.
    updated_card = "<group-style-context>v2</group-style-context>"
    runner.req = ProviderRequest(
        prompt="turn 3",
        extra_user_content_parts=[TextPart(text=updated_card).mark_as_temp()],
    )
    third = runner._build_prompt_text()
    assert updated_card in third

    # New session receives the original card again.
    runner.session_id = "acp-sess-2"
    runner.req = ProviderRequest(
        prompt="turn 4",
        extra_user_content_parts=[TextPart(text=style_card).mark_as_temp()],
    )
    fourth = runner._build_prompt_text()
    assert style_card in fourth
    agy_mod._session_injected_temp_hashes.clear()
