"""Verify delivery evidence independently of model generation and plugin decisions."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import text

from astrbot.core import astrbot_config
from astrbot.core.db.sqlite import SQLiteDatabase
from astrbot.core.message.components import Plain
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.pipeline.respond.stage import RespondStage  # noqa: F401
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
    AiocqhttpMessageEvent,
)
from astrbot.core.utils import trace as tracing
from astrbot.core.utils.trace import TraceSpan, _current_span, record_decision
from astrbot.dashboard.services.log_service import LogService


@pytest.fixture
def active_trace(monkeypatch):
    """Provide an active QQ trace without publishing test messages."""
    monkeypatch.setitem(astrbot_config, "trace_enable", True)
    root = TraceSpan("request", umo="bot:GroupMessage:123")
    root.set_meta(delivery_tracking=True)
    token = _current_span.set(root)
    yield root
    _current_span.reset(token)


@pytest.mark.asyncio
async def test_generated_text_and_empty_send_are_not_replies(active_trace):
    active_trace.set_output(response="Generated but filtered")
    record_decision("output", "skip", "Duplicate reply", plugin="chat", terminal=True)
    bot = AsyncMock()
    await AiocqhttpMessageEvent.send_message(
        bot,
        MessageChain([Plain("  ")]),
        is_group=True,
        session_id="123",
        umo=active_trace.umo,
    )
    bot.send_group_msg.assert_not_awaited()
    summary = active_trace.delivery_summary()
    assert summary["reply_status"] == "not_replied"
    assert summary["reply_count"] == 0
    assert "Duplicate reply" in summary["decision_summary"]


@pytest.mark.asyncio
async def test_partial_success_and_outbound_target(active_trace):
    bot = AsyncMock()
    bot.send_group_msg.side_effect = [
        {"message_id": 17},
        RuntimeError("Rejected"),
        {"message_id": 18},
    ]
    await AiocqhttpMessageEvent.send_message(
        bot,
        MessageChain([Plain("Delivered")]),
        is_group=True,
        session_id="123",
        umo=active_trace.umo,
    )
    with pytest.raises(RuntimeError, match="Rejected"):
        await AiocqhttpMessageEvent.send_message(
            bot,
            MessageChain([Plain("Failed")]),
            is_group=True,
            session_id="123",
            umo=active_trace.umo,
        )
    await AiocqhttpMessageEvent.send_message(
        bot,
        MessageChain([Plain("Elsewhere")]),
        is_group=True,
        session_id="456",
        umo="bot:GroupMessage:456",
    )
    summary = active_trace.delivery_summary()
    assert summary["reply_status"] == "partial"
    assert (
        summary["reply_count"]
        == summary["send_error_count"]
        == summary["outbound_count"]
        == 1
    )
    assert summary["reply_preview"] == "Delivered"
    assert active_trace.children[0].children[0].output["message_id"] == 17


@pytest.mark.asyncio
async def test_another_plugin_can_reply_after_a_skip(active_trace):
    record_decision(
        "probability", "skip", "Probability missed", plugin="chat", terminal=True
    )
    bot = AsyncMock()
    await AiocqhttpMessageEvent.send_message(
        bot,
        MessageChain([Plain("Command response")]),
        is_group=True,
        session_id="123",
        umo=active_trace.umo,
    )
    summary = active_trace.delivery_summary()
    assert summary["reply_status"] == "replied"
    assert "Probability missed" in summary["decision_summary"]


@pytest.mark.asyncio
async def test_disabled_trace_preserves_send_and_skips_instrumentation(
    active_trace, monkeypatch
):
    monkeypatch.setitem(astrbot_config, "trace_enable", False)
    record_decision("filter", "skip", "Ignored")
    bot = AsyncMock()
    await AiocqhttpMessageEvent.send_message(
        bot,
        MessageChain([Plain("Hello")]),
        is_group=True,
        session_id="123",
        umo=active_trace.umo,
    )
    bot.send_group_msg.assert_awaited_once()
    assert active_trace.children == []


@pytest.mark.asyncio
async def test_migration_keeps_old_outcomes_unknown_and_filters_before_pagination(
    tmp_path,
):
    db = SQLiteDatabase(str(tmp_path / "trace.db"))
    try:
        async with db.engine.begin() as conn:
            await conn.execute(
                text(
                    "CREATE TABLE traces (id INTEGER PRIMARY KEY, trace_id TEXT, started_at REAL)"
                )
            )
            await conn.execute(text("INSERT INTO traces (trace_id) VALUES ('legacy')"))
            await db._ensure_traces_table(conn)
            await db._ensure_traces_table(conn)
            row = (
                await conn.execute(text("SELECT reply_status, reply_count FROM traces"))
            ).one()
            assert tuple(row) == ("unknown", 0)
            await conn.execute(text("DROP TABLE traces"))
        await db.initialize()
        for i, status in enumerate(["unknown", "replied", "not_replied", "replied"]):
            await db.insert_trace(
                {
                    "trace_id": str(i),
                    "started_at": i,
                    "reply_status": status,
                    "reply_count": int(status == "replied"),
                }
            )
        rows, total = await db.get_traces(page=2, page_size=1, reply_status="replied")
        assert total == 2
        assert [row.trace_id for row in rows] == ["1"]
        rows, total = await db.get_traces(reply_status="unknown")
        assert total == 1 and rows[0].trace_id == "0"
        service = LogService(MagicMock(), MagicMock(), db)
        listed = await service.list_traces(reply_status="replied", page_size=1)
        detail = await service.get_trace_detail(listed["traces"][0]["trace_id"])
        for key in ("reply_status", "reply_count", "reply_preview", "decision_summary"):
            assert listed["traces"][0][key] == detail[key]
    finally:
        await db.engine.dispose()


@pytest.mark.asyncio
async def test_broadcast_and_persistence_share_delivery_summary(
    active_trace, monkeypatch
):
    broker = MagicMock()
    monkeypatch.setattr(tracing, "_get_log_broker", lambda: broker)
    persisted = []
    scheduled = []

    async def capture(data):
        persisted.append(data)

    monkeypatch.setattr(active_trace, "_persist_to_db", capture)
    monkeypatch.setattr(tracing.asyncio, "create_task", scheduled.append)
    send = active_trace.child("send", "message_send", target_umo=active_trace.umo)
    send.set_input(message_outline="Sent")
    send.finish(delivered=True)
    active_trace.finish()
    for coroutine in scheduled:
        await coroutine
    payload = broker.publish_trace.call_args.args[0]
    delivery = persisted[0]["output"]["delivery"]
    for key, value in delivery.items():
        assert payload[key] == value
    assert delivery["reply_status"] == "replied"


def test_uninstrumented_trace_is_unknown():
    assert TraceSpan("old").delivery_summary()["reply_status"] == "unknown"


@pytest.mark.asyncio
async def test_conversion_failure_is_visible_without_counting_a_send(
    active_trace, monkeypatch
):
    monkeypatch.setattr(
        AiocqhttpMessageEvent,
        "_parse_onebot_json",
        AsyncMock(side_effect=ValueError("Invalid attachment")),
    )
    bot = AsyncMock()
    with pytest.raises(ValueError, match="Invalid attachment"):
        await AiocqhttpMessageEvent.send_message(
            bot,
            MessageChain([Plain("Pending")]),
            is_group=True,
            session_id="123",
            umo=active_trace.umo,
        )
    bot.send_group_msg.assert_not_awaited()
    summary = active_trace.delivery_summary()
    assert summary["reply_status"] == "failed"
    assert summary["send_error_count"] == 1
    assert "Invalid attachment" in summary["decision_summary"]


@pytest.mark.asyncio
async def test_streaming_counts_delivered_segments_once(active_trace, monkeypatch):
    monkeypatch.setattr(AstrMessageEvent, "send_streaming", AsyncMock())
    monkeypatch.setattr(tracing.asyncio, "sleep", AsyncMock())
    event = object.__new__(AiocqhttpMessageEvent)
    bot = AsyncMock()

    async def deliver(chain):
        await AiocqhttpMessageEvent.send_message(
            bot,
            chain,
            is_group=True,
            session_id="123",
            umo=active_trace.umo,
        )

    event.send = deliver

    async def stream():
        yield MessageChain([Plain("First。")])
        yield MessageChain([Plain("Second")])

    await event.send_streaming(stream(), use_fallback=True)
    assert bot.send_group_msg.await_count == 2
    assert active_trace.delivery_summary()["reply_count"] == 2


def test_collect_tokens_counts_third_party_llm_agent_without_double_counting_internal():
    # Third-party agent: llm_agent has tool_call children but no llm_call children.
    tp_root = TraceSpan("request")
    tp_agent = tp_root.child("LLMAgent", span_type="llm_agent")
    tp_agent.set_meta(input_tokens=42000, output_tokens=850)
    tp_agent.child("run_command", span_type="tool_call")
    tp_in, tp_out = [0], [0]
    tp_root._collect_tokens(tp_in, tp_out)
    assert (tp_in[0], tp_out[0]) == (42000, 850)

    # Internal agent: llm_agent has llm_call children, so only llm_call spans sum.
    int_root = TraceSpan("request")
    int_agent = int_root.child("LLMAgent", span_type="llm_agent")
    int_agent.set_meta(input_tokens=5000, output_tokens=300)
    c1 = int_agent.child("llm_step_1", span_type="llm_call")
    c1.set_meta(input_tokens=2000, output_tokens=100)
    c2 = int_agent.child("llm_step_2", span_type="llm_call")
    c2.set_meta(input_tokens=3000, output_tokens=200)
    int_in, int_out = [0], [0]
    int_root._collect_tokens(int_in, int_out)
    assert (int_in[0], int_out[0]) == (5000, 300)
