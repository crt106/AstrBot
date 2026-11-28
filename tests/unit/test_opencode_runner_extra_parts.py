"""OpenCode runner: plugin-injected extra user content parts reach the server."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import astrbot.core.agent.runners.opencode.opencode_agent_runner as runner_mod
from astrbot.core.agent.message import ImageURLPart, TextPart
from astrbot.core.agent.runners.opencode.constants import OPENCODE_SERVER_READY_EVENT
from astrbot.core.agent.runners.opencode.opencode_agent_runner import (
    OpencodeAgentRunner,
)
from astrbot.core.provider.entities import ProviderRequest

_PROVIDER_CONFIG = {
    # External mode keeps the turn free of local workspace/server management;
    # the HTTP client itself is stubbed below.
    "opencode_server_mode": "external",
    "opencode_api_base": "http://127.0.0.1:4096",
    # Stateless sessions skip the shared-preferences lookup in _ensure_session.
    "opencode_stateless": True,
    "timeout": 30,
}


class _FakeOpencodeClient:
    """Stands in for OpencodeAPIClient: records prompt calls, replays one turn."""

    def __init__(self, **kwargs):
        self.prompt_calls: list[dict] = []

    async def create_session(self, **kwargs):
        return "ses_test"

    async def stream_events(self, **kwargs):
        yield {"type": OPENCODE_SERVER_READY_EVENT, "properties": {}}

    async def prompt(self, **kwargs):
        self.prompt_calls.append(kwargs)
        return {
            "info": {"tokens": {"input": 1, "output": 1}},
            "parts": [{"type": "text", "text": "ack"}],
        }

    async def interrupt(self, session_id, timeout=15):
        pass

    async def close(self):
        pass

    @property
    def is_closed(self):
        return False


async def _run_turn(monkeypatch, request: ProviderRequest) -> _FakeOpencodeClient:
    """Drive one full turn through the runner and return the recording client."""
    client = _FakeOpencodeClient()
    monkeypatch.setattr(runner_mod, "OpencodeAPIClient", lambda **kwargs: client)
    monkeypatch.setattr(
        runner_mod,
        "ensure_server",
        AsyncMock(return_value="http://127.0.0.1:4096"),
    )

    runner = OpencodeAgentRunner()
    await runner.reset(
        request,
        SimpleNamespace(context=SimpleNamespace(event=None)),
        SimpleNamespace(on_agent_begin=AsyncMock(), on_agent_done=AsyncMock()),
        _PROVIDER_CONFIG,
    )
    async for _ in runner.step_until_done():
        pass
    return client


@pytest.mark.asyncio
async def test_extra_user_content_parts_reach_opencode_prompt(monkeypatch):
    request = ProviderRequest(
        prompt="user question",
        session_id="umo-test",
        extra_user_content_parts=[
            TextPart(text="<system_reminder>injected one</system_reminder>"),
            TextPart(
                text="[Related Knowledge Base Results]:\ninjected two"
            ).mark_as_temp(),
        ],
    )

    client = await _run_turn(monkeypatch, request)

    assert len(client.prompt_calls) == 1
    text = client.prompt_calls[0]["text"]
    # User text comes first, injected parts follow in order (tool-loop layout).
    assert text.index("user question") < text.index("injected one")
    assert text.index("injected one") < text.index("injected two")


@pytest.mark.asyncio
async def test_extra_parts_only_still_send(monkeypatch):
    request = ProviderRequest(
        prompt=None,
        session_id="umo-test",
        extra_user_content_parts=[
            TextPart(
                text="<system_reminder>context only</system_reminder>"
            ).mark_as_temp()
        ],
    )

    client = await _run_turn(monkeypatch, request)

    assert len(client.prompt_calls) == 1
    assert "context only" in client.prompt_calls[0]["text"]


@pytest.mark.asyncio
async def test_non_text_extra_parts_are_skipped(monkeypatch):
    request = ProviderRequest(
        prompt="user question",
        session_id="umo-test",
        extra_user_content_parts=[
            ImageURLPart(
                image_url=ImageURLPart.ImageURL(url="http://img.example/x.png")
            ),
            TextPart(text="kept text"),
        ],
    )

    client = await _run_turn(monkeypatch, request)

    assert len(client.prompt_calls) == 1
    text = client.prompt_calls[0]["text"]
    assert "kept text" in text
    assert "img.example" not in text


@pytest.mark.asyncio
async def test_prompt_unchanged_without_extra_parts(monkeypatch):
    request = ProviderRequest(prompt="plain question", session_id="umo-test")

    client = await _run_turn(monkeypatch, request)

    assert len(client.prompt_calls) == 1
    assert client.prompt_calls[0]["text"] == "plain question"


@pytest.mark.asyncio
async def test_stateful_session_deduplicates_unchanged_temp_extra_parts(monkeypatch):
    runner_mod._OPENCODE_SESSION_INJECTED_TEMP_HASHES.clear()
    client = _FakeOpencodeClient()
    monkeypatch.setattr(runner_mod, "OpencodeAPIClient", lambda **kwargs: client)
    monkeypatch.setattr(
        runner_mod,
        "ensure_server",
        AsyncMock(return_value="http://127.0.0.1:4096"),
    )
    stateful_cfg = {**_PROVIDER_CONFIG, "opencode_stateless": False}
    style_card = "<group-style-context>daily v1</group-style-context>"

    for turn_prompt in ("turn one", "turn two"):
        runner = OpencodeAgentRunner()
        await runner.reset(
            ProviderRequest(
                prompt=turn_prompt,
                session_id="umo-stateful",
                extra_user_content_parts=[TextPart(text=style_card).mark_as_temp()],
            ),
            SimpleNamespace(context=SimpleNamespace(event=None)),
            SimpleNamespace(on_agent_begin=AsyncMock(), on_agent_done=AsyncMock()),
            stateful_cfg,
        )
        runner._ensure_session = AsyncMock(return_value="ses_stateful_1")
        async for _ in runner.step_until_done():
            pass

    assert len(client.prompt_calls) == 2
    assert style_card in client.prompt_calls[0]["text"]
    assert style_card not in client.prompt_calls[1]["text"]
    assert client.prompt_calls[1]["text"] == "turn two"
    runner_mod._OPENCODE_SESSION_INJECTED_TEMP_HASHES.clear()
