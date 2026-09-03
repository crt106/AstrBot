from unittest.mock import MagicMock

import pytest

from astrbot.core.agent.runners.opencode.opencode_agent_runner import (
    OpencodeAgentRunner,
)
from astrbot.core.agent.runners.opencode.opencode_api_client import (
    OpencodeAPIClient,
)


async def _capture_prompt_payload(client: OpencodeAPIClient, **prompt_kwargs):
    """Run client.prompt with a stubbed transport and return the sent payload."""
    captured = {}

    async def fake_request_json(**kwargs):
        captured.update(kwargs)
        return {"info": {}, "parts": []}

    client._request_json = fake_request_json
    try:
        await client.prompt(session_id="s1", text="hi", **prompt_kwargs)
    finally:
        client._closed = True
    return captured


@pytest.mark.asyncio
async def test_prompt_includes_variant_when_set():
    client = OpencodeAPIClient(api_base="http://127.0.0.1:1")
    captured = await _capture_prompt_payload(client, variant="max")

    assert captured["payload"]["variant"] == "max"
    assert captured["payload"]["parts"] == [{"type": "text", "text": "hi"}]


@pytest.mark.asyncio
async def test_prompt_omits_variant_when_empty():
    client = OpencodeAPIClient(api_base="http://127.0.0.1:1")
    captured = await _capture_prompt_payload(client)

    assert "variant" not in captured["payload"]


@pytest.mark.asyncio
async def test_runner_parses_model_variant_config():
    runner = OpencodeAgentRunner()
    await runner.reset(
        request=MagicMock(),
        run_context=MagicMock(),
        agent_hooks=MagicMock(),
        provider_config={"opencode_model_variant": " high "},
    )

    assert runner.model_variant == "high"


@pytest.mark.asyncio
async def test_runner_model_variant_defaults_to_empty():
    runner = OpencodeAgentRunner()
    await runner.reset(
        request=MagicMock(),
        run_context=MagicMock(),
        agent_hooks=MagicMock(),
        provider_config={},
    )

    assert runner.model_variant == ""
