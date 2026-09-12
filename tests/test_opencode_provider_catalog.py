"""OpenCode 模型目录接口测试。

覆盖两层：`OpencodeAPIClient.list_provider_catalog` 的归一化逻辑（排序、
展示名、variants、默认模型、失败返回空），以及 dashboard 端点
`/agent_runner/opencode/models` 的 runner 类型守卫与装配。
"""

from typing import Any

import pytest

from astrbot.core.agent.runners.opencode.opencode_api_client import OpencodeAPIClient


def _make_client(responder) -> OpencodeAPIClient:
    client = OpencodeAPIClient(api_base="http://127.0.0.1:1")
    client._request_json = responder
    return client


@pytest.mark.asyncio
async def test_list_provider_catalog_normalizes():
    async def fake_request_json(**kwargs):
        assert kwargs["path"] == "/config/providers"
        return {
            "providers": [
                {
                    "id": "opencode-go",
                    "name": "OpenCode Go",
                    "models": {
                        "glm-5.3-flash": {
                            "id": "glm-5.3-flash",
                            "name": "GLM 5.3 Flash",
                            "variants": {"max": {}, "high": {}},
                        },
                        "deepseek-v4-flash": {
                            "id": "deepseek-v4-flash",
                            "name": "DeepSeek V4 Flash",
                        },
                    },
                },
                {"id": "opencode", "name": "OpenCode", "models": {}},
            ],
            "default": {"opencode-go": "glm-5.3-flash"},
        }

    client = _make_client(fake_request_json)
    try:
        catalog = await client.list_provider_catalog()
    finally:
        client._closed = True

    assert [p["id"] for p in catalog["providers"]] == ["opencode", "opencode-go"]
    go_models = next(p for p in catalog["providers"] if p["id"] == "opencode-go")[
        "models"
    ]
    # Models are sorted by id regardless of payload order.
    assert [m["id"] for m in go_models] == ["deepseek-v4-flash", "glm-5.3-flash"]
    flash = go_models[0]
    assert flash["name"] == "DeepSeek V4 Flash"
    # A dict-shaped variants block flattens to sorted names; a missing one is [].
    assert go_models[1]["variants"] == ["high", "max"]
    assert flash["variants"] == []
    assert catalog["default"] == {"opencode-go": "glm-5.3-flash"}


@pytest.mark.asyncio
async def test_list_provider_catalog_returns_empty_on_error():
    async def boom(**kwargs):
        raise RuntimeError("server down")

    client = _make_client(boom)
    try:
        catalog = await client.list_provider_catalog()
    finally:
        client._closed = True

    assert catalog == {}


@pytest.mark.asyncio
async def test_endpoint_rejects_non_opencode_runner(monkeypatch):
    from astrbot.dashboard.api import agent_runner as module

    monkeypatch.setattr(
        module, "astrbot_config", {"agent_runner": {"runner_type": "local"}}
    )
    with pytest.raises(module.ApiError) as exc_info:
        await module.list_opencode_models(_auth=None)
    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_endpoint_returns_catalog(monkeypatch):
    from astrbot.dashboard.api import agent_runner as module

    catalog: dict[str, Any] = {"providers": [], "default": {}}
    captured: dict[str, Any] = {}

    class _StubClient:
        def __init__(self, *, api_base, username="", password="", auth_header="", proxy=""):
            captured["api_base"] = api_base
            captured["proxy"] = proxy

        async def list_provider_catalog(self):
            return catalog

        async def close(self):
            captured["closed"] = True

    monkeypatch.setattr(
        module, "astrbot_config", {"agent_runner": {"runner_type": "opencode"}}
    )
    monkeypatch.setattr(module, "OpencodeAPIClient", _StubClient)

    async def fake_ensure_server(config):
        captured["mode"] = config.mode
        return "http://127.0.0.1:4096"

    monkeypatch.setattr(module, "ensure_server", fake_ensure_server)

    result = await module.list_opencode_models(_auth=None)
    assert result["status"] == "ok"
    assert result["data"] is catalog
    assert captured["api_base"] == "http://127.0.0.1:4096"
    assert captured["closed"] is True
