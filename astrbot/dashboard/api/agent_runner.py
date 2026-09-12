"""Dashboard API for agent-runner integrations.

Exposes live metadata from third-party agent runtimes so the dashboard can
offer pickers instead of free-text config fields (e.g. the OpenCode model
selector — a hand-typed model id that the runtime does not register fails
every prompt with a ProviderModelNotFoundError).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from astrbot.core import astrbot_config
from astrbot.core.agent.runners.opencode.constants import OPENCODE_PROVIDER_TYPE
from astrbot.core.agent.runners.opencode.opencode_api_client import OpencodeAPIClient
from astrbot.core.agent.runners.opencode.opencode_server_manager import (
    ensure_server,
    parse_server_config,
)
from astrbot.dashboard.responses import ApiError, ok

from .auth import AuthContext, require_scope

router = APIRouter(tags=["Agent Runner"])


async def require_system_scope(request: Request) -> AuthContext:
    return await require_scope(request, "system")


@router.get("/agent_runner/opencode/models")
async def list_opencode_models(
    _auth: AuthContext = Depends(require_system_scope),
) -> dict:
    """List the models the configured OpenCode server currently registers.

    Works in both server modes: managed servers are spawned (or reused) via
    the same `ensure_server` path the runner uses, so the picker works before
    the first chat turn; external servers are queried directly. An empty
    catalog means the server's provider registry has not finished loading yet
    — the UI should offer a refresh, not treat it as "no models".
    """
    runner = astrbot_config.get("agent_runner") or {}
    if runner.get("runner_type") != OPENCODE_PROVIDER_TYPE:
        raise ApiError(
            "agent runner type is not 'opencode'; switch the runner first.",
            status_code=409,
        )

    server_config = parse_server_config(runner.get("config") or {})
    base_url = await ensure_server(server_config)
    client = OpencodeAPIClient(
        api_base=base_url,
        username=server_config.username,
        password=server_config.password,
        auth_header=server_config.auth_header,
        # Loopback traffic must not go through an outbound proxy, mirroring
        # the runner.
        proxy="" if server_config.is_managed else server_config.proxy,
    )
    try:
        catalog = await client.list_provider_catalog()
    finally:
        await client.close()
    return ok(catalog)
