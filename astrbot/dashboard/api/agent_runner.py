"""Dashboard API for agent-runner integrations.

Exposes live metadata from third-party agent runtimes so the dashboard can
offer pickers instead of free-text config fields (e.g. the OpenCode model
selector — a hand-typed model id that the runtime does not register fails
every prompt with a ProviderModelNotFoundError).
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request

from astrbot.core import astrbot_config, logger
from astrbot.core.agent.runners.antigravity.acp_connection import (
    ensure_connection,
)
from astrbot.core.agent.runners.antigravity.acp_connection import (
    parse_server_config as parse_antigravity_config,
)
from astrbot.core.agent.runners.antigravity.constants import (
    ANTIGRAVITY_KNOWN_MODELS,
    ANTIGRAVITY_PROVIDER_TYPE,
)
from astrbot.core.agent.runners.opencode.constants import OPENCODE_PROVIDER_TYPE
from astrbot.core.agent.runners.opencode.opencode_api_client import OpencodeAPIClient
from astrbot.core.agent.runners.opencode.opencode_server_manager import (
    ensure_server,
    parse_server_config,
)
from astrbot.dashboard.responses import ApiError, ok

from .auth import AuthContext, require_scope

router = APIRouter(tags=["Agent Runner"])

_ANTIGRAVITY_MODEL_CACHE_TTL_SEC = 60.0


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


@router.get("/agent_runner/antigravity/models")
async def list_antigravity_models(
    _auth: AuthContext = Depends(require_system_scope),
) -> dict:
    """List the model slugs the managed `agy acp` process offers.

    Reuses the connection's cached model catalog when fresh (avoiding leaked
    scratch sessions on agy versions without `session/delete`), otherwise opens
    a scratch session to query the live catalog. Falls back to the statically
    known slugs when the CLI cannot start.
    """
    runner = astrbot_config.get("agent_runner") or {}
    if runner.get("runner_type") != ANTIGRAVITY_PROVIDER_TYPE:
        # The WebUI mounts the model picker the moment the runner is switched
        # in the dialog, before the config is saved and the runner is live.
        # Serve the static list so the picker works during that window instead
        # of failing with a 409.
        return ok({"models": list(ANTIGRAVITY_KNOWN_MODELS), "default": ""})

    server_config = parse_antigravity_config(runner.get("config") or {})
    session_id = ""
    connection = None
    models: list[str] = []
    default = ""
    try:
        connection = await ensure_connection(server_config)
        if (
            connection.cached_models
            and (time.time() - connection.cached_models_at)
            < _ANTIGRAVITY_MODEL_CACHE_TTL_SEC
        ):
            models = list(connection.cached_models)
            default = connection.cached_default_model
        else:
            response = await connection.new_session()
            session_id = response.session_id
            models = list(connection.cached_models)
            default = connection.cached_default_model
            if not models:
                for option in response.config_options or []:
                    if option.id == "model":
                        models = [entry.value for entry in (option.options or [])]
                        default = option.current_value or ""
                        break
    except Exception as e:
        logger.warning("Live Antigravity model catalog failed: %s", e)
    finally:
        if session_id and connection is not None and connection.conn is not None:
            try:
                await connection.conn.delete_session(session_id)
            except Exception as e:
                logger.debug("Failed to delete the Antigravity scratch session: %s", e)

    if not models:
        models = list(ANTIGRAVITY_KNOWN_MODELS)
        if default and default not in models:
            models.insert(0, default)
    return ok({"models": models, "default": default})
