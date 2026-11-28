"""Long-lived `agy acp` subprocess managed by AstrBot.

One Antigravity ACP process serves every chat session (ACP supports multiple
sessions per agent process), replacing the per-server spawn/health machinery
the OpenCode runner needs: stdio JSON-RPC has no port, auth, or readiness
barrier. If the process dies it is respawned lazily on the next turn.
"""

import asyncio
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import acp
from acp.exceptions import RequestError
from acp.interfaces import (
    Client,
    PermissionOption,
    RequestPermissionResponse,
    ToolCallUpdate,
)
from acp.schema import DeclineElicitationResponse, McpServerStdio

from astrbot import logger

from .constants import (
    ANTIGRAVITY_DEFAULT_EXECUTABLE,
    ANTIGRAVITY_DEFAULT_WORKSPACE_DIRNAME,
)


@dataclass
class AntigravityServerConfig:
    """Resolved connection settings for the managed `agy acp` process."""

    executable: str
    workspace: Path
    extra_args: list[str] = field(default_factory=list)
    startup_timeout: float = 30.0

    @property
    def cache_key(self) -> tuple:
        return (
            self.executable,
            str(self.workspace),
            tuple(self.extra_args),
        )


def parse_server_config(provider_config: dict) -> AntigravityServerConfig:
    """Build an `AntigravityServerConfig` from a provider config dict."""
    executable = (
        str(provider_config.get("antigravity_executable", "") or "").strip()
        or ANTIGRAVITY_DEFAULT_EXECUTABLE
    )
    workspace_raw = str(
        provider_config.get("antigravity_workspace_dir", "") or ""
    ).strip()
    # Absolute always: agy spawns the MCP shim with the workspace as cwd, so a
    # relative shim path would resolve against the wrong directory.
    workspace = (
        Path(workspace_raw) if workspace_raw else _default_workspace()
    ).resolve()
    extra_args = [
        str(arg) for arg in (provider_config.get("antigravity_extra_args") or [])
    ]
    try:
        startup_timeout = float(provider_config.get("antigravity_startup_timeout", 30))
    except (TypeError, ValueError):
        startup_timeout = 30.0
    return AntigravityServerConfig(
        executable=executable,
        workspace=workspace,
        extra_args=extra_args,
        startup_timeout=max(5.0, startup_timeout),
    )


def _default_workspace() -> Path:
    from astrbot.core.utils.astrbot_path import get_astrbot_workspaces_path

    return Path(get_astrbot_workspaces_path()) / ANTIGRAVITY_DEFAULT_WORKSPACE_DIRNAME


def resolve_executable(executable: str) -> str:
    """Resolve the agy command to a spawnable path.

    `asyncio.create_subprocess_exec` on Windows does not run a shell, so a bare
    command must be resolvable through PATH (adding the .exe suffix there).
    """
    if Path(executable).name != executable or shutil.which(executable):
        # Absolute/relative path, or already on PATH.
        return executable
    if sys.platform == "win32":
        resolved = shutil.which(f"{executable}.exe")
        if resolved:
            return resolved
    raise RuntimeError(
        f"Antigravity executable {executable!r} was not found in PATH. Install "
        "the Antigravity CLI (`curl -fsSL https://antigravity.google/cli/"
        "install.sh | bash`) or set an absolute path in the provider config."
    )


UpdateCallback = Callable[[Any], None]
"""Synchronous sink for session/update notifications (see the runner's pump)."""
PermissionCallback = Callable[[ToolCallUpdate, list[PermissionOption]], str]
"""Returns the option_id to select, or "" to deny (cancel)."""


class _DispatchingClient(Client):
    """Routes ACP callbacks to the turn currently driving each session."""

    def __init__(self) -> None:
        self._updates: dict[str, UpdateCallback] = {}
        self._permissions: dict[str, PermissionCallback] = {}

    def register(
        self,
        session_id: str,
        on_update: UpdateCallback,
        on_permission: PermissionCallback,
    ) -> None:
        self._updates[session_id] = on_update
        self._permissions[session_id] = on_permission

    def unregister(self, session_id: str) -> None:
        self._updates.pop(session_id, None)
        self._permissions.pop(session_id, None)

    async def session_update(self, session_id: str, update, **kwargs) -> None:
        handler = self._updates.get(session_id)
        if handler is not None:
            handler(update)

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs,
    ) -> RequestPermissionResponse:
        handler = self._permissions.get(session_id)
        selected = handler(tool_call, options) if handler is not None else ""
        if selected:
            return RequestPermissionResponse(
                outcome={"outcome": "selected", "optionId": selected}
            )
        # No handler / handler rejected: deny so the turn never blocks on a
        # human. The outcome union is {"selected", optionId} or {"cancelled"}.
        return RequestPermissionResponse(outcome={"outcome": "cancelled"})

    # --- interactive surfaces an unattended bot cannot answer ---------------

    async def create_elicitation(self, message: str, mode, **kwargs):
        return DeclineElicitationResponse()

    async def create_terminal(self, session_id: str, command: str, *args, **kwargs):
        raise RequestError("the AstrBot client provides no terminals")

    async def read_text_file(self, session_id: str, path: str, **kwargs):
        raise RequestError("the AstrBot client does not expose host files")

    async def write_text_file(self, session_id: str, path: str, **kwargs):
        raise RequestError("the AstrBot client does not expose host files")


class AntigravityAcpConnection:
    """One `agy acp` subprocess plus its initialized ACP connection."""

    def __init__(self, config: AntigravityServerConfig) -> None:
        self.config = config
        self.client = _DispatchingClient()
        self.conn: acp.ClientSideConnection | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.agent_version = ""
        self._ctx: Any = None
        self._dead = False
        self.available_modes: set[str] | None = None
        self.cached_models: list[str] = []
        self.cached_default_model: str = ""
        self.cached_models_at: float = 0.0
        self._warned_unsupported_modes: set[str] = set()

    @property
    def is_alive(self) -> bool:
        return (
            not self._dead
            and self.process is not None
            and self.process.returncode is None
            and self.conn is not None
        )

    def mark_dead(self) -> None:
        """Flag this connection as unusable so the next call respawns `agy`."""
        self._dead = True

    def should_warn_unsupported_mode(self, mode: str) -> bool:
        """Return True the first time *mode* is seen as unsupported on this process."""
        if mode in self._warned_unsupported_modes:
            return False
        self._warned_unsupported_modes.add(mode)
        return True

    def _capture_session_metadata(self, response: Any) -> None:
        """Record advertised modes and model catalog from session responses."""
        modes_info = getattr(response, "modes", None)
        available = getattr(modes_info, "available_modes", None)
        if available:
            mode_ids = {
                str(getattr(m, "id", "") or "")
                for m in available
                if getattr(m, "id", None)
            }
            if mode_ids:
                self.available_modes = mode_ids

        for option in getattr(response, "config_options", None) or []:
            if getattr(option, "id", None) == "model":
                models = [
                    str(entry.value)
                    for entry in (getattr(option, "options", None) or [])
                    if getattr(entry, "value", None)
                ]
                if models:
                    self.cached_models = models
                    self.cached_default_model = str(
                        getattr(option, "current_value", "") or ""
                    )
                    self.cached_models_at = time.time()
                break

    async def start(self) -> None:
        """Spawn `agy acp` and finish the initialize handshake."""
        if self.is_alive:
            return
        await self.stop()

        workspace = self.config.workspace
        workspace.mkdir(parents=True, exist_ok=True)
        executable = resolve_executable(self.config.executable)
        argv = [executable, "acp", *self.config.extra_args]
        logger.info("Starting Antigravity ACP server: %s", " ".join(argv))

        self._dead = False
        self.available_modes = None
        self._warned_unsupported_modes.clear()
        self._ctx = acp.spawn_agent_process(
            self.client, executable, "acp", *self.config.extra_args, cwd=workspace
        )
        self.conn, self.process = await self._ctx.__aenter__()
        try:
            response = await asyncio.wait_for(
                self.conn.initialize(
                    protocol_version=acp.PROTOCOL_VERSION,
                    client_info={"name": "astrbot", "version": "0.1.0"},
                ),
                timeout=self.config.startup_timeout,
            )
        except (TimeoutError, asyncio.TimeoutError) as e:
            await self.stop()
            raise RuntimeError(
                "Antigravity ACP server did not complete the handshake within "
                f"{self.config.startup_timeout:.0f}s. Check that `agy` is "
                "authenticated (`agy acp --login`)."
            ) from e
        except Exception:
            await self.stop()
            raise
        agent_info = getattr(response, "agent_info", None)
        self.agent_version = (
            f"{getattr(agent_info, 'name', 'agy')} {getattr(agent_info, 'version', '')}"
        ).strip()
        logger.info("Antigravity ACP server ready: %s", self.agent_version)

    async def stop(self) -> None:
        self._dead = True
        conn, self.conn = self.conn, None
        process, self.process = self.process, None
        ctx, self._ctx = self._ctx, None
        if conn is not None and ctx is not None:
            try:
                # Exiting the spawn context closes the connection and waits for
                # the transport; guard with a timeout so a wedged child cannot
                # stall recovery or shutdown.
                await asyncio.wait_for(ctx.__aexit__(None, None, None), timeout=5.0)
            except Exception as e:
                logger.debug("Antigravity ACP shutdown raised: %s", e)
        if process is not None and process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                return
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except (TimeoutError, asyncio.TimeoutError):
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

    async def new_session(self, mcp_servers: list[McpServerStdio] | None = None) -> Any:
        assert self.conn is not None, "connection not started"
        response = await self.conn.new_session(
            cwd=str(self.config.workspace), mcp_servers=mcp_servers
        )
        self._capture_session_metadata(response)
        return response

    async def resume_session(
        self, session_id: str, mcp_servers: list[McpServerStdio] | None = None
    ) -> Any:
        """Reopen a stored session; raises RequestError if agy lost it."""
        assert self.conn is not None, "connection not started"
        response = await self.conn.resume_session(
            session_id, cwd=str(self.config.workspace), mcp_servers=mcp_servers
        )
        self._capture_session_metadata(response)
        return response

    async def session_exists(self, session_id: str) -> bool:
        """Whether agy still knows this session in this workspace."""
        if self.conn is None:
            return False
        try:
            listing = await self.conn.list_sessions(cwd=str(self.config.workspace))
        except Exception as e:
            logger.debug("Antigravity list_sessions failed: %s", e)
            return False
        return any(entry.session_id == session_id for entry in (listing.sessions or []))


_connections: dict[tuple, AntigravityAcpConnection] = {}
_connections_lock = asyncio.Lock()


async def ensure_connection(
    config: AntigravityServerConfig,
) -> AntigravityAcpConnection:
    """Return the shared healthy connection for this config, spawning if needed."""
    async with _connections_lock:
        connection = _connections.get(config.cache_key)
        if connection is None:
            connection = AntigravityAcpConnection(config)
            _connections[config.cache_key] = connection
        if not connection.is_alive:
            await connection.start()
        return connection


async def invalidate_connection(
    config: AntigravityServerConfig,
    failed: AntigravityAcpConnection | None = None,
) -> None:
    """Drop and stop a broken connection so the next caller spawns a fresh one."""
    to_stop: AntigravityAcpConnection | None = None
    async with _connections_lock:
        current = _connections.get(config.cache_key)
        if current is not None and (failed is None or current is failed):
            to_stop = _connections.pop(config.cache_key)
    if failed is not None:
        failed.mark_dead()
    if to_stop is not None:
        await to_stop.stop()
    elif failed is not None:
        await failed.stop()


async def shutdown_all() -> None:
    """Stop every managed connection. Called from the core lifecycle teardown."""
    async with _connections_lock:
        connections = list(_connections.values())
        _connections.clear()
    for connection in connections:
        await connection.stop()
