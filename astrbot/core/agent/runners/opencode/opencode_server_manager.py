"""Lifecycle management for headless `opencode serve` instances.

Why a dedicated workspace directory matters: OpenCode's global ``GET /event``
stream only carries events for sessions that live in the *server's own*
directory. A session created with a ``location.directory`` outside it is accepted
but stays silent, so the runner would never observe completion. The manager
therefore always launches the server with ``cwd`` set to the configured bot
workspace and pins every session to that same directory.

Two modes are supported:

- ``managed``  – AstrBot spawns and supervises the server process.
- ``external`` – AstrBot only talks to an already-running server.
"""

import asyncio
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from astrbot.core import logger
from astrbot.core.utils.astrbot_path import get_astrbot_workspaces_path
from astrbot.core.utils.config_number import coerce_int_config

from .constants import (
    OPENCODE_DEFAULT_EXECUTABLE,
    OPENCODE_DEFAULT_HOSTNAME,
    OPENCODE_DEFAULT_PORT,
    OPENCODE_DEFAULT_WORKSPACE_DIRNAME,
)
from .opencode_api_client import OpencodeAPIClient

IS_WINDOWS = sys.platform == "win32"

HEALTH_POLL_INTERVAL_SEC = 0.4
GRACEFUL_STOP_TIMEOUT_SEC = 8
REGISTRY_WAIT_TIMEOUT_SEC = 30
"""How long to wait for providers/models to resolve after health goes green."""

PERMISSION_PRESETS: dict[str, object] = {
    # Read/search only: no edits, no shell, no outbound network.
    "readonly": {
        "read": "allow",
        "glob": "allow",
        "grep": "allow",
        "list": "allow",
        "lsp": "allow",
        "todowrite": "allow",
        "skill": "allow",
        "edit": "deny",
        "bash": "deny",
        "task": "deny",
        "webfetch": "deny",
        "websearch": "deny",
        "external_directory": "deny",
        "question": "deny",
        "doom_loop": "deny",
    },
    # Edits and shell inside the workspace; still blocks reaching outside it.
    "workspace_write": {
        "read": "allow",
        "glob": "allow",
        "grep": "allow",
        "list": "allow",
        "lsp": "allow",
        "todowrite": "allow",
        "skill": "allow",
        "edit": "allow",
        "bash": "allow",
        "task": "allow",
        "webfetch": "allow",
        "websearch": "allow",
        "external_directory": "deny",
        "question": "deny",
        "doom_loop": "deny",
    },
    # Everything allowed. Equivalent to giving the model your shell.
    "full_access": "allow",
}
"""`opencode.json` permission presets.

`ask` is never used: there is no human at the other end of an IM turn, so an
`ask` verdict would stall the run until it times out.
"""


@dataclass
class OpencodeServerConfig:
    """Resolved, validated server settings derived from a provider config."""

    mode: str = "managed"
    api_base: str = ""
    workspace_dir: str = ""
    workspace_explicit: bool = False
    """True when the operator set the workspace path themselves.

    In external mode the path is interpreted on the *server's* filesystem, so a
    defaulted local path must not be sent or created.
    """
    executable: str = OPENCODE_DEFAULT_EXECUTABLE
    hostname: str = OPENCODE_DEFAULT_HOSTNAME
    port: int = OPENCODE_DEFAULT_PORT
    startup_timeout: int = 60
    permission_mode: str = "readonly"
    pure_mode: bool = False
    log_level: str = "ERROR"
    extra_args: list[str] = field(default_factory=list)
    username: str = ""
    password: str = ""
    auth_header: str = ""
    proxy: str = ""

    @property
    def is_managed(self) -> bool:
        return self.mode == "managed"

    @property
    def base_url(self) -> str:
        if self.api_base:
            return self.api_base.rstrip("/")
        host = self.hostname or OPENCODE_DEFAULT_HOSTNAME
        # A bare IPv6 literal must be bracketed inside a URL authority.
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.port}"


def parse_server_config(provider_config: dict) -> OpencodeServerConfig:
    """Build an `OpencodeServerConfig` from a provider config dict."""
    mode = str(provider_config.get("opencode_server_mode", "managed") or "managed")
    if mode not in ("managed", "external"):
        logger.warning(
            "Unsupported opencode_server_mode %r, falling back to 'managed'.", mode
        )
        mode = "managed"

    api_base = str(provider_config.get("opencode_api_base", "") or "").strip()
    if api_base and not api_base.startswith(("http://", "https://")):
        raise ValueError(
            "OpenCode API Base URL format is invalid. It must start with http:// or https://."
        )
    if mode == "external" and not api_base:
        raise ValueError(
            "OpenCode server mode is 'external' but no API Base URL was provided."
        )

    workspace_dir = str(provider_config.get("opencode_workspace_dir", "") or "").strip()
    workspace_explicit = bool(workspace_dir)
    if not workspace_dir:
        workspace_dir = os.path.join(
            get_astrbot_workspaces_path(), OPENCODE_DEFAULT_WORKSPACE_DIRNAME
        )
    if mode == "managed":
        # Only a locally managed server's workspace is a path on this machine.
        workspace_dir = os.path.realpath(os.path.expanduser(workspace_dir))

    permission_mode = str(
        provider_config.get("opencode_permission_mode", "readonly") or "readonly"
    )
    if permission_mode not in (*PERMISSION_PRESETS.keys(), "custom"):
        logger.warning(
            "Unsupported opencode_permission_mode %r, falling back to 'readonly'.",
            permission_mode,
        )
        permission_mode = "readonly"

    raw_extra = provider_config.get("opencode_extra_args", []) or []
    if isinstance(raw_extra, str):
        extra_args = raw_extra.split()
    elif isinstance(raw_extra, list):
        extra_args = [str(a) for a in raw_extra if str(a).strip()]
    else:
        extra_args = []

    proxy = provider_config.get("proxy", "")
    return OpencodeServerConfig(
        mode=mode,
        api_base=api_base,
        workspace_dir=workspace_dir,
        workspace_explicit=workspace_explicit,
        executable=str(
            provider_config.get("opencode_executable", "")
            or OPENCODE_DEFAULT_EXECUTABLE
        ),
        hostname=str(
            provider_config.get("opencode_hostname", "") or OPENCODE_DEFAULT_HOSTNAME
        ),
        port=coerce_int_config(
            provider_config.get("opencode_port", OPENCODE_DEFAULT_PORT),
            default=OPENCODE_DEFAULT_PORT,
            min_value=0,
            field_name="opencode_port",
            source="OpenCode config",
        ),
        startup_timeout=coerce_int_config(
            provider_config.get("opencode_startup_timeout", 60),
            default=60,
            min_value=5,
            field_name="opencode_startup_timeout",
            source="OpenCode config",
        ),
        permission_mode=permission_mode,
        pure_mode=bool(provider_config.get("opencode_pure_mode", False)),
        log_level=str(provider_config.get("opencode_log_level", "") or "ERROR"),
        extra_args=extra_args,
        username=str(provider_config.get("opencode_username", "") or ""),
        password=str(provider_config.get("opencode_password", "") or ""),
        auth_header=str(provider_config.get("opencode_auth_header", "") or ""),
        proxy=proxy.strip() if isinstance(proxy, str) else "",
    )


def ensure_workspace(config: OpencodeServerConfig) -> str:
    """Create the workspace dir and seed `opencode.json` when requested.

    An existing `opencode.json` is never overwritten so operators keep control.
    """
    workspace = Path(config.workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    if config.permission_mode == "custom":
        return str(workspace)

    config_path = workspace / "opencode.json"
    if config_path.exists():
        logger.debug(
            "OpenCode workspace config already exists, leaving it untouched: %s",
            config_path,
        )
        return str(workspace)

    payload = {
        "$schema": "https://opencode.ai/config.json",
        "permission": PERMISSION_PRESETS[config.permission_mode],
    }
    try:
        config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(
            "Seeded OpenCode workspace config (permission_mode=%s): %s",
            config.permission_mode,
            config_path,
        )
    except OSError as e:
        logger.warning(
            "Failed to write OpenCode workspace config %s: %s", config_path, e
        )
    return str(workspace)


def resolve_session_directory(config: OpencodeServerConfig) -> str:
    """Return the directory sessions should be pinned to.

    Managed mode owns a local workspace, so it is created and seeded here. In
    external mode the path belongs to the server's filesystem: it is passed
    through untouched when explicitly configured, and omitted otherwise so the
    server falls back to its own working directory.
    """
    if config.is_managed:
        return ensure_workspace(config)
    if config.workspace_explicit:
        return config.workspace_dir
    return ""


def _pick_free_port(hostname: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((hostname or "127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_executable(executable: str) -> str:
    """Resolve the launcher to an absolute path.

    On Windows this yields e.g. `opencode.CMD`; `create_subprocess_exec` can run
    it directly, but the real server ends up as a grandchild, which is why
    shutdown kills the whole process tree.
    """
    candidate = os.path.expanduser(executable)
    if os.path.isabs(candidate):
        if os.path.exists(candidate):
            return candidate
        raise FileNotFoundError(f"OpenCode executable not found at {candidate!r}.")

    resolved = shutil.which(candidate)
    if not resolved:
        raise FileNotFoundError(
            f"OpenCode executable {executable!r} was not found on PATH. "
            "Install opencode or set an absolute path in the provider config."
        )
    return resolved


class _ManagedServer:
    """One `opencode serve` process (or an adopted external one)."""

    def __init__(self, config: OpencodeServerConfig) -> None:
        self.config = config
        self.process: asyncio.subprocess.Process | None = None
        self.base_url: str = ""
        self.port: int = config.port
        self.owned = False
        """False when we adopted a server we did not start (never killed)."""
        self._drain_tasks: list[asyncio.Task] = []

    @property
    def is_running(self) -> bool:
        if not self.owned:
            return bool(self.base_url)
        return self.process is not None and self.process.returncode is None

    def _make_probe_client(self, base_url: str) -> OpencodeAPIClient:
        return OpencodeAPIClient(
            api_base=base_url,
            username=self.config.username,
            password=self.config.password,
            auth_header=self.config.auth_header,
            # Never route loopback traffic through an outbound proxy.
            proxy="",
        )

    async def _probe(self, base_url: str, timeout: float = 5) -> bool:
        client = self._make_probe_client(base_url)
        try:
            return await client.health(timeout=timeout)
        finally:
            await client.close()

    async def ensure(self) -> str:
        """Ensure a reachable server and return its base URL."""
        if self.is_running and self.base_url and await self._probe(self.base_url):
            return self.base_url

        if not self.config.is_managed:
            base_url = self.config.base_url
            if not await self._probe(base_url, timeout=10):
                raise RuntimeError(
                    f"OpenCode server is not reachable at {base_url}. "
                    "Start it with `opencode serve` or switch to managed mode."
                )
            self.base_url = base_url
            self.owned = False
            return base_url

        return await self._start_managed()

    async def _start_managed(self) -> str:
        config = self.config
        workspace = ensure_workspace(config)

        # Adopt an already-healthy server on the target port instead of
        # fighting over it (e.g. a leftover process or an operator-run one).
        if config.port:
            candidate = config.base_url
            if await self._probe(candidate):
                logger.info(
                    "Reusing existing OpenCode server at %s (not managed by AstrBot).",
                    candidate,
                )
                self.base_url = candidate
                self.port = config.port
                self.owned = False
                return candidate

        executable = _resolve_executable(config.executable)
        port = config.port or _pick_free_port(config.hostname)
        args = [
            executable,
            "serve",
            "--port",
            str(port),
            "--hostname",
            config.hostname or OPENCODE_DEFAULT_HOSTNAME,
            "--print-logs",
        ]
        if config.log_level:
            args += ["--log-level", config.log_level]
        if config.pure_mode:
            args.append("--pure")
        args += config.extra_args

        env = os.environ.copy()
        if config.password:
            env["OPENCODE_SERVER_PASSWORD"] = config.password
        if config.username:
            env["OPENCODE_SERVER_USERNAME"] = config.username
        if config.proxy:
            # OpenCode reads the standard proxy env vars for its *own* outbound
            # traffic (LLM providers, webfetch). Without this, the provider's
            # proxy setting would only affect AstrBot's own API calls to the
            # server, not the model requests made inside it.
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                env[name] = config.proxy
            # Loopback must stay direct or the server would proxy traffic to
            # itself; keep any operator-provided NO_PROXY entries.
            no_proxy = env.get("NO_PROXY") or env.get("no_proxy") or ""
            entries = [p.strip() for p in no_proxy.split(",") if p.strip()]
            for entry in ("localhost", "127.0.0.1", "::1"):
                if entry not in entries:
                    entries.append(entry)
            env["NO_PROXY"] = env["no_proxy"] = ",".join(entries)

        kwargs: dict = {}
        if IS_WINDOWS:
            # Own process group so we can signal the tree without hitting AstrBot.
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True

        logger.info(
            "Starting managed OpenCode server: port=%s workspace=%s permission=%s proxy=%s",
            port,
            workspace,
            config.permission_mode,
            "enabled" if config.proxy else "inherit-env",
        )
        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                cwd=workspace,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
                **kwargs,
            )
        except (OSError, ValueError) as e:
            raise RuntimeError(f"Failed to spawn OpenCode server: {e}") from e

        self.process = process
        self.port = port
        self.owned = True
        # Pipes MUST be drained or the server blocks once the buffer fills.
        self._drain_tasks = [
            asyncio.create_task(self._drain(process.stdout, "stdout")),
            asyncio.create_task(self._drain(process.stderr, "stderr")),
        ]

        base_url = self._compose_base_url(port)
        try:
            await self._wait_healthy(base_url)
        except Exception:
            await self.stop()
            raise
        self.base_url = base_url
        return base_url

    def _compose_base_url(self, port: int) -> str:
        host = self.config.hostname or OPENCODE_DEFAULT_HOSTNAME
        # Bind-any addresses are not connectable targets; talk over loopback.
        if host in ("0.0.0.0", "::", "*"):
            host = "127.0.0.1"
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{port}"

    async def _wait_healthy(self, base_url: str) -> None:
        deadline = asyncio.get_running_loop().time() + self.config.startup_timeout
        client = self._make_probe_client(base_url)
        try:
            while True:
                process = self.process
                if process is not None and process.returncode is not None:
                    raise RuntimeError(
                        f"OpenCode server exited during startup with code "
                        f"{process.returncode}. Check the logs above for details."
                    )
                if await client.health(timeout=5):
                    logger.info("Managed OpenCode server is healthy at %s", base_url)
                    await self._wait_registry(client, deadline)
                    return
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError(
                        f"OpenCode server did not become healthy at {base_url} "
                        f"within {self.config.startup_timeout}s."
                    )
                await asyncio.sleep(HEALTH_POLL_INTERVAL_SEC)
        finally:
            await client.close()

    async def _wait_registry(self, client: OpencodeAPIClient, deadline: float) -> None:
        """Wait until the provider/model registry is populated.

        `/api/health` turns green roughly ten seconds before providers finish
        resolving. Prompting in that window fails with a bare HTTP 401
        ("Missing API key") that looks like a credential problem but is really a
        race, so hold the first turn back until the registry answers.

        Non-fatal: if it never populates we still let the turn proceed rather
        than block the bot on a check that is only an optimisation.
        """
        loop = asyncio.get_running_loop()
        registry_deadline = min(deadline, loop.time() + REGISTRY_WAIT_TIMEOUT_SEC)
        while loop.time() < registry_deadline:
            models = await client.list_models(timeout=5)
            if models:
                logger.info(
                    "OpenCode model registry ready: %d model(s) across %d provider(s).",
                    len(models),
                    len({provider for provider, _ in models}),
                )
                return
            await asyncio.sleep(HEALTH_POLL_INTERVAL_SEC)
        logger.warning(
            "OpenCode model registry was still empty after %ss; continuing anyway. "
            "The first turn may fail with an auth error.",
            REGISTRY_WAIT_TIMEOUT_SEC,
        )

    async def _drain(self, stream: asyncio.StreamReader | None, label: str) -> None:
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.debug("[opencode:%s] %s", label, text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug("OpenCode %s drain ended: %s", label, e)

    async def stop(self) -> None:
        """Terminate the managed process tree (no-op for adopted servers)."""
        process = self.process
        self.base_url = ""

        for task in self._drain_tasks:
            if not task.done():
                task.cancel()
        for task in self._drain_tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._drain_tasks = []

        if process is None or process.returncode is not None:
            self.process = None
            return
        if not self.owned:
            self.process = None
            return

        logger.info("Stopping managed OpenCode server (pid=%s)...", process.pid)
        try:
            await self._terminate_tree(process)
        except Exception as e:
            logger.warning("Failed to stop OpenCode server cleanly: %s", e)
        finally:
            self.process = None

    async def _terminate_tree(self, process: asyncio.subprocess.Process) -> None:
        if IS_WINDOWS:
            # The launcher is a .CMD shim, so the real server is a grandchild:
            # terminate() would orphan it. taskkill /T walks the whole tree.
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(process.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        else:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()

        try:
            await asyncio.wait_for(process.wait(), timeout=GRACEFUL_STOP_TIMEOUT_SEC)
            return
        except asyncio.TimeoutError:
            logger.warning(
                "OpenCode server did not exit within %ss; forcing kill.",
                GRACEFUL_STOP_TIMEOUT_SEC,
            )

        if not IS_WINDOWS:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=GRACEFUL_STOP_TIMEOUT_SEC)


_servers: dict[str, _ManagedServer] = {}
_locks: dict[str, asyncio.Lock] = {}


def _registry_key(config: OpencodeServerConfig) -> str:
    if not config.is_managed:
        return f"external::{config.base_url}"
    return f"managed::{config.workspace_dir}::{config.port}"


async def ensure_server(config: OpencodeServerConfig) -> str:
    """Return a reachable base URL, starting a managed server if necessary.

    Instances are cached per (mode, workspace, port) so concurrent turns share
    one server process instead of racing to spawn duplicates.
    """
    key = _registry_key(config)
    lock = _locks.setdefault(key, asyncio.Lock())
    async with lock:
        server = _servers.get(key)
        if server is None:
            server = _ManagedServer(config)
            _servers[key] = server
        else:
            # Pick up edited provider settings on the next turn.
            server.config = config
        try:
            return await server.ensure()
        except Exception:
            # Drop the failed entry so the next turn retries from scratch.
            _servers.pop(key, None)
            raise


async def shutdown_all() -> None:
    """Stop every managed server. Called from the core lifecycle teardown."""
    servers = list(_servers.values())
    _servers.clear()
    _locks.clear()
    for server in servers:
        try:
            await server.stop()
        except Exception as e:
            logger.warning("Error while shutting down OpenCode server: %s", e)
