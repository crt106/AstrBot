"""Local HTTP bridge that lets OpenCode call back into AstrBot's tools.

OpenCode runs as a separate process, so AstrBot tools (builtin tools and
plugin ``llm_tool`` handlers) are invisible to it. The bridge closes that gap:

- ``tool_shims`` generates one OpenCode custom tool (``.opencode/tool/*.ts``)
  per AstrBot tool; each shim POSTs to this bridge with OpenCode's own
  ``sessionID`` from the tool execution context.
- The runner registers each turn's (OpenCode session id -> ToolSet +
  run context) here before prompting, so an incoming call can be bound to the
  exact conversation that triggered it -- tools like "get group chat history"
  need the originating event.

The server binds to loopback only and every request must carry the shared
secret token, which is regenerated on each AstrBot start.
"""

import asyncio
import secrets
import socket
from dataclasses import dataclass

import mcp
from aiohttp import web

from astrbot.core import logger

BRIDGE_TOKEN_HEADER = "x-astrbot-bridge-token"
TOOL_TIMEOUT_MARGIN_SEC = 30
"""Extra slack on top of the run context's own tool timeout."""


@dataclass
class _TurnBinding:
    """Everything needed to execute this turn's tools in-process."""

    toolset: object
    run_context: object


class OpencodeToolBridge:
    """One loopback aiohttp server shared by all OpenCode runner instances."""

    def __init__(self) -> None:
        self.base_url: str = ""
        self.token: str = secrets.token_hex(16)
        self._turns: dict[str, _TurnBinding] = {}
        self._runner: web.AppRunner | None = None

    @property
    def is_running(self) -> bool:
        return self._runner is not None and bool(self.base_url)

    async def start(self) -> None:
        if self.is_running:
            return
        app = web.Application()
        app.router.add_post("/invoke", self._handle_invoke)
        # Tool-catalog listing, consumed by the Antigravity MCP shim so it can
        # advertise the turn's AstrBot tools dynamically (no generated files).
        app.router.add_post("/tools", self._handle_tools)
        runner = web.AppRunner(app)
        await runner.setup()
        # An ephemeral port avoids colliding with anything the operator runs;
        # shims read the current url/token from a JSON file on every call, so
        # the port changing across restarts is harmless.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        site = web.SockSite(runner, sock)
        await site.start()
        self._runner = runner
        self.base_url = f"http://127.0.0.1:{port}"
        logger.info("AstrBot tool bridge for OpenCode listening at %s", self.base_url)

    async def stop(self) -> None:
        runner = self._runner
        self._runner = None
        self.base_url = ""
        self._turns.clear()
        if runner is not None:
            try:
                await runner.cleanup()
            except Exception as e:
                logger.warning("Failed to stop the AstrBot tool bridge: %s", e)

    def register_turn(self, session_id: str, toolset, run_context) -> None:
        """Bind an OpenCode session to the AstrBot turn that is prompting it."""
        if not session_id:
            return
        self._turns[session_id] = _TurnBinding(toolset=toolset, run_context=run_context)

    def unregister_turn(self, session_id: str) -> None:
        self._turns.pop(session_id, None)

    def _resolve_binding(self, session_id: str) -> _TurnBinding | None:
        binding = self._turns.get(session_id)
        if binding is not None:
            return binding
        # OpenCode subagents (the `task` tool) run in child sessions whose ids
        # were never registered. With a single active turn the call can only
        # belong to it, so route there instead of failing the tool.
        if len(self._turns) == 1:
            only_session, only_binding = next(iter(self._turns.items()))
            logger.debug(
                "Tool bridge call from unregistered OpenCode session %s; "
                "routing to the only active turn (%s).",
                session_id,
                only_session,
            )
            return only_binding
        return None

    async def _handle_invoke(self, request: web.Request) -> web.Response:
        if request.headers.get(BRIDGE_TOKEN_HEADER, "") != self.token:
            return web.json_response(
                {"ok": False, "error": "invalid bridge token"}, status=401
            )
        try:
            payload = await request.json()
        except Exception:
            return web.json_response(
                {"ok": False, "error": "request body must be JSON"}, status=400
            )
        if not isinstance(payload, dict):
            return web.json_response(
                {"ok": False, "error": "request body must be a JSON object"},
                status=400,
            )

        session_id = str(payload.get("session_id", "") or "")
        tool_name = str(payload.get("tool", "") or "")
        args = payload.get("args")
        if not isinstance(args, dict):
            args = {}

        binding = self._resolve_binding(session_id)
        if binding is None:
            return web.json_response(
                {
                    "ok": False,
                    "error": (
                        "No active AstrBot turn is bound to this OpenCode session; "
                        "the AstrBot tools are only callable while a chat turn is "
                        "in progress."
                    ),
                }
            )

        toolset = binding.toolset
        tool = toolset.get_tool(tool_name) if toolset is not None else None
        if tool is None or not getattr(tool, "active", True):
            return web.json_response(
                {
                    "ok": False,
                    "error": f"AstrBot tool {tool_name!r} is not available in this turn.",
                }
            )

        timeout = (
            int(getattr(binding.run_context, "tool_call_timeout", 0) or 120)
            + TOOL_TIMEOUT_MARGIN_SEC
        )
        logger.info(
            "Tool bridge executing AstrBot tool %s (opencode session %s).",
            tool_name,
            session_id,
        )
        try:
            result = await asyncio.wait_for(
                self._collect_tool_output(tool, binding, args), timeout=timeout
            )
        except (asyncio.TimeoutError, TimeoutError):
            return web.json_response(
                {
                    "ok": False,
                    "error": f"AstrBot tool {tool_name!r} timed out after {timeout}s.",
                }
            )
        except Exception as e:
            logger.error(
                "Tool bridge execution of %s failed: %s", tool_name, e, exc_info=True
            )
            return web.json_response({"ok": False, "error": str(e)})
        return web.json_response({"ok": True, "result": result})

    async def _handle_tools(self, request: web.Request) -> web.Response:
        """List the AstrBot tools bound to an active turn, for MCP shims."""
        if request.headers.get(BRIDGE_TOKEN_HEADER, "") != self.token:
            return web.json_response(
                {"ok": False, "error": "invalid bridge token"}, status=401
            )
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        session_id = str((payload or {}).get("session_id", "") or "")
        binding = self._resolve_binding(session_id)
        if binding is None:
            return web.json_response({"ok": False, "error": "no active turn"})
        tools = []
        toolset = binding.toolset
        if toolset is not None:
            for tool in toolset:
                if not getattr(tool, "active", True):
                    continue
                tools.append(
                    {
                        "name": tool.name,
                        "description": (tool.description or "").strip() or tool.name,
                        "parameters": tool.parameters
                        if isinstance(tool.parameters, dict)
                        else {},
                    }
                )
        return web.json_response({"ok": True, "tools": tools})

    @staticmethod
    async def _collect_tool_output(tool, binding: _TurnBinding, args: dict) -> str:
        # Imported lazily: the executor module pulls in the main-agent stack,
        # which would be a circular import at module load time.
        from astrbot.core.astr_agent_tool_exec import FunctionToolExecutor

        pieces: list[str] = []
        sent_direct = False
        async for item in FunctionToolExecutor.execute(
            tool, binding.run_context, **args
        ):
            if item is None:
                # The tool pushed its output straight to the chat (a yield-style
                # llm_tool handler); there is nothing to hand back to the model.
                sent_direct = True
                continue
            if isinstance(item, mcp.types.CallToolResult):
                for content in item.content:
                    if isinstance(content, mcp.types.TextContent):
                        if content.text:
                            pieces.append(content.text)
                    elif isinstance(content, mcp.types.ImageContent):
                        pieces.append(
                            "[the tool returned an image; it was not forwarded "
                            "through the tool bridge]"
                        )
                    else:
                        pieces.append(str(content))
            else:
                pieces.append(str(item))

        if pieces:
            return "\n".join(pieces)
        if sent_direct:
            return (
                "The tool executed successfully and sent its output directly to "
                "the chat; do not repeat it."
            )
        return "The tool executed successfully and returned no output."


_bridge: OpencodeToolBridge | None = None
_bridge_lock = asyncio.Lock()


async def ensure_tool_bridge() -> OpencodeToolBridge:
    """Return the process-wide bridge, starting it on first use."""
    global _bridge
    async with _bridge_lock:
        if _bridge is None:
            _bridge = OpencodeToolBridge()
        if not _bridge.is_running:
            await _bridge.start()
        return _bridge


async def shutdown_tool_bridge() -> None:
    """Stop the bridge. Called from the core lifecycle teardown."""
    global _bridge
    async with _bridge_lock:
        bridge = _bridge
        _bridge = None
    if bridge is not None:
        await bridge.stop()
