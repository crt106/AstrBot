"""Antigravity Agent Runner backed by a headless `agy acp` subprocess.

One ACP process is shared by every chat session (see `acp_connection`); each
AstrBot session (umo) maps to one ACP session that keeps its own conversation
state in agy. AstrBot tools ride along as a session-scoped stdio MCP server
spawned by agy, calling back into the shared AstrBot tool bridge.
"""

import asyncio
import hashlib
import json
import os
import sys
import time
import typing as T
from dataclasses import dataclass, field
from uuid import uuid4

from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    EnvVariable,
    ImageContentBlock,
    McpServerStdio,
    PromptResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
)

import astrbot.core.message.components as Comp
from astrbot import logger
from astrbot.core import astrbot_config, sp
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.provider.entities import (
    LLMResponse,
    ProviderRequest,
    TokenUsage,
)
from astrbot.core.utils.config_number import coerce_int_config
from astrbot.core.utils.media_utils import MediaResolver
from astrbot.core.utils.trace import get_current_span

from ...hooks import BaseAgentRunHooks
from ...message import TextPart
from ...response import AgentResponse, AgentResponseData, AgentStats
from ...run_context import ContextWrapper, TContext
from ..base import AgentState, BaseAgentRunner
from ..opencode.opencode_agent_runner import _literal_escapes_to_newlines
from .acp_connection import (
    AntigravityAcpConnection,
    AntigravityServerConfig,
    ensure_connection,
    invalidate_connection,
    parse_server_config,
)
from .constants import (
    ANTIGRAVITY_BRIDGE_CONFIG_FILENAME,
    ANTIGRAVITY_MCP_SERVER_NAME,
    ANTIGRAVITY_MCP_SHIM_FILENAME,
    ANTIGRAVITY_REPLY_FORMAT_RULE,
    ANTIGRAVITY_SESSION_ID_KEY,
    ANTIGRAVITY_SESSION_MODES,
    ANTIGRAVITY_SESSION_PREFIX,
)
from .mcp_shim import write_mcp_shim

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

_STREAM_END = object()
"""Queue sentinel marking the end of one turn's update stream."""

ANTIGRAVITY_PENDING_TURN_KEY = "__antigravity_pending__"
"""Bridge binding key for the window before the agy session id exists."""

SILENT_TURN_MAX_ATTEMPTS = 3
"""Total attempts for a fully silent turn (first try plus two retries)."""

RETRY_BACKOFF_SEC = 2.0
"""Base backoff before retrying a turn that produced nothing at all."""

ANSWER_NUDGE_PROMPT = (
    "Your previous turn ended after reasoning/tool calls without any final "
    "reply text. Using the results you already have, write your final reply "
    "to the user now. Do not call any more tools."
)
"""Follow-up prompt for a turn that worked but never wrote a reply.

Same situation as the OpenCode runner: the session already holds tool results,
so asking for the answer inside the same session reuses them without
re-executing anything.
"""

_CONTEXT_FILENAME = "GEMINI.md"
"""Workspace context file agy reads for the persona/system prompt.

ACP has no per-prompt system field, so the persona rides the workspace context
file; agy keeps it cached alongside the harness prompt.
"""

_scope_locks: dict[str, asyncio.Lock] = {}
_session_injected_temp_hashes: dict[str, set[str]] = {}
_MAX_TRACKED_TEMP_SESSIONS = 256


def _get_scope_lock(scope_id: str) -> asyncio.Lock:
    """Serialize concurrent turns targeting the same chat session (umo)."""
    lock = _scope_locks.get(scope_id)
    if lock is None:
        lock = asyncio.Lock()
        _scope_locks[scope_id] = lock
    return lock


def _is_transport_error(
    err: Exception | None, connection: AntigravityAcpConnection | None
) -> bool:
    """Whether *err* (or process state) indicates the `agy acp` process died."""
    if connection is not None and not connection.is_alive:
        return True
    if err is None:
        return False
    if isinstance(
        err,
        (BrokenPipeError, ConnectionError, EOFError, ProcessLookupError),
    ):
        return True
    msg = str(err).lower()
    return any(
        needle in msg
        for needle in (
            "broken pipe",
            "connection closed",
            "stream closed",
            "transport closed",
            "eof",
            "process exited",
        )
    )


class AntigravityAgentRunner(BaseAgentRunner[TContext]):
    """Drive an Antigravity session over the ACP stdio protocol."""

    @dataclass
    class _TurnState:
        message_text: str = ""
        """Answer text accumulated from AgentMessageChunk deltas."""
        reasoning_text: str = ""
        tool_names: dict[str, str] = field(default_factory=dict)
        """tool_call_id -> display name (title or tool name)."""
        seen_tool_states: set[str] = field(default_factory=set)
        """`toolCallId:status` pairs already reported, so repeats stay quiet."""
        error_message: str = ""
        failed_tools: dict[str, str] = field(default_factory=dict)
        succeeded_tools: set[str] = field(default_factory=set)
        timed_out: bool = False
        usage: TokenUsage = field(default_factory=TokenUsage)
        context_tokens: int = 0
        """Live context window tokens from ACP UsageUpdate.used (non-cumulative)."""
        tool_calls: dict[str, dict] = field(default_factory=dict)
        """tool_call_id -> {name, arguments, output, error}."""
        tool_spans: dict[str, T.Any] = field(default_factory=dict)
        first_token_time: float = 0.0

    @override
    async def reset(
        self,
        request: ProviderRequest,
        run_context: ContextWrapper[TContext],
        agent_hooks: BaseAgentRunHooks[TContext],
        provider_config: dict,
        **kwargs: T.Any,
    ) -> None:
        self.req = request
        self.streaming = kwargs.get("streaming", False)
        self.final_llm_resp: LLMResponse | None = None
        self._state = AgentState.IDLE
        self.agent_hooks = agent_hooks
        self.run_context = run_context
        self.provider_config = provider_config

        self.server_config: AntigravityServerConfig = parse_server_config(
            provider_config
        )
        self.timeout = coerce_int_config(
            provider_config.get("timeout", 600),
            default=600,
            min_value=10,
            field_name="timeout",
            source="Antigravity config",
        )
        self.model_slug = str(
            provider_config.get("antigravity_model", "") or ""
        ).strip()
        self.thought_level = str(
            provider_config.get("antigravity_thought_level", "") or ""
        ).strip()
        self.session_mode = str(
            provider_config.get("antigravity_permission_mode", "accept-edits")
            or "accept-edits"
        ).strip()
        if self.session_mode not in ANTIGRAVITY_SESSION_MODES:
            self.session_mode = "accept-edits"
        self.permission_reply = self._resolve_permission_reply(provider_config)
        self.show_tool_use = bool(
            provider_config.get("antigravity_show_tool_use", True)
        )
        self.expose_astrbot_tools = bool(
            provider_config.get("antigravity_expose_astrbot_tools", True)
        )
        self.reset_session_each_turn = bool(
            provider_config.get("antigravity_stateless", False)
        )
        self.session_idle_reset_sec = coerce_int_config(
            provider_config.get("antigravity_session_idle_reset_sec", 1800),
            default=1800,
            min_value=0,
            field_name="antigravity_session_idle_reset_sec",
            source="Antigravity config",
        )
        self.session_max_input_tokens = coerce_int_config(
            provider_config.get("antigravity_session_max_input_tokens", 60000),
            default=60000,
            min_value=0,
            field_name="antigravity_session_max_input_tokens",
            source="Antigravity config",
        )

        self.connection: AntigravityAcpConnection | None = None
        self.session_id: str = ""
        self.stats = AgentStats()
        self._scope_id = ""

    def _resolve_permission_reply(self, provider_config: dict) -> str:
        """Decide how to answer ACP permission requests with no human present."""
        configured = str(
            provider_config.get("antigravity_permission_reply", "") or ""
        ).strip()
        if configured in ("once", "always", "reject"):
            return configured
        # Mirror the session permission mode: a default (ask-everything) mode
        # has nobody to ask, so refuse; the permissive modes allow once.
        return "reject" if self.session_mode == "default" else "once"

    def _format_exception(self, err: Exception) -> str:
        err_type = type(err).__name__
        detail = str(err).strip()
        if isinstance(err, (asyncio.TimeoutError, TimeoutError)):
            return (
                f"{err_type}: request timed out after {self.timeout}s. Check the "
                "Antigravity CLI health and logs."
            )
        if isinstance(err, RequestError):
            if "authentication" in detail.lower() or "-32000" in detail:
                return (
                    f"{err_type}: {detail}. Run `agy acp --login` on the server "
                    "to (re)authenticate the Antigravity CLI."
                )
        if detail:
            if detail.startswith(f"{err_type}:"):
                return detail
            return f"{err_type}: {detail}"
        return f"{err_type}: no detailed error message provided."

    @override
    def done(self) -> bool:
        return self._state in (AgentState.DONE, AgentState.ERROR)

    @override
    def get_final_llm_resp(self) -> LLMResponse | None:
        return self.final_llm_resp

    @override
    async def step(self):
        if not self.req:
            raise ValueError("Request is not set. Please call reset() first.")
        if self.done():
            return

        if self._state == AgentState.IDLE:
            try:
                await self.agent_hooks.on_agent_begin(self.run_context)
            except Exception as e:
                logger.error(f"Error in on_agent_begin hook: {e}", exc_info=True)

        self._transition_state(AgentState.RUNNING)

        try:
            async for response in self._execute_request():
                yield response
        except asyncio.CancelledError:
            raise
        except Exception as e:
            err_msg = self._format_exception(e)
            logger.error(f"Antigravity request failed: {err_msg}", exc_info=True)
            yield await self._finish_with_error(err_msg)

    @override
    async def step_until_done(
        self, max_step: int = 30
    ) -> T.AsyncGenerator[AgentResponse, None]:
        if max_step <= 0:
            raise ValueError("max_step must be greater than 0")
        step_count = 0
        while not self.done() and step_count < max_step:
            step_count += 1
            async for resp in self.step():
                yield resp

        if not self.done():
            raise RuntimeError(
                f"Antigravity agent reached max_step ({max_step}) without completion."
            )

    async def _notify_agent_done_hook(self) -> None:
        if not self.final_llm_resp:
            return
        try:
            await self.agent_hooks.on_agent_done(self.run_context, self.final_llm_resp)
        except Exception as e:
            logger.error(f"Error in on_agent_done hook: {e}", exc_info=True)

    async def _finish_with_result(
        self,
        chain: MessageChain,
        role: str,
        usage: TokenUsage | None = None,
        state: _TurnState | None = None,
    ) -> AgentResponse:
        completion_text = chain.get_plain_text() if chain else ""
        self.final_llm_resp = LLMResponse(
            role=role,
            completion_text=completion_text or None,
            result_chain=chain,
            usage=usage,
            reasoning_content=(state.reasoning_text or None) if state else None,
            tools_call_name=(
                [tc["name"] for tc in state.tool_calls.values()] if state else []
            ),
            tools_call_args=(
                [tc.get("arguments") or {} for tc in state.tool_calls.values()]
                if state
                else []
            ),
            tools_call_ids=(list(state.tool_calls) if state else []),
        )
        self._transition_state(AgentState.DONE)
        await self._notify_agent_done_hook()
        return AgentResponse(
            type="llm_result",
            data=AgentResponseData(chain=chain),
        )

    async def _finish_with_error(self, err_msg: str) -> AgentResponse:
        err_text = f"Antigravity request failed: {err_msg}"
        err_chain = MessageChain().message(err_text)
        self.final_llm_resp = LLMResponse(
            role="err",
            completion_text=err_text,
            result_chain=err_chain,
        )
        self._transition_state(AgentState.ERROR)
        await self._notify_agent_done_hook()
        return AgentResponse(
            type="err",
            data=AgentResponseData(chain=err_chain),
        )

    async def _store_session(
        self, scope_id: str, session_id: str, last_used: float, last_input_tokens: int
    ) -> None:
        """Persist the umo -> session mapping with its lifecycle metadata."""
        await sp.put_async(
            scope="umo",
            scope_id=scope_id,
            key=ANTIGRAVITY_SESSION_ID_KEY,
            value={
                "id": session_id,
                "last_used": last_used,
                "last_input_tokens": int(last_input_tokens or 0),
            },
        )

    async def _ensure_session(
        self, connection: AntigravityAcpConnection, mcp_servers
    ) -> str:
        """Return the ACP session id bound to this AstrBot session.

        Mirrors the OpenCode runner's lifecycle policy: a stored session is
        discarded when agy no longer knows it, when it went idle for longer
        than `session_idle_reset_sec`, or when the previous turn's input
        exceeded `session_max_input_tokens`. Resetting is cheap because the
        caller (or a plugin) re-injects context every turn.
        """
        if self.reset_session_each_turn:
            response = await connection.new_session(mcp_servers)
            return response.session_id

        stored = await sp.get_async(
            scope="umo",
            scope_id=self._scope_id,
            key=ANTIGRAVITY_SESSION_ID_KEY,
            default=None,
        )
        session_id = ""
        last_used = 0.0
        last_input_tokens = 0
        if isinstance(stored, dict):
            session_id = str(stored.get("id", "") or "")
            try:
                last_used = float(stored.get("last_used", 0) or 0)
                last_input_tokens = int(stored.get("last_input_tokens", 0) or 0)
            except (TypeError, ValueError):
                last_used, last_input_tokens = 0.0, 0

        now = time.time()
        if (
            session_id
            and self.session_idle_reset_sec > 0
            and last_used > 0
            and now - last_used > self.session_idle_reset_sec
        ):
            logger.info(
                "Antigravity session %s idle for %.0fs (> %ds); starting a fresh "
                "session to cap context growth.",
                session_id,
                now - last_used,
                self.session_idle_reset_sec,
            )
            session_id = ""

        if (
            session_id
            and self.session_max_input_tokens > 0
            and last_input_tokens > self.session_max_input_tokens
        ):
            logger.info(
                "Antigravity session %s consumed %d input tokens last turn "
                "(> %d); starting a fresh session to cap context growth.",
                session_id,
                last_input_tokens,
                self.session_max_input_tokens,
            )
            session_id = ""

        if session_id:
            try:
                await connection.resume_session(session_id, mcp_servers)
                return session_id
            except Exception as e:
                logger.info(
                    "Antigravity session %s could not be resumed (%s); recreating.",
                    session_id,
                    e,
                )

        response = await connection.new_session(mcp_servers)
        session_id = response.session_id
        await self._store_session(self._scope_id, session_id, now, 0)
        return session_id

    async def _build_content_blocks(self) -> list:
        """The prompt's ACP content blocks: text first, then image attachments."""
        blocks: list = []
        prompt_text = self._build_prompt_text()
        if prompt_text:
            blocks.append(TextContentBlock(text=prompt_text))
        for index, image_url in enumerate(self.req.image_urls or []):
            try:
                data = await MediaResolver(
                    image_url, media_type="image"
                ).to_base64_data(strict=True)
                if data is None:
                    logger.warning(
                        "Antigravity image preprocessing was empty; skipping."
                    )
                    continue
                blocks.append(
                    ImageContentBlock(data=data.base64_data, mime_type=data.mime_type)
                )
            except Exception as e:
                logger.warning(
                    "Failed to attach image %d to Antigravity prompt: %s", index, e
                )
        if not blocks:
            blocks.append(
                TextContentBlock(text="Please describe the attached image(s).")
            )
        return blocks

    def _build_prompt_text(self) -> str:
        # ACP has no per-prompt system field (the persona rides the workspace
        # context file), so the user text stays exactly what the user wrote.
        prompt = self.req.prompt or ""
        parts = self.req.extra_user_content_parts or []
        self._pending_temp_hashes: list[str] = []
        if not parts:
            return prompt

        dedup_session = (
            self.session_id
            if (not getattr(self, "reset_session_each_turn", False) and self.session_id)
            else ""
        )
        seen_hashes = (
            _session_injected_temp_hashes.get(dedup_session, set())
            if dedup_session
            else set()
        )
        texts: list[str] = []
        for part in parts:
            if not isinstance(part, TextPart):
                continue
            stripped = part.text.strip()
            if not stripped:
                continue
            # Persistent ACP sessions retain every user prompt in history, so
            # resending an identical mark_as_temp() block (e.g. a daily style
            # card) on every turn wastes context window and bloats token usage.
            if dedup_session and getattr(part, "_no_save", False):
                digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    logger.debug(
                        "Skipping unchanged temp extra part already sent in Antigravity session %s.",
                        dedup_session,
                    )
                    continue
                self._pending_temp_hashes.append(digest)
            texts.append(part.text)
        if not texts:
            return prompt
        return "\n\n".join([prompt, *texts]) if prompt else "\n\n".join(texts)

    def _stream(self, text: str) -> AgentResponse:
        return AgentResponse(
            type="streaming_delta",
            data=AgentResponseData(chain=MessageChain().message(text)),
        )

    async def _execute_request(self):
        scope_id = self.req.session_id or f"{ANTIGRAVITY_SESSION_PREFIX}-{uuid4()}"
        async with _get_scope_lock(scope_id):
            async for response in self._execute_request_locked(scope_id):
                yield response

    async def _execute_request_locked(self, scope_id: str):
        from ..opencode.tool_bridge import ensure_tool_bridge

        workspace = self.server_config.workspace
        workspace.mkdir(parents=True, exist_ok=True)
        self._scope_id = scope_id

        self._sync_workspace_context()

        mcp_servers = None
        bridge = None
        toolset = self.req.func_tool
        if self.expose_astrbot_tools and toolset is not None and not toolset.empty():
            try:
                bridge = await ensure_tool_bridge()
                bridge_cfg_tmp = (
                    workspace
                    / f".{ANTIGRAVITY_BRIDGE_CONFIG_FILENAME}.{uuid4().hex}.tmp"
                )
                bridge_cfg_tmp.write_text(
                    json.dumps({"url": bridge.base_url, "token": bridge.token}) + "\n",
                    encoding="utf-8",
                )
                os.replace(
                    bridge_cfg_tmp, workspace / ANTIGRAVITY_BRIDGE_CONFIG_FILENAME
                )
                if write_mcp_shim(workspace):
                    logger.info(
                        "Wrote the Antigravity MCP tool shim into the workspace."
                    )
                # Bind the MCP shim to this chat's scope_id (known before
                # session/new), so concurrent chats route tool calls directly
                # to their own toolset & run_context without colliding.
                mcp_servers = [
                    McpServerStdio(
                        name=ANTIGRAVITY_MCP_SERVER_NAME,
                        command=sys.executable,
                        args=[str(workspace / ANTIGRAVITY_MCP_SHIM_FILENAME)],
                        env=[EnvVariable(name="ASTRBOT_SESSION_ID", value=scope_id)],
                    )
                ]
            except Exception as e:
                logger.warning(
                    "Failed to expose AstrBot tools to Antigravity: %s",
                    e,
                    exc_info=True,
                )
                mcp_servers = None

        if bridge is not None:
            # Register before session/new because agy preloads session MCP
            # servers and immediately queries tools/list during session/new.
            bridge.register_turn(scope_id, toolset, self.run_context)

        try:
            self.connection = await ensure_connection(self.server_config)
            try:
                self.session_id = await self._ensure_session(
                    self.connection, mcp_servers
                )
            except Exception as e:
                if not _is_transport_error(e, self.connection):
                    raise
                logger.warning(
                    "Antigravity ACP connection died during session setup (%s); "
                    "respawning and retrying once.",
                    e,
                )
                await invalidate_connection(self.server_config, self.connection)
                self.connection = await ensure_connection(self.server_config)
                self.session_id = await self._ensure_session(
                    self.connection, mcp_servers
                )

            await self._apply_session_options()

            state = self._TurnState()
            blocks = await self._build_content_blocks()
            recovered_transport = False
            for attempt in range(SILENT_TURN_MAX_ATTEMPTS):
                if attempt:
                    logger.warning(
                        "Antigravity turn produced no output at all; retry %d/%d "
                        "(session=%s).",
                        attempt,
                        SILENT_TURN_MAX_ATTEMPTS - 1,
                        self.session_id,
                    )
                    await asyncio.sleep(RETRY_BACKOFF_SEC * attempt)
                    state = self._TurnState()

                async for response in self._run_turn(state, blocks):
                    yield response

                # If the agy subprocess crashed mid-turn before producing any
                # reply text, respawn once and replay the prompt.
                if (
                    not state.message_text.strip()
                    and not recovered_transport
                    and (
                        (self.connection is not None and not self.connection.is_alive)
                        or (
                            state.error_message
                            and any(
                                needle in state.error_message.lower()
                                for needle in (
                                    "broken pipe",
                                    "connection closed",
                                    "stream closed",
                                    "transport closed",
                                    "eof",
                                )
                            )
                        )
                    )
                ):
                    recovered_transport = True
                    logger.warning(
                        "Antigravity ACP process exited mid-turn (%s); respawning "
                        "and retrying once.",
                        state.error_message or "process terminated",
                    )
                    await invalidate_connection(self.server_config, self.connection)
                    self.connection = await ensure_connection(self.server_config)
                    self.session_id = await self._ensure_session(
                        self.connection, mcp_servers
                    )
                    await self._apply_session_options()
                    blocks = await self._build_content_blocks()
                    state = self._TurnState()
                    async for response in self._run_turn(state, blocks):
                        yield response

                if not self._turn_was_silent(state):
                    break

            if (
                not self.reset_session_each_turn
                and self.session_id
                and getattr(self, "_pending_temp_hashes", None)
                and not state.error_message
            ):
                bucket = _session_injected_temp_hashes.setdefault(
                    self.session_id, set()
                )
                bucket.update(self._pending_temp_hashes)
                while len(_session_injected_temp_hashes) > _MAX_TRACKED_TEMP_SESSIONS:
                    _session_injected_temp_hashes.pop(
                        next(iter(_session_injected_temp_hashes))
                    )

            if self._turn_needs_answer_nudge(state):
                logger.warning(
                    "Antigravity turn produced reasoning/tool calls but no reply "
                    "text; nudging the model for a final answer (session=%s).",
                    self.session_id,
                )
                async for response in self._run_turn(
                    state, [TextContentBlock(text=ANSWER_NUDGE_PROMPT)]
                ):
                    yield response

            yield await self._finalize(state)
        finally:
            if bridge is not None:
                bridge.unregister_turn(scope_id)

    def _sync_workspace_context(self) -> None:
        """Write the persona + reply rule into the workspace context file.

        ACP carries no per-prompt system prompt; agy reads this file as part
        of its harness prompt, so the persona applies with harness-level
        caching instead of being re-sent every turn.
        """
        base = (self.req.system_prompt or "").strip()
        content = (
            f"{base}\n\n{ANTIGRAVITY_REPLY_FORMAT_RULE}\n"
            if base
            else f"{ANTIGRAVITY_REPLY_FORMAT_RULE}\n"
        )
        target = self.server_config.workspace / _CONTEXT_FILENAME
        try:
            if target.exists() and target.read_text(encoding="utf-8") == content:
                return
            tmp = (
                self.server_config.workspace / f".{_CONTEXT_FILENAME}.{uuid4().hex}.tmp"
            )
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, target)
        except OSError as e:
            logger.warning("Failed to write the Antigravity context file: %s", e)

    async def _apply_session_options(self) -> None:
        """Push model / thought level / permission mode onto this session.

        Each option is applied independently so one unsupported setting never
        skips the others.
        """
        connection = self.connection
        if connection is None or connection.conn is None:
            return
        conn = connection.conn

        if self.model_slug:
            try:
                await conn.set_config_option("model", self.session_id, self.model_slug)
            except Exception as e:
                logger.warning(
                    "Failed to set Antigravity model %r: %s", self.model_slug, e
                )

        if self.thought_level:
            try:
                await conn.set_config_option(
                    "thought_level", self.session_id, self.thought_level
                )
            except Exception as e:
                logger.warning(
                    "Failed to set Antigravity thought_level %r: %s",
                    self.thought_level,
                    e,
                )

        target_mode = self.session_mode
        if target_mode != "default":
            available = connection.available_modes
            if available is not None and target_mode not in available:
                fallback = "accept-edits" if "accept-edits" in available else ""
                if connection.should_warn_unsupported_mode(target_mode):
                    logger.warning(
                        "Antigravity mode %r is unavailable on this host "
                        "(available=%s); %s (permission auto-reply '%s' remains active).",
                        target_mode,
                        sorted(available),
                        f"falling back to {fallback!r}"
                        if fallback
                        else "keeping 'default'",
                        self.permission_reply,
                    )
                target_mode = fallback
            if target_mode and target_mode != "default":
                try:
                    await conn.set_session_mode(self.session_id, target_mode)
                except Exception as e:
                    if connection.should_warn_unsupported_mode(target_mode):
                        logger.warning(
                            "Failed to set Antigravity mode %r: %s "
                            "(permission auto-reply '%s' remains active).",
                            target_mode,
                            e,
                            self.permission_reply,
                        )

    @staticmethod
    def _turn_was_silent(state: _TurnState) -> bool:
        return not (
            state.message_text
            or state.reasoning_text
            or state.tool_names
            or state.error_message
            or state.timed_out
        )

    def _turn_needs_answer_nudge(self, state: _TurnState) -> bool:
        """A turn that did work but never produced user-visible text."""
        if self._turn_was_silent(state):
            return False
        if state.error_message or state.timed_out:
            return False
        return not state.message_text.strip()

    def _select_permission_option(self, options) -> str:
        """Pick the option id matching the configured auto-reply policy."""
        by_kind = {option.kind: option for option in options}
        if self.permission_reply == "reject":
            return ""
        if self.permission_reply == "always":
            for kind in ("allow_always", "allow_once"):
                option = by_kind.get(kind)
                if option is not None:
                    return option.option_id
        for kind in ("allow_once", "allow_always"):
            option = by_kind.get(kind)
            if option is not None:
                return option.option_id
        return ""

    async def _run_turn(self, state: _TurnState, blocks: list):
        connection = self.connection
        assert connection is not None and connection.conn is not None
        if not self.stats.start_time:
            self.stats.start_time = time.time()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout

        queue: asyncio.Queue = asyncio.Queue()
        client = connection.client

        def on_update(update) -> None:
            queue.put_nowait(update)

        def on_permission(tool_call, options) -> str:
            title = tool_call.title or tool_call.name or tool_call.tool_call_id
            selected = self._select_permission_option(options)
            logger.info(
                "Auto-replying '%s' to Antigravity permission request (%s) for "
                "session %s.",
                self.permission_reply,
                title,
                self.session_id,
            )
            return selected

        client.register(self.session_id, on_update, on_permission)
        prompt_task: asyncio.Task | None = None
        try:
            prompt_task = asyncio.create_task(
                connection.conn.prompt(self.session_id, prompt=blocks)
            )
            # Push a sentinel once the prompt RPC settles so every update
            # queued before completion is drained in FIFO order with zero
            # tail wait.
            prompt_task.add_done_callback(lambda _: queue.put_nowait(_STREAM_END))
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    state.timed_out = True
                    break
                try:
                    update = await asyncio.wait_for(
                        queue.get(), timeout=min(remaining, 2.0)
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    if prompt_task.done() and queue.empty():
                        break
                    continue
                if update is _STREAM_END:
                    break
                for response in self._handle_update(update, state):
                    yield response
        finally:
            client.unregister(self.session_id)

        if state.timed_out:
            logger.warning(
                "Antigravity turn timed out after %ss (session=%s); cancelling.",
                self.timeout,
                self.session_id,
            )
            try:
                await connection.conn.cancel(self.session_id)
            except Exception as e:
                logger.warning("Failed to cancel the Antigravity turn: %s", e)

        await self._collect_prompt_result(prompt_task, state)

    async def _collect_prompt_result(
        self, prompt_task: asyncio.Task | None, state: _TurnState
    ) -> None:
        """Fold the prompt call's outcome (usage, stop reason) into the state."""
        if prompt_task is None:
            return
        if not prompt_task.done():
            prompt_task.cancel()
            try:
                await prompt_task
            except (asyncio.CancelledError, Exception):
                pass
            return
        try:
            response: PromptResponse = prompt_task.result()
        except asyncio.CancelledError:
            return
        except Exception as e:
            if not state.error_message:
                state.error_message = self._format_exception(e)
            return

        usage = getattr(response, "usage", None)
        if usage is not None:
            input_tokens = int(usage.input_tokens or 0)
            output_tokens = int(usage.output_tokens or 0)
            thought_tokens = int(usage.thought_tokens or 0)
            cached_read_tokens = int(usage.cached_read_tokens or 0)
            total_tokens = int(getattr(usage, "total_tokens", 0) or 0)

            # agy 1.5.x reports non-overlapping counts where
            # total_tokens == input_tokens + cached_read_tokens + output_tokens
            # (with thought_tokens already accounted for outside input).
            # Other ACP servers may include cached_read_tokens inside input_tokens.
            if (
                total_tokens > 0
                and input_tokens + cached_read_tokens + output_tokens == total_tokens
            ):
                input_other = input_tokens
            else:
                input_other = input_tokens + thought_tokens - cached_read_tokens
                if input_other < 0:
                    input_other = input_tokens

            state.usage = TokenUsage(
                input_other=input_other,
                input_cached=cached_read_tokens,
                output=output_tokens,
            )

    def _handle_update(self, update, state: _TurnState) -> list[AgentResponse]:
        """Map one ACP session/update notification to progress output."""
        responses: list[AgentResponse] = []

        if isinstance(update, AgentMessageChunk):
            delta = getattr(update.content, "text", "") or ""
            if not delta:
                return responses
            if not state.first_token_time:
                state.first_token_time = time.time()
            state.message_text += delta
            if self.streaming:
                responses.append(self._stream(delta))
            return responses

        if isinstance(update, AgentThoughtChunk):
            delta = getattr(update.content, "text", "") or ""
            if delta:
                if not state.first_token_time:
                    state.first_token_time = time.time()
                state.reasoning_text += delta
            return responses

        if isinstance(update, (ToolCallStart, ToolCallProgress)):
            responses.extend(self._handle_tool_update(update, state))
            return responses

        if isinstance(update, UsageUpdate):
            # UsageUpdate.used reports the live tokens currently in the context
            # window (whereas PromptResponse.usage is cumulative across all tool
            # steps in the turn). Keep the latest value for context tracking.
            used = getattr(update, "used", None)
            if isinstance(used, int) and used > 0:
                state.context_tokens = used
            return responses

        return responses

    def _handle_tool_update(self, update, state: _TurnState) -> list[AgentResponse]:
        """Track a tool call's lifecycle across its repeated updates."""
        call_id = update.tool_call_id or f"tool-{len(state.tool_calls)}"
        tool = update.name or "tool"
        status = update.status or ""
        title = update.title or tool

        seen_key = f"{call_id}:{status}"
        if seen_key in state.seen_tool_states:
            return []
        state.seen_tool_states.add(seen_key)
        state.tool_names[call_id] = title

        responses: list[AgentResponse] = []
        if status in ("pending", "in_progress"):
            raw_input = update.raw_input if isinstance(update.raw_input, dict) else {}
            entry = state.tool_calls.setdefault(
                call_id, {"name": tool, "arguments": raw_input}
            )
            entry.setdefault("arguments", raw_input)
            if status == "in_progress" and call_id not in state.tool_spans:
                span = self._start_tool_span(tool, raw_input)
                if span is not None:
                    state.tool_spans[call_id] = span
                if self.show_tool_use and self.streaming:
                    responses.append(self._stream(f"\n> 🔧 {title}\n"))
        elif status == "completed":
            state.succeeded_tools.add(tool)
            output = self._tool_output_text(update)
            entry = state.tool_calls.setdefault(
                call_id, {"name": tool, "arguments": {}}
            )
            entry["output"] = output
            self._finish_tool_span(state, call_id, output=output)
        elif status == "failed":
            output = self._tool_output_text(update)
            message = output or "tool failed"
            logger.debug("Antigravity tool %s failed: %s", tool, message)
            state.failed_tools.setdefault(tool, message)
            entry = state.tool_calls.setdefault(
                call_id, {"name": tool, "arguments": {}}
            )
            entry["error"] = message
            self._finish_tool_span(state, call_id, error=message)
            if self.show_tool_use and self.streaming:
                responses.append(self._stream(f"\n> ⚠️ {title} failed\n"))
        return responses

    @staticmethod
    def _tool_output_text(update) -> str:
        """Flatten a tool update's content blocks into display text."""
        pieces: list[str] = []
        for block in update.content or []:
            text = getattr(getattr(block, "content", None), "text", None)
            if not text:
                text = getattr(block, "text", None)
            if isinstance(text, str) and text:
                pieces.append(text)
        if pieces:
            return "\n".join(pieces)
        raw_output = getattr(update, "raw_output", None)
        if isinstance(raw_output, dict):
            output = raw_output.get("output")
            if isinstance(output, str) and output:
                return output
        return ""

    def _resolve_trace_parent(self):
        """Find the span that tool-call spans should nest under."""
        event = getattr(getattr(self.run_context, "context", None), "event", None)
        if event is not None:
            span = getattr(event, "_llm_agent_span", None)
            if span is not None:
                return span
        parent = get_current_span()
        if parent is not None:
            return parent
        return event.trace if event is not None else None

    def _start_tool_span(self, tool: str, tool_input: object):
        if not astrbot_config.get("trace_enable", False):
            return None
        parent = self._resolve_trace_parent()
        if parent is None:
            return None
        span = parent.child(tool, span_type="tool_call")
        if isinstance(tool_input, dict) and tool_input:
            span.set_input(**tool_input)
        return span

    @staticmethod
    def _finish_tool_span(
        state: _TurnState, call_id: str, output: object = None, error: str | None = None
    ) -> None:
        span = state.tool_spans.pop(call_id, None)
        if span is None or span.finished_at is not None:
            return
        if error:
            span.finish(status="error", error=str(error)[:2000])
        else:
            span.set_output(result=str(output)[:4000] if output is not None else "")
            span.finish()

    async def _finalize(self, state: _TurnState) -> AgentResponse:
        for span in state.tool_spans.values():
            if span.finished_at is None:
                span.finish(
                    status="error", error="turn ended before the tool call completed"
                )
        state.tool_spans.clear()

        self.stats.end_time = time.time()
        self.stats.token_usage = state.usage
        context_tokens = state.context_tokens or state.usage.input
        self.stats.current_context_tokens = context_tokens
        if state.first_token_time and self.stats.start_time:
            self.stats.time_to_first_token = (
                state.first_token_time - self.stats.start_time
            )

        if not self.reset_session_each_turn and self.session_id:
            try:
                await self._store_session(
                    self._scope_id,
                    self.session_id,
                    self.stats.end_time,
                    context_tokens,
                )
            except Exception as e:
                logger.debug("Failed to update Antigravity session usage: %s", e)

        text = state.message_text.strip()
        if text:
            raw_text = text
            text = _literal_escapes_to_newlines(text)
            if text != raw_text:
                logger.debug(
                    "Antigravity reply contained literal newline escapes; "
                    "normalized to real line breaks (session=%s).",
                    self.session_id,
                )
        usage = state.usage if state.usage.total else None
        logger.debug(
            "Antigravity turn finished: session=%s tokens=%s stop=%s",
            self.session_id,
            state.usage.total,
            "timeout" if state.timed_out else "ok",
        )

        if not text and state.error_message:
            return await self._finish_with_error(state.error_message)

        notes: list[str] = []
        if state.error_message:
            notes.append(f"Antigravity reported an error: {state.error_message}")
        if state.timed_out:
            notes.append(
                f"Antigravity turn timed out after {self.timeout}s. Returning partial result."
            )

        chain = MessageChain()
        if text:
            chain = MessageChain(chain=[Comp.Plain(text)])
        if not chain.chain and not notes:
            logger.warning("Antigravity returned no text content for this turn.")
            chain = MessageChain(
                chain=[Comp.Plain("Antigravity returned an empty response.")]
            )

        for note in notes:
            if chain.chain and isinstance(chain.chain[-1], Comp.Plain):
                last = chain.chain[-1]
                last.text = f"{last.text}\n\n{note}" if last.text else note
            else:
                chain.chain.append(Comp.Plain(note))

        role = "err" if (state.timed_out or state.error_message) else "assistant"
        return await self._finish_with_result(chain, role, usage, state)
