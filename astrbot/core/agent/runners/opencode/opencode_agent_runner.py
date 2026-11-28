"""OpenCode Agent Runner backed by a headless `opencode serve` instance."""

import asyncio
import contextlib
import hashlib
import re
import sys
import time
import typing as T
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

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
from ...response import AgentResponseData, AgentStats
from ...run_context import ContextWrapper, TContext
from ..base import AgentResponse, AgentState, BaseAgentRunner
from .constants import (
    OPENCODE_DELTA_REASONING_FIELD,
    OPENCODE_DELTA_TEXT_FIELD,
    OPENCODE_EVENT_PART_DELTA,
    OPENCODE_EVENT_PART_UPDATED,
    OPENCODE_EVENT_SESSION_ERROR,
    OPENCODE_EVENT_SESSION_IDLE,
    OPENCODE_HEARTBEAT_EVENT,
    OPENCODE_PART_TYPE_REASONING,
    OPENCODE_PART_TYPE_TEXT,
    OPENCODE_REPLY_FORMAT_RULE,
    OPENCODE_SERVER_READY_EVENT,
    OPENCODE_SESSION_ID_KEY,
    OPENCODE_SESSION_PREFIX,
)
from .opencode_api_client import OpencodeAPIClient
from .opencode_server_manager import (
    OpencodeServerConfig,
    ensure_server,
    parse_server_config,
    resolve_session_directory,
)
from .tool_bridge import OpencodeToolBridge, ensure_tool_bridge
from .tool_shims import sync_tool_shims

_OPENCODE_SESSION_INJECTED_TEMP_HASHES: dict[str, set[str]] = {}
_MAX_TRACKED_TEMP_SESSIONS = 256

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

ATTACHMENTS_DIRNAME = "attachments"
READY_BARRIER_TIMEOUT_SEC = 30
EVENT_POLL_SEC = 2.0
"""Event wait slice, so a completed prompt call is noticed without an idle event."""
RETRY_BACKOFF_SEC = 2.0
"""Base backoff before retrying a turn that produced nothing at all."""
SILENT_TURN_MAX_ATTEMPTS = 3
"""Total attempts for a fully silent turn (first try plus two retries)."""
ANSWER_NUDGE_PROMPT = (
    "Your previous turn ended after reasoning/tool calls without any final "
    "reply text. Using the results you already have, write your final reply "
    "to the user now. Do not call any more tools."
)
"""Follow-up prompt for a turn that worked but never wrote a reply.

Unlike the silent-turn retry, tools may already have run, so the original
prompt must not be replayed; asking for the answer inside the same session
reuses the tool results without re-executing anything.
"""
_STREAM_END = object()
"""Queue sentinel marking the end of the event stream."""


class OpencodeAgentRunner(BaseAgentRunner[TContext]):
    """Drive an OpenCode session over the server's HTTP + SSE API.

    One OpenCode session is kept per AstrBot session (umo) so the coding agent
    retains its own conversation state and workspace context across turns.
    """

    @dataclass
    class _TurnState:
        text_blocks: list[str] = field(default_factory=list)
        """Final text, replaced by the prompt response once the turn returns."""
        part_types: dict[str, str] = field(default_factory=dict)
        """partID -> part type, learned from message.part.updated events."""
        part_texts: dict[str, str] = field(default_factory=dict)
        """partID -> text assembled from that part's deltas, in arrival order.

        Fallback if the prompt response has no text. Reasoning parts stream
        under the same delta field as text parts, so only entries whose part
        type is confirmed `text` may ever reach the reply.
        """
        streamed_chars: int = 0
        tool_names: dict[str, str] = field(default_factory=dict)
        seen_tool_states: set[str] = field(default_factory=set)
        """`callID:status` pairs already reported, so repeats stay quiet."""
        error_message: str = ""
        failed_tools: dict[str, str] = field(default_factory=dict)
        """tool name -> first failure reason."""
        succeeded_tools: set[str] = field(default_factory=set)
        """Tools that completed at least once, used to drop recovered failures."""
        timed_out: bool = False
        usage: TokenUsage = field(default_factory=TokenUsage)
        cost: float = 0.0
        reasoning_text: str = ""
        """Reasoning deltas, accumulated for the trace span only."""
        tool_calls: dict[str, dict] = field(default_factory=dict)
        """callID -> {name, arguments, output, error} for the final response."""
        tool_spans: dict[str, T.Any] = field(default_factory=dict)
        """callID -> still-open trace span for that tool call."""
        first_token_time: float = 0.0
        """When the first text or reasoning delta arrived (monotonic clock)."""

        def answer_text_from_deltas(self) -> str:
            """Join streamed content from parts confirmed as answer text."""
            blocks = [
                text
                for part_id, text in self.part_texts.items()
                if self.part_types.get(part_id) == OPENCODE_PART_TYPE_TEXT
                and text.strip()
            ]
            return "\n\n".join(blocks)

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

        self.server_config: OpencodeServerConfig = parse_server_config(provider_config)
        self.timeout = coerce_int_config(
            provider_config.get("timeout", 600),
            default=600,
            min_value=10,
            field_name="timeout",
            source="OpenCode config",
        )
        self.agent_name = str(provider_config.get("opencode_agent", "") or "")
        self.model_ref = self._parse_model_ref(
            str(provider_config.get("opencode_model", "") or "")
        )
        self.model_variant = str(
            provider_config.get("opencode_model_variant", "") or ""
        ).strip()
        self.show_tool_use = bool(provider_config.get("opencode_show_tool_use", True))
        self.expose_astrbot_tools = bool(
            provider_config.get("opencode_expose_astrbot_tools", True)
        )
        self.permission_reply = self._resolve_permission_reply(provider_config)
        self.reset_session_each_turn = bool(
            provider_config.get("opencode_stateless", False)
        )
        # Session lifecycle: cap how much context one OpenCode session can
        # accumulate. 0 disables the respective reset.
        self.session_idle_reset_sec = coerce_int_config(
            provider_config.get("opencode_session_idle_reset_sec", 1800),
            default=1800,
            min_value=0,
            field_name="opencode_session_idle_reset_sec",
            source="OpenCode config",
        )
        self.session_max_input_tokens = coerce_int_config(
            provider_config.get("opencode_session_max_input_tokens", 60000),
            default=60000,
            min_value=0,
            field_name="opencode_session_max_input_tokens",
            source="OpenCode config",
        )

        self.api_client: OpencodeAPIClient | None = None
        self.session_id: str = ""
        self.stats = AgentStats()
        self._scope_id = ""
        self._session_workspace = ""

    @staticmethod
    def _parse_model_ref(raw: str) -> dict[str, str] | None:
        """Parse `provider/model` into the legacy prompt endpoint's model ref.

        The field is `modelID`, not the v2 `id`; sending the v2 shape makes the
        server drop the model silently.
        """
        raw = raw.strip()
        if not raw:
            return None
        parts = raw.split("/")
        if len(parts) < 2:
            logger.warning(
                "OpenCode model %r must be in 'provider/model' form; ignoring it.", raw
            )
            return None
        return {"providerID": parts[0], "modelID": "/".join(parts[1:])}

    def _resolve_permission_reply(self, provider_config: dict) -> str:
        """Decide how to answer permission prompts with no human present."""
        configured = str(
            provider_config.get("opencode_permission_reply", "") or ""
        ).strip()
        if configured in ("once", "always", "reject"):
            return configured
        # Mirror the workspace permission preset: a read-only workspace should
        # refuse anything that still manages to ask.
        return "reject" if self.server_config.permission_mode == "readonly" else "once"

    def _format_exception(self, err: Exception) -> str:
        err_type = type(err).__name__
        detail = str(err).strip()
        if isinstance(err, (asyncio.TimeoutError, TimeoutError)):
            return (
                f"{err_type}: request timed out after {self.timeout}s. "
                "Check the OpenCode server health and logs."
            )
        if detail:
            if detail.startswith(f"{err_type}:"):
                return detail
            return f"{err_type}: {detail}"
        return f"{err_type}: no detailed error message provided."

    async def close(self) -> None:
        """Release the HTTP client. The shared server keeps running."""
        client = self.api_client
        if client is not None and not client.is_closed:
            try:
                await client.close()
            except Exception as e:
                logger.warning(
                    "Failed to close OpencodeAPIClient during runner shutdown: %s",
                    e,
                    exc_info=True,
                )
        self.api_client = None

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
            # Let the caller own cancellation semantics.
            raise
        except Exception as e:
            err_msg = self._format_exception(e)
            logger.error(f"OpenCode request failed: {err_msg}", exc_info=True)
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
                f"OpenCode agent reached max_step ({max_step}) without completion."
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
        err_text = f"OpenCode request failed: {err_msg}"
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
        self,
        scope_id: str,
        session_id: str,
        workspace: str,
        last_used: float,
        last_input_tokens: int,
    ) -> None:
        """Persist the umo -> session mapping with its lifecycle metadata."""
        await sp.put_async(
            scope="umo",
            scope_id=scope_id,
            key=OPENCODE_SESSION_ID_KEY,
            value={
                "id": session_id,
                "directory": workspace,
                "last_used": last_used,
                "last_input_tokens": int(last_input_tokens or 0),
            },
        )

    async def _ensure_session(self, scope_id: str, workspace: str) -> str:
        """Return the OpenCode session id bound to this AstrBot session.

        The session is created bare: model and agent are supplied per prompt,
        because the creation endpoint's model ref is the v2 one and setting it
        there does not actually take effect.

        A stored session is discarded when it went stale (workspace moved or
        deleted server-side) or when a lifecycle policy trips: idle for longer
        than `session_idle_reset_sec`, or the previous turn's input exceeded
        `session_max_input_tokens`. Resetting is cheap here because the caller
        (or a plugin) re-injects the relevant context on every turn, while the
        server-side history only ever grows.
        """
        assert self.api_client is not None

        if self.reset_session_each_turn:
            return await self.api_client.create_session(directory=workspace)

        stored = await sp.get_async(
            scope="umo",
            scope_id=scope_id,
            key=OPENCODE_SESSION_ID_KEY,
            default=None,
        )
        session_id = ""
        stored_dir = ""
        last_used = 0.0
        last_input_tokens = 0
        if isinstance(stored, dict):
            session_id = str(stored.get("id", "") or "")
            stored_dir = str(stored.get("directory", "") or "")
            try:
                last_used = float(stored.get("last_used", 0) or 0)
                last_input_tokens = int(stored.get("last_input_tokens", 0) or 0)
            except (TypeError, ValueError):
                last_used, last_input_tokens = 0.0, 0
        elif isinstance(stored, str):
            # Backward compatibility with a plain session-id value.
            session_id = stored

        # A session is pinned to the directory it was created in; if the operator
        # repointed the workspace, the old session is no longer usable.
        if session_id and stored_dir and stored_dir != workspace:
            logger.info(
                "OpenCode workspace changed (%s -> %s); creating a new session.",
                stored_dir,
                workspace,
            )
            session_id = ""

        now = time.time()
        if (
            session_id
            and self.session_idle_reset_sec > 0
            and last_used > 0
            and now - last_used > self.session_idle_reset_sec
        ):
            logger.info(
                "OpenCode session %s idle for %.0fs (> %ds); starting a fresh "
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
                "OpenCode session %s consumed %d input tokens last turn (> %d); "
                "starting a fresh session to cap context growth.",
                session_id,
                last_input_tokens,
                self.session_max_input_tokens,
            )
            session_id = ""

        if session_id and not await self.api_client.session_exists(session_id):
            logger.info(
                "OpenCode session %s no longer exists on the server; recreating.",
                session_id,
            )
            session_id = ""

        if session_id:
            return session_id

        session_id = await self.api_client.create_session(directory=workspace)
        await self._store_session(scope_id, session_id, workspace, now, 0)
        return session_id

    async def _build_attachments(self, workspace: str) -> list[dict[str, str]]:
        """Materialize request media inside the workspace as file:// URIs.

        Files are written into the workspace so they stay readable even when the
        permission preset denies access to external directories.
        """
        image_urls = self.req.image_urls or []
        if not image_urls:
            return []
        if not workspace:
            # External server with an unknown filesystem: we cannot place files
            # anywhere it is able to read them.
            logger.warning(
                "Skipping %d OpenCode image attachment(s): no workspace directory is "
                "configured for this external server.",
                len(image_urls),
            )
            return []
        if not self.server_config.is_managed and not Path(workspace).is_dir():
            logger.warning(
                "Skipping OpenCode image attachment(s): workspace %s is not a local "
                "directory, so the remote server could not read the files.",
                workspace,
            )
            return []

        attach_dir = Path(workspace) / ATTACHMENTS_DIRNAME
        try:
            attach_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.warning("Failed to create OpenCode attachments dir: %s", e)
            return []

        attachments: list[dict[str, str]] = []
        for index, image_url in enumerate(image_urls):
            try:
                data = await MediaResolver(
                    image_url, media_type="image"
                ).to_base64_data(strict=True)
                if data is None:
                    logger.warning("OpenCode image preprocessing was empty; skipping.")
                    continue
                suffix = (data.mime_type.split("/", 1)[-1] or "png").lower()
                if suffix == "jpeg":
                    suffix = "jpg"
                target = attach_dir / f"{uuid4().hex}_{index}.{suffix}"
                target.write_bytes(data.to_bytes())
                # Legacy FilePartInput: {type, mime, url, filename}
                attachments.append(
                    {
                        "type": "file",
                        "mime": data.mime_type,
                        "url": target.as_uri(),
                        "filename": target.name,
                    }
                )
            except Exception as e:
                logger.warning("Failed to attach image to OpenCode prompt: %s", e)
        return attachments

    def _build_prompt_text(self) -> str:
        # The system prompt goes in the request's own `system` field, so the
        # user text stays exactly what the user wrote.
        prompt = self.req.prompt or ""
        parts = self.req.extra_user_content_parts or []
        self._pending_temp_hashes: list[str] = []
        if not parts:
            return prompt

        # Plugin-injected context (via OnLLMRequestEvent hooks) is appended
        # after the user's own text, in order -- the same layout the internal
        # tool-loop runner uses (prompt block first, then extra parts).
        # Persistent OpenCode sessions retain every user prompt in history, so
        # unchanged `mark_as_temp()` blocks are deduplicated per session_id.
        dedup_session = (
            self.session_id
            if (not getattr(self, "reset_session_each_turn", False) and self.session_id)
            else ""
        )
        seen_hashes = (
            _OPENCODE_SESSION_INJECTED_TEMP_HASHES.get(dedup_session, set())
            if dedup_session
            else set()
        )
        texts: list[str] = []
        for part in parts:
            if isinstance(part, TextPart):
                stripped = part.text.strip()
                if stripped:
                    if dedup_session and getattr(part, "_no_save", False):
                        digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
                        if digest in seen_hashes:
                            logger.debug(
                                "Skipping unchanged temp extra part already sent in OpenCode session %s.",
                                dedup_session,
                            )
                            continue
                        self._pending_temp_hashes.append(digest)
                    texts.append(part.text)
                continue
            # The legacy prompt endpoint only carries text plus file
            # attachments; media parts in extra content have no equivalent.
            logger.debug(
                "Skipping non-text extra user content part for OpenCode prompt: %s",
                type(part).__name__,
            )
        if not texts:
            return prompt
        return "\n\n".join([prompt, *texts]) if prompt else "\n\n".join(texts)

    def _system_prompt_with_format_rule(self) -> str:
        """The persona system prompt plus the reply-formatting rule.

        The rule rides on the per-request `system` field, so it reaches
        OpenCode even when the persona is empty and the workspace carries no
        AGENTS.md of ours. Prompting alone cannot guarantee the model obeys;
        `_literal_escapes_to_newlines` normalizes the final reply regardless.
        """
        base = (self.req.system_prompt or "").strip()
        if not base:
            return OPENCODE_REPLY_FORMAT_RULE
        return f"{base}\n\n{OPENCODE_REPLY_FORMAT_RULE}"

    def _stream(self, text: str) -> AgentResponse:
        return AgentResponse(
            type="streaming_delta",
            data=AgentResponseData(chain=MessageChain().message(text)),
        )

    async def _execute_request(self):
        scope_id = self.req.session_id or f"{OPENCODE_SESSION_PREFIX}-{uuid4()}"
        # Shims must be on disk before a cold server starts, or its first tool
        # discovery pass misses them; hence bridge setup precedes ensure_server.
        workspace = resolve_session_directory(self.server_config)
        bridge = await self._setup_tool_bridge(workspace)
        base_url = await ensure_server(self.server_config)
        self._scope_id = scope_id
        self._session_workspace = workspace

        self.api_client = OpencodeAPIClient(
            api_base=base_url,
            username=self.server_config.username,
            password=self.server_config.password,
            auth_header=self.server_config.auth_header,
            # Loopback traffic must not be sent through an outbound proxy.
            proxy="" if self.server_config.is_managed else self.server_config.proxy,
        )

        self.session_id = await self._ensure_session(scope_id, workspace)
        if bridge is not None:
            bridge.register_turn(self.session_id, self.req.func_tool, self.run_context)
        try:
            attachments = await self._build_attachments(workspace)
            prompt_text = self._build_prompt_text()
            if not prompt_text and attachments:
                prompt_text = "Please describe the attached image(s)."

            state = self._TurnState()
            for attempt in range(SILENT_TURN_MAX_ATTEMPTS):
                if attempt:
                    # The previous attempt produced nothing at all: no text, no
                    # deltas, no tools, no error. On a cold server this is a
                    # provider-readiness race -- the registry wait only covers
                    # providers the server lists, and a subscription provider such
                    # as opencode-go never appears there. Retrying is safe exactly
                    # because no tool ran, so nothing can execute twice.
                    logger.warning(
                        "OpenCode turn produced no output at all; retry %d/%d (session=%s).",
                        attempt,
                        SILENT_TURN_MAX_ATTEMPTS - 1,
                        self.session_id,
                    )
                    await asyncio.sleep(RETRY_BACKOFF_SEC * attempt)
                    state = self._TurnState()

                async for response in self._run_turn(state, prompt_text, attachments):
                    yield response

                if not self._turn_was_silent(state):
                    break

            if (
                not self.reset_session_each_turn
                and self.session_id
                and getattr(self, "_pending_temp_hashes", None)
                and not state.error_message
            ):
                bucket = _OPENCODE_SESSION_INJECTED_TEMP_HASHES.setdefault(
                    self.session_id, set()
                )
                bucket.update(self._pending_temp_hashes)
                while (
                    len(_OPENCODE_SESSION_INJECTED_TEMP_HASHES)
                    > _MAX_TRACKED_TEMP_SESSIONS
                ):
                    _OPENCODE_SESSION_INJECTED_TEMP_HASHES.pop(
                        next(iter(_OPENCODE_SESSION_INJECTED_TEMP_HASHES))
                    )

            if self._turn_needs_answer_nudge(state):
                logger.warning(
                    "OpenCode turn produced reasoning/tool calls but no reply "
                    "text; nudging the model for a final answer (session=%s).",
                    self.session_id,
                )
                async for response in self._run_turn(state, ANSWER_NUDGE_PROMPT, []):
                    yield response

            yield await self._finalize(state)
        finally:
            if bridge is not None:
                bridge.unregister_turn(self.session_id)

    async def _setup_tool_bridge(self, workspace: str) -> OpencodeToolBridge | None:
        """Expose this turn's AstrBot tools to OpenCode via the local bridge.

        Managed mode only: an external server lives on an arbitrary host that
        can reach neither the loopback bridge nor the local shim files. Any
        failure here downgrades to a turn without AstrBot tools rather than a
        failed turn.
        """
        toolset = self.req.func_tool
        if not self.expose_astrbot_tools or toolset is None or toolset.empty():
            return None
        if not self.server_config.is_managed:
            logger.debug(
                "AstrBot tools are not exposed to external OpenCode servers; "
                "skipping the tool bridge."
            )
            return None
        if not workspace:
            return None
        try:
            bridge = await ensure_tool_bridge()
            written, removed = sync_tool_shims(
                workspace, toolset, bridge.base_url, bridge.token
            )
            if written or removed:
                logger.info(
                    "Synced AstrBot tool shims for OpenCode (%d written, %d removed). "
                    "An already-running OpenCode server may need a restart to see "
                    "newly added tools.",
                    written,
                    removed,
                )
            return bridge
        except Exception as e:
            logger.warning(
                "Failed to expose AstrBot tools to OpenCode: %s", e, exc_info=True
            )
            return None

    @staticmethod
    def _turn_was_silent(state: _TurnState) -> bool:
        return not (
            state.text_blocks
            or state.part_texts
            or state.reasoning_text
            or state.tool_names
            or state.error_message
            or state.timed_out
        )

    def _turn_needs_answer_nudge(self, state: _TurnState) -> bool:
        """A turn that did work but never produced user-visible text.

        Observed with thinking models: the turn reasons and runs tools, then
        the final assistant message closes without a single text part. The
        session already holds the tool results, so one follow-up prompt asking
        for the answer is safe -- unlike the silent-turn retry it does not
        replay the original prompt, so nothing executes twice.
        """
        if self._turn_was_silent(state):
            return False
        if state.error_message or state.timed_out:
            return False
        if any(block.strip() for block in state.text_blocks):
            return False
        return not state.answer_text_from_deltas()

    async def _run_turn(
        self, state: _TurnState, prompt_text: str, attachments: list[dict[str, str]]
    ):
        assert self.api_client is not None
        if not self.stats.start_time:
            # Set once: the answer-nudge turn reuses the runner and must not
            # shift the turn start (time_to_first_token would go negative).
            self.stats.start_time = time.time()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout

        events = self.api_client.stream_events(read_timeout=self.timeout)
        # Drain the stream through a queue instead of awaiting the generator
        # directly. `asyncio.wait_for` cancels whatever it is waiting on, and
        # cancelling `agen.__anext__()` destroys the generator: every later call
        # raises StopAsyncIteration, so a single quiet moment would silently
        # kill the stream mid-turn. Cancelling `queue.get()` costs nothing.
        queue: asyncio.Queue = asyncio.Queue()
        pump_task: asyncio.Task | None = None
        prompt_task: asyncio.Task | None = None

        async def pump() -> None:
            try:
                async for event in events:
                    await queue.put(event)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.debug("OpenCode event pump ended: %s", e)
            finally:
                await queue.put(_STREAM_END)

        try:
            # Subscribe before prompting so no event is missed. `server.connected`
            # is pushed immediately on connect and acts as the barrier.
            await asyncio.wait_for(
                self._await_stream_ready(events),
                timeout=min(READY_BARRIER_TIMEOUT_SEC, self.timeout),
            )
            pump_task = asyncio.create_task(pump())

            # The legacy prompt call blocks for the whole turn, so run it
            # alongside the event stream: the events drive progressive output
            # and its return value is the authoritative result.
            prompt_task = asyncio.create_task(
                self.api_client.prompt(
                    session_id=self.session_id,
                    text=prompt_text,
                    model=self.model_ref,
                    agent=self.agent_name,
                    system=self._system_prompt_with_format_rule(),
                    variant=self.model_variant,
                    files=attachments or None,
                    timeout=self.timeout,
                )
            )

            # The blocking prompt call returning is the only reliable end of the
            # turn. `session.idle` cannot be used for this: a freshly created
            # session is already idle, so it fires immediately and would cut a
            # long tool loop short. Events here only drive progressive output.
            while not prompt_task.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    state.timed_out = True
                    break
                try:
                    event = await asyncio.wait_for(
                        queue.get(), timeout=min(remaining, EVENT_POLL_SEC)
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    # Just a quiet slice; re-check whether the prompt returned.
                    continue

                if event is _STREAM_END:
                    logger.warning(
                        "OpenCode event stream closed before the turn completed."
                    )
                    break

                for response in await self._handle_event(event, state):
                    yield response
        finally:
            if pump_task is not None and not pump_task.done():
                pump_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pump_task
            try:
                await events.aclose()
            except Exception as e:
                logger.debug("OpenCode event stream close raised: %s", e)

        if state.timed_out:
            logger.warning(
                "OpenCode turn timed out after %ss (session=%s); interrupting.",
                self.timeout,
                self.session_id,
            )
            await self.api_client.interrupt(self.session_id)

        await self._collect_prompt_result(prompt_task, state)

    async def _collect_prompt_result(
        self, prompt_task: asyncio.Task | None, state: _TurnState
    ) -> None:
        """Fold the blocking prompt call's outcome into the turn state.

        Its response is more reliable than the event stream: the text is
        complete, and a transport-level failure shows up here even when the
        server published nothing at all.
        """
        if prompt_task is None:
            return
        if not prompt_task.done():
            prompt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prompt_task
            return

        try:
            result = prompt_task.result()
        except asyncio.CancelledError:
            return
        except Exception as e:
            if not state.error_message:
                state.error_message = self._format_exception(e)
            return

        texts: list[str] = []
        for part in (result or {}).get("parts", []) or []:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text") or ""
                if text.strip():
                    texts.append(text)
        if texts:
            # Authoritative: replace anything assembled from deltas.
            state.text_blocks = texts
        else:
            logger.warning(
                "OpenCode prompt returned no text parts (keys=%s, part types=%s, "
                "finish=%s, error=%s).",
                sorted((result or {}).keys()),
                [
                    p.get("type")
                    for p in ((result or {}).get("parts") or [])
                    if isinstance(p, dict)
                ],
                ((result or {}).get("info") or {}).get("finish"),
                ((result or {}).get("info") or {}).get("error"),
            )

        info = (result or {}).get("info")
        if isinstance(info, dict):
            self._accumulate_usage_from_info(info, state)

    async def _await_stream_ready(self, events) -> None:
        """Pull events until the server acknowledges the subscription."""
        async for event in events:
            if event.get("type") == OPENCODE_SERVER_READY_EVENT:
                return
        raise RuntimeError("OpenCode event stream ended before becoming ready.")

    async def _handle_event(
        self, event: dict, state: _TurnState
    ) -> list[AgentResponse]:
        etype = event.get("type", "")
        if etype == OPENCODE_HEARTBEAT_EVENT:
            return []

        props = event.get("properties") or {}
        if not isinstance(props, dict):
            return []

        # The global stream carries every session on the server.
        event_session = props.get("sessionID")
        if event_session and event_session != self.session_id:
            return []

        responses: list[AgentResponse] = []

        if etype == OPENCODE_EVENT_PART_DELTA:
            field_name = str(props.get("field", ""))
            delta = props.get("delta") or ""
            if not delta:
                return responses
            if field_name == OPENCODE_DELTA_REASONING_FIELD:
                # Reasoning never belongs in the reply, but the trace wants it.
                if not state.first_token_time:
                    state.first_token_time = time.time()
                state.reasoning_text += delta
                return responses
            if field_name != OPENCODE_DELTA_TEXT_FIELD:
                # Tool-input deltas share this event; ignore them.
                return responses
            if not state.first_token_time:
                state.first_token_time = time.time()
            # `field` names the part property being appended, and reasoning
            # parts store their content in a property that is also called
            # `text`, so the field alone cannot tell answer text from
            # thinking. Route by the owning part's type, announced by the
            # message.part.updated event that precedes a part's deltas.
            part_id = str(props.get("partID", "") or "")
            part_type = state.part_types.get(part_id, "")
            if part_type == OPENCODE_PART_TYPE_REASONING:
                state.reasoning_text += delta
                return responses
            state.part_texts[part_id] = state.part_texts.get(part_id, "") + delta
            if part_type != OPENCODE_PART_TYPE_TEXT:
                # Unclassified part: keep it out of the reply unless a
                # part.updated confirms it is answer text.
                return responses
            state.streamed_chars += len(delta)
            if self.streaming:
                responses.append(self._stream(delta))
            return responses

        if etype == OPENCODE_EVENT_PART_UPDATED:
            part = props.get("part")
            if isinstance(part, dict):
                responses.extend(self._handle_part_update(part, state))
            return responses

        if etype == OPENCODE_EVENT_SESSION_IDLE:
            # Informational only: a new session is idle before it is prompted,
            # so this is not a completion signal. See the loop in
            # _execute_request.
            logger.debug("OpenCode session %s reported idle.", self.session_id)
            return responses

        if etype == OPENCODE_EVENT_SESSION_ERROR:
            error = props.get("error")
            state.error_message = _stringify_error(error)
            return responses

        if etype in ("permission.v2.asked", "permission.asked"):
            await self._auto_reply_permission(etype, props)
            return responses

        if etype in ("question.v2.asked", "question.asked"):
            await self._auto_reject_question(props)
            return responses

        return responses

    def _handle_part_update(self, part: dict, state: _TurnState) -> list[AgentResponse]:
        """Map a `message.part.updated` payload to progress output.

        Also the source of truth for part types: the created-part update
        precedes that part's deltas, letting delta routing separate answer
        text from reasoning (both stream under `field == "text"`).

        Tool lifecycle arrives as repeated updates of the same part, so each
        call is reported once per (callID, status).
        """
        part_id = str(part.get("id", "") or "")
        part_type = str(part.get("type", "") or "")
        if part_id and part_type:
            state.part_types[part_id] = part_type
        if part_type == OPENCODE_PART_TYPE_TEXT and part_id in state.part_texts:
            # The completed-part update carries the full text; prefer it over
            # delta assembly. Guarded on parts already seen streaming, because
            # user prompt parts also arrive here and must not be echoed back.
            full_text = part.get("text")
            if isinstance(full_text, str) and full_text:
                state.part_texts[part_id] = full_text
        if part_type != "tool":
            return []

        call_id = str(part.get("callID", "") or "")
        tool = str(part.get("tool", "") or "tool")
        status_obj = part.get("state")
        status = ""
        if isinstance(status_obj, dict):
            status = str(status_obj.get("status", "") or "")

        seen_key = f"{call_id}:{status}"
        if seen_key in state.seen_tool_states:
            return []
        state.seen_tool_states.add(seen_key)
        if call_id:
            state.tool_names[call_id] = tool

        responses: list[AgentResponse] = []
        if status == "running":
            tool_input = (
                status_obj.get("input") if isinstance(status_obj, dict) else None
            )
            state.tool_calls[call_id or f"tool-{len(state.tool_calls)}"] = {
                "name": tool,
                "arguments": tool_input if isinstance(tool_input, dict) else {},
            }
            span = self._start_tool_span(tool, tool_input)
            if span is not None and call_id:
                state.tool_spans[call_id] = span
            if self.show_tool_use and self.streaming:
                responses.append(self._stream(f"\n> 🔧 {tool}\n"))
        elif status == "completed":
            state.succeeded_tools.add(tool)
            output = status_obj.get("output") if isinstance(status_obj, dict) else None
            # The `running` update may have been missed; record the call anyway.
            entry = state.tool_calls.setdefault(
                call_id or f"tool-{len(state.tool_calls)}",
                {"name": tool, "arguments": {}},
            )
            entry["output"] = output
            self._finish_tool_span(state, call_id, output=output)
        elif status == "error":
            message = ""
            if isinstance(status_obj, dict):
                error = status_obj.get("error")
                message = (
                    str(error.get("message", "") or "")
                    if isinstance(error, dict)
                    else str(error or "")
                )
            logger.debug("OpenCode tool %s failed: %s", tool, message)
            # A denied tool only surfaces here: a `deny` permission rule never
            # raises `permission.asked`, and models routinely claim success
            # anyway, so keep the failures and report them with the answer.
            state.failed_tools.setdefault(tool, message)
            entry = state.tool_calls.setdefault(
                call_id or f"tool-{len(state.tool_calls)}",
                {"name": tool, "arguments": {}},
            )
            entry["error"] = message
            self._finish_tool_span(state, call_id, error=message or "tool failed")
            if self.show_tool_use and self.streaming:
                responses.append(self._stream(f"\n> ⚠️ {tool} failed\n"))
        return responses

    def _resolve_trace_parent(self):
        """Find the span that tool-call spans should nest under.

        In streaming mode the runner is consumed by a downstream stage, where
        the ContextVar already points at that stage's span, so the durable
        channel is the event attribute set by the sub-stage -- checked first,
        same fallback chain as the internal agent path.
        """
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
        state: _TurnState,
        call_id: str,
        output: object = None,
        error: str | None = None,
    ) -> None:
        span = state.tool_spans.pop(call_id, None) if call_id else None
        if span is None or span.finished_at is not None:
            return
        if error:
            span.finish(status="error", error=str(error)[:2000])
        else:
            span.set_output(
                result=str(output)[:4000] if output is not None else "",
            )
            span.finish()

    def _accumulate_usage_from_info(self, info: dict, state: _TurnState) -> None:
        """Read token/cost totals off the assistant message returned by prompt()."""
        tokens = info.get("tokens")
        if isinstance(tokens, dict):
            cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
            state.usage = TokenUsage(
                input_other=int(tokens.get("input", 0) or 0),
                input_cached=int((cache or {}).get("read", 0) or 0),
                output=int(tokens.get("output", 0) or 0),
            )
        cost = info.get("cost")
        if isinstance(cost, (int, float)):
            state.cost = float(cost)

    async def _auto_reply_permission(self, etype: str, props: dict) -> None:
        """Answer permission prompts so a turn never waits on a human."""
        assert self.api_client is not None
        request_id = str(props.get("id", "") or "")
        if not request_id:
            return
        action = props.get("action") or props.get("permission") or "unknown"
        logger.info(
            "Auto-replying '%s' to OpenCode permission request (%s) for session %s.",
            self.permission_reply,
            action,
            self.session_id,
        )
        try:
            if etype == "permission.v2.asked":
                await self.api_client.reply_permission(
                    session_id=self.session_id,
                    request_id=request_id,
                    reply=self.permission_reply,
                )
            else:
                await self.api_client.reply_permission_legacy(
                    session_id=self.session_id,
                    permission_id=request_id,
                    response="reject"
                    if self.permission_reply == "reject"
                    else self.permission_reply,
                )
        except Exception as e:
            logger.warning("Failed to reply to OpenCode permission request: %s", e)

    async def _auto_reject_question(self, props: dict) -> None:
        """Reject interactive questions; there is nobody to answer them."""
        assert self.api_client is not None
        request_id = str(props.get("id", "") or "")
        if not request_id:
            return
        logger.info(
            "Rejecting OpenCode interactive question for session %s.", self.session_id
        )
        try:
            await self.api_client.reject_question(
                session_id=self.session_id, request_id=request_id
            )
        except Exception as e:
            logger.warning("Failed to reject OpenCode question: %s", e)

    async def _finalize(self, state: _TurnState) -> AgentResponse:
        # Sweep tool spans that never saw a terminal status (aborted turns).
        for span in state.tool_spans.values():
            if span.finished_at is None:
                span.finish(
                    status="error",
                    error="turn ended before the tool call completed",
                )
        state.tool_spans.clear()

        # Fold the turn into AgentStats for the trace span and token accounting.
        self.stats.end_time = time.time()
        self.stats.token_usage = state.usage
        self.stats.current_context_tokens = state.usage.input
        if state.first_token_time and self.stats.start_time:
            self.stats.time_to_first_token = (
                state.first_token_time - self.stats.start_time
            )

        # Record this turn's input size so the next turn can reset the session
        # when it has grown too expensive (see _ensure_session).
        if not self.reset_session_each_turn and self.session_id:
            try:
                await self._store_session(
                    self._scope_id,
                    self.session_id,
                    self._session_workspace,
                    self.stats.end_time,
                    state.usage.input,
                )
            except Exception as e:
                logger.debug("Failed to update OpenCode session usage: %s", e)

        text = "\n\n".join(block for block in state.text_blocks if block.strip())
        if not text:
            # Prompt response carried no text (aborted/timed out/empty final
            # message): fall back to streamed parts, but only those confirmed
            # as answer text -- reasoning streams under the same delta field
            # and must never reach the chat.
            text = state.answer_text_from_deltas()
        if text:
            raw_text = text
            text = _literal_escapes_to_newlines(text)
            if text != raw_text:
                logger.debug(
                    "OpenCode reply contained literal newline escapes; "
                    "normalized to real line breaks (session=%s).",
                    self.session_id,
                )
        usage = state.usage if state.usage.total else None
        logger.debug(
            "OpenCode turn finished: session=%s tokens=%s cost=%.6f blocks=%d",
            self.session_id,
            state.usage.total,
            state.cost,
            len(state.text_blocks),
        )

        if not text and state.error_message:
            return await self._finish_with_error(state.error_message)

        chain = MessageChain()
        if text:
            chain = MessageChain(chain=[Comp.Plain(text)])

        notes: list[str] = []
        if state.error_message:
            notes.append(f"OpenCode reported an error: {state.error_message}")
        # Tools denied by the permission preset and never recovered are logged
        # only: the model may claim success anyway, but IM users should not see
        # internal tool-call details in the reply.
        unrecovered = [
            tool
            for tool, reason in state.failed_tools.items()
            if tool not in state.succeeded_tools and _looks_denied(reason)
        ]
        if unrecovered:
            logger.warning(
                "OpenCode turn finished with denied tool(s) that never "
                "succeeded: %s. The answer may overstate what was done.",
                ", ".join(unrecovered),
            )
        if state.timed_out:
            notes.append(
                f"OpenCode turn timed out after {self.timeout}s. Returning partial result."
            )

        if not chain.chain and not notes:
            logger.warning("OpenCode returned no text content for this turn.")
            chain = MessageChain(
                chain=[Comp.Plain("OpenCode returned an empty response.")]
            )

        for note in notes:
            if chain.chain and isinstance(chain.chain[-1], Comp.Plain):
                last = chain.chain[-1]
                last.text = f"{last.text}\n\n{note}" if last.text else note
            else:
                chain.chain.append(Comp.Plain(note))

        role = "err" if (state.timed_out or state.error_message) else "assistant"
        return await self._finish_with_result(chain, role, usage, state)


_DENIAL_SIGNATURES = (
    "unknown tool",  # a `deny` rule removes the tool from the model's tool set
    "permission",
    "not allowed",
    "unable to write",
    "unable to read",
    "unable to edit",
)


_FENCED_CODE_BLOCK_SPLIT_RE = re.compile(r"(```.*?(?:```|\Z))", re.DOTALL)
"""Splits a reply into alternating (prose, fenced-code-block) parts.

The fence group captures so ``re.split`` keeps the block at odd indices; an
unclosed fence still protects everything after it.
"""

_LITERAL_ESCAPED_NEWLINE_RE = re.compile(r"(?<!\\)\\n(?![A-Za-z0-9])")
_LITERAL_ESCAPED_CRLF_RE = re.compile(r"(?<!\\)\\r\\n(?![A-Za-z0-9])")
_LITERAL_ESCAPED_CR_RE = re.compile(r"(?<!\\)\\r(?![A-Za-z0-9])")


def _literal_escapes_to_newlines(text: str) -> str:
    """Turn literal ``\\n`` / ``\\r\\n`` escape sequences into real newlines.

    Coding-agent models sometimes write the two characters backslash + n
    where a line break is meant (a habit the OpenCode runtime makes visible
    in IM replies), and per-line message splitting then never sees a break.
    Deliberately conservative so code-flavoured prose survives:

    - fenced code blocks are kept verbatim;
    - ``\\\\n`` (an escaped backslash followed by n) is left alone;
    - a sequence immediately followed by an ASCII letter or digit is left
      alone, so Windows paths like ``C:\\newfolder`` and words like
      ``\\note`` are not mangled.
    """
    if "\\" not in text:
        return text
    parts = _FENCED_CODE_BLOCK_SPLIT_RE.split(text)
    cleaned: list[str] = []
    changed = False
    for index, part in enumerate(parts):
        if index % 2:  # fenced code block
            cleaned.append(part)
            continue
        new_part = _LITERAL_ESCAPED_CRLF_RE.sub("\n", part)
        new_part = _LITERAL_ESCAPED_NEWLINE_RE.sub("\n", new_part)
        new_part = _LITERAL_ESCAPED_CR_RE.sub("\n", new_part)
        if new_part != part:
            changed = True
        cleaned.append(new_part)
    return "".join(cleaned) if changed else text


def _looks_denied(reason: str) -> bool:
    """Heuristic: did this tool failure come from the permission preset?

    Deliberately conservative -- missing a caveat is better than attaching one
    to every run that had a recoverable tool error.
    """
    lowered = (reason or "").lower()
    return any(sig in lowered for sig in _DENIAL_SIGNATURES)


def _stringify_error(error: object) -> str:
    if isinstance(error, dict):
        message = error.get("message") or error.get("name") or error.get("type")
        if message:
            return str(message)
        return str(error)
    if error is None:
        return "unknown error"
    return str(error)
