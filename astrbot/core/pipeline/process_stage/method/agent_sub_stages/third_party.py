import asyncio
import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import TYPE_CHECKING

from astrbot.core import logger
from astrbot.core.agent.runners.antigravity.antigravity_agent_runner import (
    AntigravityAgentRunner,
)
from astrbot.core.agent.runners.antigravity.constants import ANTIGRAVITY_PROVIDER_TYPE
from astrbot.core.agent.runners.coze.coze_agent_runner import CozeAgentRunner
from astrbot.core.agent.runners.dashscope.dashscope_agent_runner import (
    DashscopeAgentRunner,
)
from astrbot.core.agent.runners.deerflow.constants import DEERFLOW_PROVIDER_TYPE
from astrbot.core.agent.runners.deerflow.deerflow_agent_runner import (
    DeerFlowAgentRunner,
)
from astrbot.core.agent.runners.dify.dify_agent_runner import DifyAgentRunner
from astrbot.core.agent.runners.opencode.constants import OPENCODE_PROVIDER_TYPE
from astrbot.core.agent.runners.opencode.opencode_agent_runner import (
    OpencodeAgentRunner,
)
from astrbot.core.agent.tool import ToolSet
from astrbot.core.astr_agent_hooks import MAIN_AGENT_HOOKS
from astrbot.core.message.components import Image, Record
from astrbot.core.message.message_event_result import (
    MessageChain,
    MessageEventResult,
    ResultContentType,
)
from astrbot.core.persona_error_reply import (
    resolve_event_conversation_persona_id,
    resolve_persona_custom_error_message,
    set_persona_custom_error_message_on_event,
)

if TYPE_CHECKING:
    from astrbot.core.agent.runners.base import BaseAgentRunner
    from astrbot.core.provider.entities import LLMResponse
from astrbot.core.pipeline.stage import Stage
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.provider.entities import (
    ProviderRequest,
)
from astrbot.core.star.star_handler import EventType
from astrbot.core.utils.config_number import coerce_int_config
from astrbot.core.utils.metrics import Metric
from astrbot.core.utils.trace import _current_span, reset_current_span

from .....astr_agent_context import AgentContextWrapper, AstrAgentContext
from ....context import PipelineContext, call_event_hook

THIRD_PARTY_RUNNER_ERROR_EXTRA_KEY = "_third_party_runner_error"
STREAM_CONSUMPTION_CLOSE_TIMEOUT_SEC = 30
RUNNER_NO_RESULT_FALLBACK_MESSAGE = "Agent Runner did not return any result."
RUNNER_NO_FINAL_RESPONSE_LOG = (
    "Agent Runner returned no final response, fallback to streamed error/result chain."
)
RUNNER_NO_RESULT_LOG = "Agent Runner did not return final result."


async def run_third_party_agent(
    runner: "BaseAgentRunner",
    stream_to_general: bool = False,
    custom_error_message: str | None = None,
) -> AsyncGenerator[tuple[MessageChain, bool], None]:
    """
    运行第三方 agent runner 并转换响应格式
    类似于 run_agent 函数，但专门处理第三方 agent runner
    """
    try:
        async for resp in runner.step_until_done(max_step=30):  # type: ignore[misc]
            if resp.type == "streaming_delta":
                if stream_to_general:
                    continue
                yield resp.data["chain"], False
            elif resp.type == "llm_result":
                if stream_to_general:
                    yield resp.data["chain"], False
            elif resp.type == "err":
                yield resp.data["chain"], True
    except Exception as e:
        logger.error(f"Third party agent runner error: {e}")
        err_msg = custom_error_message
        if not err_msg:
            err_msg = (
                f"Error occurred during AI execution.\n"
                f"Error Type: {type(e).__name__} (3rd party)\n"
                f"Error Message: {str(e)}"
            )
        yield MessageChain().message(err_msg), True


class _RunnerResultAggregator:
    def __init__(self) -> None:
        self.merged_chain: list = []
        self.has_error = False

    def add_chunk(self, chain: MessageChain, is_error: bool) -> None:
        self.merged_chain.extend(chain.chain or [])
        if is_error:
            self.has_error = True

    def finalize(
        self,
        final_resp: "LLMResponse | None",
    ) -> tuple[list, bool]:
        if not final_resp or not final_resp.result_chain:
            if self.merged_chain:
                logger.warning(RUNNER_NO_FINAL_RESPONSE_LOG)
                return self.merged_chain, self.has_error

            logger.warning(RUNNER_NO_RESULT_LOG)
            fallback_error_chain = MessageChain().message(
                RUNNER_NO_RESULT_FALLBACK_MESSAGE,
            )
            return fallback_error_chain.chain or [], True

        final_chain = final_resp.result_chain.chain or []
        is_runner_error = self.has_error or final_resp.role == "err"
        return final_chain, is_runner_error


def _start_stream_watchdog(
    *,
    timeout_sec: int,
    is_stream_consumed: Callable[[], bool],
    close_runner_once: Callable[[], Awaitable[None]],
) -> asyncio.Task[None]:
    async def _watchdog() -> None:
        try:
            await asyncio.sleep(timeout_sec)
        except asyncio.CancelledError:
            return
        if not is_stream_consumed():
            logger.warning(
                "Third-party runner stream was never consumed in %ss; closing runner to avoid resource leak.",
                timeout_sec,
            )
            try:
                await close_runner_once()
            except Exception:
                logger.warning(
                    "Exception while closing third-party runner from stream watchdog.",
                    exc_info=True,
                )

    return asyncio.create_task(_watchdog())


async def _close_runner_if_supported(runner: "BaseAgentRunner") -> None:
    close_callable = getattr(runner, "close", None)
    if not callable(close_callable):
        return

    try:
        close_result = close_callable()
        if inspect.isawaitable(close_result):
            await close_result
    except Exception as e:
        logger.warning(f"Failed to close third-party runner cleanly: {e}")


class ThirdPartyAgentSubStage(Stage):
    async def initialize(self, ctx: PipelineContext) -> None:
        self.ctx = ctx
        self.conf = ctx.astrbot_config
        agent_runner = self.conf["agent_runner"]
        self.runner_type = agent_runner["runner_type"]
        self.runner_config = agent_runner["config"]
        settings = ctx.astrbot_config["provider_settings"]
        self.streaming_response: bool = settings["streaming_response"]
        self.unsupported_streaming_strategy: str = settings[
            "unsupported_streaming_strategy"
        ]
        self.stream_consumption_close_timeout_sec: int = coerce_int_config(
            settings.get(
                "third_party_stream_consumption_close_timeout_sec",
                STREAM_CONSUMPTION_CLOSE_TIMEOUT_SEC,
            ),
            default=STREAM_CONSUMPTION_CLOSE_TIMEOUT_SEC,
            min_value=1,
            field_name="third_party_stream_consumption_close_timeout_sec",
            source="Third-party runner config",
        )

    async def _resolve_persona_custom_error_message(
        self, event: AstrMessageEvent
    ) -> str | None:
        try:
            conversation_persona_id = await resolve_event_conversation_persona_id(
                event,
                self.ctx.plugin_manager.context.conversation_manager,
            )
            return await resolve_persona_custom_error_message(
                event=event,
                persona_manager=self.ctx.plugin_manager.context.persona_manager,
                provider_settings={"default_personality": "default"},
                conversation_persona_id=conversation_persona_id,
            )
        except Exception as e:
            logger.debug("Failed to resolve persona custom error message: %s", e)
            return None

    async def _populate_runner_toolset(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """Mirror the internal agent's per-request tool selection onto `req`.

        Third-party runners historically ignored AstrBot tools, so the request
        never carried them. Runners that can bridge them into their own tool
        space (OpenCode) need the same toolset the internal agent would get:
        the persona-selected registry tools plus the on-demand builtin tools
        (cron, proactive messaging, agentic KB, web search). Computer-use
        tools are deliberately not injected -- OpenCode ships its own
        shell/file/task tools and duplicates would only confuse the model.
        """
        # Imported lazily: astr_main_agent pulls in the whole main-agent stack.
        from astrbot.core.astr_main_agent import (
            _apply_web_search_tools,
            _plugin_tool_fix,
            _proactive_cron_job_tools,
        )
        from astrbot.core.tools.knowledge_base_tools import KnowledgeBaseQueryTool
        from astrbot.core.tools.message_tools import SendMessageToUserTool

        ctx = self.ctx.plugin_manager.context
        tmgr = ctx.get_llm_tool_manager()
        persona = None
        try:
            conversation_persona_id = await resolve_event_conversation_persona_id(
                event, ctx.conversation_manager
            )
            _, persona, _, _ = await ctx.persona_manager.resolve_selected_persona(
                umo=event.unified_msg_origin,
                conversation_persona_id=conversation_persona_id,
                platform_name=event.get_platform_name(),
                provider_settings=self.conf["provider_settings"],
            )
        except Exception as e:
            logger.debug("Failed to resolve persona for the runner toolset: %s", e)

        if (persona and persona.get("tools") is None) or not persona:
            toolset = tmgr.get_full_tool_set()
            for tool in list(toolset):
                if not tool.active:
                    toolset.remove_tool(tool.name)
        else:
            toolset = ToolSet()
            for tool_name in persona.get("tools") or []:
                tool = tmgr.get_func(tool_name)
                if tool and tool.active:
                    toolset.add_tool(tool)
        req.func_tool = toolset

        prov_settings = self.conf.get("provider_settings", {}) or {}

        # Proactive cron tools, same gate as the internal agent.
        proactive_cfg = prov_settings.get("proactive_capability", {}) or {}
        if proactive_cfg.get("add_cron_tools", True):
            _proactive_cron_job_tools(req, ctx)

        # Proactive messaging, same gate as the internal agent.
        if event.platform_meta.support_proactive_message:
            req.func_tool.add_tool(tmgr.get_builtin_tool(SendMessageToUserTool))

        # Agentic knowledge base querying, same gate as the internal agent.
        if self.conf.get("kb_agentic_mode", False):
            req.func_tool.add_tool(tmgr.get_builtin_tool(KnowledgeBaseQueryTool))

        # Builtin web search tools (checks provider_settings.web_search itself).
        await _apply_web_search_tools(event, req, ctx)

        # Per-session plugin enablement filter.
        _plugin_tool_fix(event, req)

    async def _handle_streaming_response(
        self,
        *,
        runner: "BaseAgentRunner",
        event: AstrMessageEvent,
        custom_error_message: str | None,
        close_runner_once: Callable[[], Awaitable[None]],
        mark_stream_consumed: Callable[[], None],
    ) -> AsyncGenerator[None, None]:
        aggregator = _RunnerResultAggregator()

        async def _stream_runner_chain() -> AsyncGenerator[MessageChain, None]:
            mark_stream_consumed()
            try:
                async for chain, is_error in run_third_party_agent(
                    runner,
                    stream_to_general=False,
                    custom_error_message=custom_error_message,
                ):
                    aggregator.add_chunk(chain, is_error)
                    if is_error:
                        event.set_extra(THIRD_PARTY_RUNNER_ERROR_EXTRA_KEY, True)
                    yield chain
            finally:
                # Streaming runner cleanup must happen after consumer
                # finishes iterating to avoid tearing down active streams.
                await close_runner_once()

        event.set_result(
            MessageEventResult()
            .set_result_content_type(ResultContentType.STREAMING_RESULT)
            .set_async_stream(_stream_runner_chain()),
        )
        yield

        if runner.done():
            final_chain, is_runner_error = aggregator.finalize(
                runner.get_final_llm_resp()
            )
            event.set_extra(THIRD_PARTY_RUNNER_ERROR_EXTRA_KEY, is_runner_error)
            event.set_result(
                MessageEventResult(
                    chain=final_chain,
                    result_content_type=ResultContentType.STREAMING_FINISH,
                ),
            )

    async def _handle_non_streaming_response(
        self,
        *,
        runner: "BaseAgentRunner",
        event: AstrMessageEvent,
        stream_to_general: bool,
        custom_error_message: str | None,
    ) -> AsyncGenerator[None, None]:
        aggregator = _RunnerResultAggregator()
        async for chain, is_error in run_third_party_agent(
            runner,
            stream_to_general=stream_to_general,
            custom_error_message=custom_error_message,
        ):
            aggregator.add_chunk(chain, is_error)
            if is_error:
                event.set_extra(THIRD_PARTY_RUNNER_ERROR_EXTRA_KEY, True)
            yield

        final_chain, is_runner_error = aggregator.finalize(runner.get_final_llm_resp())
        event.set_extra(THIRD_PARTY_RUNNER_ERROR_EXTRA_KEY, is_runner_error)
        result_content_type = (
            ResultContentType.AGENT_RUNNER_ERROR
            if is_runner_error
            else ResultContentType.LLM_RESULT
        )
        event.set_result(
            MessageEventResult(
                chain=final_chain,
                result_content_type=result_content_type,
            ),
        )
        # Second yield keeps scheduler progress consistent after final result update.
        yield

    @staticmethod
    def _finalize_agent_span(
        event: AstrMessageEvent,
        llm_agent_span,
        runner: "BaseAgentRunner",
    ) -> None:
        """Fill the llm_agent span with the runner's outcome and finish it.

        Duck-typed on purpose: only runners that expose `stats` (e.g. OpenCode)
        contribute timing/token metadata; the rest still get input/output.
        """
        final_resp = runner.get_final_llm_resp()
        response_text: str | None = None
        if final_resp is not None:
            response_text = final_resp.completion_text
            if not response_text and final_resp.result_chain:
                response_text = final_resp.result_chain.get_plain_text()

        output: dict = {"response": response_text}
        if final_resp is not None:
            if final_resp.reasoning_content:
                output["reasoning"] = final_resp.reasoning_content
            if final_resp.tools_call_name:
                output["tool_calls"] = [
                    {"name": name, "arguments": args}
                    for name, args in zip(
                        final_resp.tools_call_name,
                        final_resp.tools_call_args,
                        strict=False,
                    )
                ]
        llm_agent_span.set_output(**output)

        stats = getattr(runner, "stats", None)
        stats_to_dict = getattr(stats, "to_dict", None)
        if callable(stats_to_dict):
            llm_agent_span.set_meta(**stats_to_dict())
        usage = getattr(stats, "token_usage", None)
        if usage is not None and usage.total:
            llm_agent_span.set_meta(
                input_tokens=usage.input,
                output_tokens=usage.output,
            )

        status = (
            "error" if (final_resp is not None and final_resp.role == "err") else "ok"
        )
        llm_agent_span.finish(status=status)
        event.trace.set_output(response=response_text)

    async def process(
        self, event: AstrMessageEvent, provider_wake_prefix: str
    ) -> AsyncGenerator[None, None]:
        req = event.get_extra("provider_request")
        if not isinstance(req, ProviderRequest):
            if provider_wake_prefix and not event.message_str.startswith(
                provider_wake_prefix
            ):
                return

            req = ProviderRequest(
                session_id=event.unified_msg_origin,
                prompt=event.message_str[len(provider_wake_prefix) :],
            )
            for comp in event.message_obj.message:
                if isinstance(comp, Image):
                    image_path = await comp.convert_to_base64()
                    req.image_urls.append(image_path)
                elif isinstance(comp, Record):
                    audio_path = await comp.convert_to_file_path()
                    req.audio_urls.append(audio_path)
        elif not req.session_id:
            req.session_id = event.unified_msg_origin

        if not (
            req.prompt
            or req.image_urls
            or req.audio_urls
            or req.extra_user_content_parts
        ):
            return

        custom_error_message = await self._resolve_persona_custom_error_message(event)
        set_persona_custom_error_message_on_event(event, custom_error_message)

        # Populated before the hook so plugins can adjust it, same as the
        # internal agent path. Runners that cannot use tools just ignore it.
        if req.func_tool is None:
            try:
                await self._populate_runner_toolset(event, req)
            except Exception as e:
                logger.warning(
                    "Failed to build the runner toolset: %s", e, exc_info=True
                )

        # call event hook
        if await call_event_hook(event, EventType.OnLLMRequestEvent, req):
            return

        if self.runner_type == "dify":
            runner = DifyAgentRunner[AstrAgentContext]()
        elif self.runner_type == "coze":
            runner = CozeAgentRunner[AstrAgentContext]()
        elif self.runner_type == "dashscope":
            runner = DashscopeAgentRunner[AstrAgentContext]()
        elif self.runner_type == DEERFLOW_PROVIDER_TYPE:
            runner = DeerFlowAgentRunner[AstrAgentContext]()
        elif self.runner_type == OPENCODE_PROVIDER_TYPE:
            runner = OpencodeAgentRunner[AstrAgentContext]()
        elif self.runner_type == ANTIGRAVITY_PROVIDER_TYPE:
            runner = AntigravityAgentRunner[AstrAgentContext]()
        else:
            raise ValueError(
                f"Unsupported third party agent runner type: {self.runner_type}",
            )

        astr_agent_ctx = AstrAgentContext(
            context=self.ctx.plugin_manager.context,
            event=event,
        )

        streaming_response = self.streaming_response
        if (enable_streaming := event.get_extra("enable_streaming")) is not None:
            streaming_response = bool(enable_streaming)

        stream_to_general = (
            self.unsupported_streaming_strategy == "turn_off"
            and not event.platform_meta.support_streaming_message
        )
        streaming_used = streaming_response and not stream_to_general

        # Trace: mirror InternalAgentSubStage's llm_agent span so third-party
        # runs expose model I/O in the trace tree. The span is also exposed on
        # the event because in streaming mode the runner is consumed later by a
        # downstream stage, where the ContextVar no longer points at this span;
        # runners should resolve it via `event._llm_agent_span` first.
        _llm_parent = _current_span.get() or event.trace
        llm_agent_span = _llm_parent.child("LLMAgent", span_type="llm_agent")
        _sys_prompt = req.system_prompt or ""
        _req_prompt = req.prompt or ""
        llm_agent_span.set_input(
            system_prompt=_sys_prompt,
            system_prompt_chars=len(_sys_prompt),
            prompt=_req_prompt,
            prompt_chars=len(_req_prompt),
            image_count=len(req.image_urls or []),
            stream=streaming_response,
            provider=self.runner_type,
            model=(
                self.runner_config.get("opencode_model")
                or self.runner_config.get("antigravity_model")
                or self.runner_config.get("deerflow_model_name")
                or ""
            ),
        )
        event._llm_agent_span = llm_agent_span  # type: ignore[attr-defined]
        _llm_span_token = _current_span.set(llm_agent_span)

        runner_closed = False
        stream_consumed = False
        stream_watchdog_task: asyncio.Task[None] | None = None

        async def close_runner_once() -> None:
            nonlocal runner_closed
            if runner_closed:
                return
            runner_closed = True
            await _close_runner_if_supported(runner)

        def mark_stream_consumed() -> None:
            nonlocal stream_consumed
            stream_consumed = True
            if stream_watchdog_task and not stream_watchdog_task.done():
                stream_watchdog_task.cancel()

        try:
            try:
                await runner.reset(
                    request=req,
                    run_context=AgentContextWrapper(
                        context=astr_agent_ctx,
                        tool_call_timeout=120,
                    ),
                    agent_hooks=MAIN_AGENT_HOOKS,
                    provider_config=self.runner_config,
                    streaming=streaming_response,
                )
            except Exception as e:
                logger.error(
                    "Third party agent runner reset failed (%s): %s",
                    self.runner_type,
                    e,
                    exc_info=True,
                )
                err_msg = custom_error_message or (
                    f"Error occurred during AI initialization.\n"
                    f"Error Type: {type(e).__name__} (3rd party)\n"
                    f"Error Message: {e}"
                )
                llm_agent_span.set_output(response=err_msg)
                llm_agent_span.finish(status="error", error=str(e))
                event.trace.set_output(response=err_msg)
                event.set_extra(THIRD_PARTY_RUNNER_ERROR_EXTRA_KEY, True)
                event.set_result(
                    MessageEventResult(
                        chain=MessageChain().message(err_msg).chain or [],
                        result_content_type=ResultContentType.AGENT_RUNNER_ERROR,
                    )
                )
                yield
                return

            if streaming_used:
                stream_watchdog_task = _start_stream_watchdog(
                    timeout_sec=self.stream_consumption_close_timeout_sec,
                    is_stream_consumed=lambda: stream_consumed,
                    close_runner_once=close_runner_once,
                )
                async for _ in self._handle_streaming_response(
                    runner=runner,
                    event=event,
                    custom_error_message=custom_error_message,
                    close_runner_once=close_runner_once,
                    mark_stream_consumed=mark_stream_consumed,
                ):
                    yield
            else:
                async for _ in self._handle_non_streaming_response(
                    runner=runner,
                    event=event,
                    stream_to_general=stream_to_general,
                    custom_error_message=custom_error_message,
                ):
                    yield

            self._finalize_agent_span(event, llm_agent_span, runner)
        finally:
            if (
                stream_watchdog_task
                and not stream_watchdog_task.done()
                and (stream_consumed or runner_closed)
            ):
                stream_watchdog_task.cancel()
            if not streaming_used:
                await close_runner_once()
            # Ensure the span is always finished, even on exceptions or when
            # the stream was never consumed.
            if llm_agent_span.finished_at is None:
                llm_agent_span.finish(status="error")
            reset_current_span(_llm_span_token)

        asyncio.create_task(
            Metric.upload(
                llm_tick=1,
                model_name=self.runner_type,
                provider_type=self.runner_type,
            ),
        )
