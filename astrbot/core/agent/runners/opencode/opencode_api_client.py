"""HTTP client for a headless `opencode serve` instance.

Endpoint choices are pinned to behaviour verified against OpenCode 1.18.5:

- Session lifecycle and prompting use the v2 ``/api/*`` routes.
- Realtime events come from the legacy global ``GET /event`` stream, because the
  v2 per-session stream (``/api/session/{id}/event``) omits text deltas,
  permission requests and questions.
- ``POST /api/session/{id}/wait`` is intentionally unused: it answers 503
  (``Session wait is not available yet``).
"""

import base64
import json
from collections.abc import AsyncGenerator
from typing import Any

from aiohttp import ClientResponse, ClientSession, ClientTimeout

from astrbot.core import logger
from astrbot.core.utils.sse import iter_sse_events


class OpencodeAPIError(Exception):
    def __init__(
        self,
        *,
        operation: str,
        status: int,
        body: str,
        url: str,
        session_id: str | None = None,
    ) -> None:
        self.operation = operation
        self.status = status
        self.body = body
        self.url = url
        self.session_id = session_id

        message = (
            f"OpenCode {operation} failed: status={status}, url={url}, body={body}"
        )
        if session_id is not None:
            message = (
                f"OpenCode {operation} failed: session_id={session_id}, "
                f"status={status}, url={url}, body={body}"
            )
        super().__init__(message)


class OpencodeAPIClient:
    """Async client for the OpenCode server HTTP API.

    Lifecycle is explicitly managed by callers; `close()` must be awaited (or the
    instance used as an async context manager) to release the aiohttp session.
    """

    def __init__(
        self,
        api_base: str = "http://127.0.0.1:4096",
        username: str = "",
        password: str = "",
        auth_header: str = "",
        proxy: str | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self._session: ClientSession | None = None
        self._closed = False
        self.proxy = proxy.strip() if isinstance(proxy, str) else None
        if self.proxy == "":
            self.proxy = None

        self.headers: dict[str, str] = {}
        if auth_header:
            self.headers["Authorization"] = auth_header
        elif password:
            # `opencode serve` fronts the API with HTTP basic auth when a
            # password is configured; default the user the same way the CLI does.
            token = base64.b64encode(
                f"{username or 'opencode'}:{password}".encode()
            ).decode()
            self.headers["Authorization"] = f"Basic {token}"

    def _get_session(self) -> ClientSession:
        if self._closed:
            raise RuntimeError("OpencodeAPIClient is already closed.")
        if self._session is None or self._session.closed:
            self._session = ClientSession(trust_env=True)
        return self._session

    async def __aenter__(self) -> "OpencodeAPIClient":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object | None,
    ) -> None:
        await self.close()

    async def _request_json(
        self,
        *,
        method: str,
        path: str,
        operation: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 30,
        session_id: str | None = None,
        ok_statuses: tuple[int, ...] = (200, 201, 204),
    ) -> Any:
        session = self._get_session()
        url = f"{self.api_base}{path}"
        async with session.request(
            method,
            url,
            json=payload,
            headers=self.headers,
            timeout=ClientTimeout(total=timeout),
            proxy=self.proxy,
        ) as resp:
            if resp.status not in ok_statuses:
                text = await resp.text()
                raise OpencodeAPIError(
                    operation=operation,
                    status=resp.status,
                    body=text,
                    url=url,
                    session_id=session_id,
                )
            if resp.status == 204 or not resp.content_length:
                # Some endpoints answer 204/empty; probe the body defensively.
                text = await resp.text()
                if not text.strip():
                    return None
                return _loads_or_text(text)
            return await resp.json()

    async def health(self, timeout: float = 10) -> bool:
        """Return True when the server answers `GET /api/health` as healthy."""
        try:
            data = await self._request_json(
                method="GET",
                path="/api/health",
                operation="health check",
                timeout=timeout,
                ok_statuses=(200,),
            )
        except Exception:
            return False
        if isinstance(data, dict):
            return bool(data.get("healthy", False))
        return False

    async def list_models(self, timeout: float = 15) -> list[tuple[str, str]]:
        """Return the ``(providerID, modelID)`` pairs the server can actually use.

        An empty list means the registry has not finished loading rather than
        "no models": `/api/health` goes green several seconds before providers
        are resolved. Callers must treat empty as "unknown", not "invalid".

        Note this is narrower than the `opencode models` CLI listing, which
        prints the whole models.dev catalog including providers a `serve`
        instance never registers.
        """
        try:
            data = await self._request_json(
                method="GET",
                path="/api/model",
                operation="list models",
                timeout=timeout,
                ok_statuses=(200,),
            )
        except Exception as e:
            logger.debug("OpenCode list_models failed: %s", e)
            return []

        rows = data.get("data") if isinstance(data, dict) else data
        models: list[tuple[str, str]] = []
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            provider_id = row.get("providerID")
            model_id = row.get("id")
            if provider_id and model_id:
                models.append((str(provider_id), str(model_id)))
        return models

    async def list_provider_catalog(self, timeout: float = 15) -> dict[str, Any]:
        """Return the server's provider/model catalog in a normalized shape.

        Reads ``GET /config/providers`` — the same listing the OpenCode TUI
        model picker shows, including providers a ``/api/model`` walk may miss.
        The result is safe for direct UI consumption: model ids are sorted,
        display names resolved, and per-model variants flattened to names.

        Returns ``{"providers": [{"id", "name", "models": [{"id", "name",
        "variants"}]}], "default": {providerID: modelID}}``, or ``{}`` when the
        call fails (empty also covers a registry that has not finished
        loading — callers must treat that as "unknown", not "invalid").
        """
        try:
            data = await self._request_json(
                method="GET",
                path="/config/providers",
                operation="list provider catalog",
                timeout=timeout,
                ok_statuses=(200,),
            )
        except Exception as e:
            logger.debug("OpenCode list_provider_catalog failed: %s", e)
            return {}
        if not isinstance(data, dict):
            return {}

        providers_out: list[dict[str, Any]] = []
        for provider in data.get("providers") or []:
            if not isinstance(provider, dict) or not provider.get("id"):
                continue
            models: list[dict[str, Any]] = []
            for model_id, model in (provider.get("models") or {}).items():
                if not isinstance(model, dict):
                    continue
                raw_variants = model.get("variants")
                if isinstance(raw_variants, dict):
                    variants = [str(v) for v in raw_variants.keys()]
                elif isinstance(raw_variants, list):
                    variants = [str(v) for v in raw_variants]
                else:
                    variants = []
                models.append(
                    {
                        "id": str(model_id),
                        "name": str(model.get("name") or model_id),
                        "variants": sorted(variants),
                    }
                )
            models.sort(key=lambda m: m["id"])
            providers_out.append(
                {
                    "id": str(provider["id"]),
                    "name": str(provider.get("name") or provider["id"]),
                    "models": models,
                }
            )
        providers_out.sort(key=lambda p: p["id"])

        raw_defaults = data.get("default")
        defaults: dict[str, str] = {}
        if isinstance(raw_defaults, dict):
            for provider_id, model_id in raw_defaults.items():
                defaults[str(provider_id)] = str(model_id)
        return {"providers": providers_out, "default": defaults}

    async def create_session(
        self,
        *,
        directory: str = "",
        agent: str = "",
        model: dict[str, str] | None = None,
        timeout: float = 30,
    ) -> str:
        """Create a session and return its id.

        When `directory` is empty the server pins the session to its own working
        directory, which is the right behaviour for a remote server whose paths
        we cannot know.
        """
        payload: dict[str, Any] = {}
        if directory:
            payload["location"] = {"directory": directory}
        if agent:
            payload["agent"] = agent
        if model:
            payload["model"] = model

        data = await self._request_json(
            method="POST",
            path="/api/session",
            operation="create session",
            payload=payload,
            timeout=timeout,
            ok_statuses=(200, 201),
        )
        session_id = ""
        if isinstance(data, dict):
            session_id = (data.get("data") or {}).get("id", "")
        if not session_id:
            raise OpencodeAPIError(
                operation="create session",
                status=200,
                body=f"unexpected payload: {data}",
                url=f"{self.api_base}/api/session",
            )
        return session_id

    async def session_exists(self, session_id: str, timeout: float = 15) -> bool:
        """Return True when `session_id` still resolves on the server."""
        session = self._get_session()
        url = f"{self.api_base}/api/session/{session_id}"
        try:
            async with session.get(
                url,
                headers=self.headers,
                timeout=ClientTimeout(total=timeout),
                proxy=self.proxy,
            ) as resp:
                return resp.status == 200
        except Exception as e:
            logger.debug("OpenCode session_exists probe failed: %s", e)
            return False

    async def prompt(
        self,
        *,
        session_id: str,
        text: str,
        model: dict[str, str] | None = None,
        agent: str = "",
        system: str = "",
        variant: str = "",
        files: list[dict[str, str]] | None = None,
        timeout: float = 600,
    ) -> dict[str, Any]:
        """Run one turn and return the assistant message once it completes.

        Uses the legacy ``POST /session/{id}/message`` endpoint rather than the
        v2 ``/api/session/{id}/prompt``. This is deliberate and load-bearing:

        - v2 ignores the session's model. Prompting a session created with a
          `model` ref produces no output and no terminal event at all, so the
          turn hangs until it times out.
        - The legacy endpoint takes ``model={providerID, modelID}`` per request
          (note `modelID`, not the v2 `id`) and honours it, which is also what
          the `opencode` CLI does.
        - It additionally accepts `system` and `agent`, so the system prompt no
          longer has to be folded into the user text.
        - `variant` names a model variant (e.g. a reasoning-effort preset such
          as `high`/`max`); the server merges the variant's provider options
          into the request. An unknown name is silently ignored server-side.

        The call blocks for the whole turn and returns ``{info, parts}``; that
        return is the authoritative completion signal and final text.
        """
        payload: dict[str, Any] = {
            "parts": [{"type": "text", "text": text}, *(files or [])],
        }
        if model:
            payload["model"] = model
        if agent:
            payload["agent"] = agent
        if system:
            payload["system"] = system
        if variant:
            payload["variant"] = variant

        data = await self._request_json(
            method="POST",
            path=f"/session/{session_id}/message",
            operation="prompt",
            payload=payload,
            timeout=timeout,
            session_id=session_id,
            ok_statuses=(200, 201),
        )
        return data if isinstance(data, dict) else {}

    async def interrupt(self, session_id: str, timeout: float = 15) -> None:
        """Abort the in-flight turn for `session_id` (best effort)."""
        try:
            await self._request_json(
                method="POST",
                path=f"/api/session/{session_id}/interrupt",
                operation="interrupt",
                timeout=timeout,
                session_id=session_id,
                ok_statuses=(200, 202, 204, 404),
            )
        except Exception as e:
            logger.warning("OpenCode interrupt failed for %s: %s", session_id, e)

    async def switch_agent(
        self, *, session_id: str, agent: str, timeout: float = 15
    ) -> None:
        await self._request_json(
            method="POST",
            path=f"/api/session/{session_id}/agent",
            operation="switch agent",
            payload={"agent": agent},
            timeout=timeout,
            session_id=session_id,
        )

    async def switch_model(
        self, *, session_id: str, model: dict[str, str], timeout: float = 15
    ) -> None:
        await self._request_json(
            method="POST",
            path=f"/api/session/{session_id}/model",
            operation="switch model",
            payload={"model": model},
            timeout=timeout,
            session_id=session_id,
        )

    async def reply_permission(
        self,
        *,
        session_id: str,
        request_id: str,
        reply: str,
        timeout: float = 15,
    ) -> None:
        """Answer a `permission.v2.asked` request (`once`/`always`/`reject`)."""
        await self._request_json(
            method="POST",
            path=f"/api/session/{session_id}/permission/{request_id}/reply",
            operation="reply permission",
            payload={"reply": reply},
            timeout=timeout,
            session_id=session_id,
            ok_statuses=(200, 201, 204, 404),
        )

    async def reply_permission_legacy(
        self,
        *,
        session_id: str,
        permission_id: str,
        response: str,
        timeout: float = 15,
    ) -> None:
        """Answer a legacy `permission.asked` request."""
        await self._request_json(
            method="POST",
            path=f"/session/{session_id}/permissions/{permission_id}",
            operation="reply permission (legacy)",
            payload={"response": response},
            timeout=timeout,
            session_id=session_id,
            ok_statuses=(200, 201, 204, 404),
        )

    async def reject_question(
        self,
        *,
        session_id: str,
        request_id: str,
        timeout: float = 15,
    ) -> None:
        """Reject an interactive question so the agent stops waiting on a human."""
        await self._request_json(
            method="POST",
            path=f"/api/session/{session_id}/question/{request_id}/reject",
            operation="reject question",
            timeout=timeout,
            session_id=session_id,
            ok_statuses=(200, 201, 204, 404),
        )

    async def stream_events(
        self,
        *,
        read_timeout: float = 300,
        connect_timeout: float = 30,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield events from the global `GET /event` SSE stream.

        The stream is server-wide: callers must filter by `properties.sessionID`.
        Events are shaped ``{"id": "evt_...", "type": ..., "properties": {...}}``.
        """
        session = self._get_session()
        url = f"{self.api_base}/event"
        # Long-lived SSE: no total timeout, rely on socket read timeout so
        # heartbeats keep the connection considered alive.
        stream_timeout = ClientTimeout(
            total=None,
            connect=connect_timeout,
            sock_connect=connect_timeout,
            sock_read=read_timeout,
        )
        async with session.get(
            url,
            headers={**self.headers, "Accept": "text/event-stream"},
            timeout=stream_timeout,
            proxy=self.proxy,
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise OpencodeAPIError(
                    operation="event stream",
                    status=resp.status,
                    body=text,
                    url=url,
                )
            async for event in _iter_events(resp):
                yield event

    async def close(self) -> None:
        session = self._session
        if session is None:
            self._closed = True
            return

        if session.closed:
            self._session = None
            self._closed = True
            return

        try:
            await session.close()
        except Exception as e:
            logger.warning(
                "Failed to close OpencodeAPIClient session cleanly: %s",
                e,
                exc_info=True,
            )
        finally:
            # Cleanup is best-effort and must not make teardown paths fail loudly.
            self._session = None
            self._closed = True

    def __del__(self) -> None:
        session = getattr(self, "_session", None)
        closed = bool(getattr(self, "_closed", False))
        if closed or session is None or session.closed:
            return
        logger.warning(
            "OpencodeAPIClient garbage collected with unclosed session; "
            "explicit close() should be called by runner lifecycle (or `async with`)."
        )

    @property
    def is_closed(self) -> bool:
        return self._closed


def _loads_or_text(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


async def _iter_events(resp: ClientResponse) -> AsyncGenerator[dict[str, Any], None]:
    async def chunks():
        async for chunk in resp.content.iter_chunked(8192):
            yield chunk

    async for parsed in iter_sse_events(chunks(), log_label="OpenCode SSE"):
        data = parsed.get("data")
        if isinstance(data, dict):
            yield data
