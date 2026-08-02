"""Reusable Server-Sent Events (SSE) parsing helpers.

The parser is deliberately decoupled from any HTTP client: it consumes an async
iterator of raw byte chunks, so callers can feed it aiohttp/httpx responses or
in-memory fixtures alike.
"""

import codecs
import json
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from astrbot.core import logger

SSE_MAX_BUFFER_CHARS = 1_048_576
"""Flush threshold for a block that never reaches its delimiter."""


def normalize_sse_newlines(text: str) -> str:
    """Normalize CRLF/CR to LF so block splitting works on every platform."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_sse_data(data_lines: list[str]) -> Any:
    """Decode the accumulated `data:` lines of one SSE block.

    Falls back to the raw joined text when the payload is not valid JSON.
    """
    raw_data = "\n".join(data_lines)
    try:
        return json.loads(raw_data)
    except json.JSONDecodeError:
        return raw_data


def parse_sse_block(block: str) -> dict[str, Any] | None:
    """Parse a single SSE block into an ``{id, event, data}`` mapping.

    Returns None when the block carries no `data:` line (comments, keep-alives).
    """
    if not block.strip():
        return None

    event_name = "message"
    event_id: str | None = None
    data_lines: list[str] = []
    for line in block.splitlines():
        if line.startswith(":"):
            # Comment / keep-alive line.
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif line.startswith("id:"):
            event_id = line[3:].strip()

    if not data_lines:
        return None
    return {"id": event_id, "event": event_name, "data": parse_sse_data(data_lines)}


async def iter_sse_events(
    chunks: AsyncIterator[bytes],
    *,
    max_buffer_chars: int = SSE_MAX_BUFFER_CHARS,
    log_label: str = "SSE",
) -> AsyncGenerator[dict[str, Any], None]:
    """Yield parsed SSE events from an async iterator of byte chunks.

    Args:
        chunks: Async iterator producing raw response bytes.
        max_buffer_chars: Flush an oversized delimiter-less block past this size
            to keep memory bounded on misbehaving servers.
        log_label: Prefix used when logging oversized-buffer warnings.
    """
    # Use a forgiving decoder at network boundaries so malformed bytes do not
    # abort stream parsing.
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buffer = ""

    async for chunk in chunks:
        buffer += normalize_sse_newlines(decoder.decode(chunk))

        while "\n\n" in buffer:
            block, buffer = buffer.split("\n\n", 1)
            parsed = parse_sse_block(block)
            if parsed is not None:
                yield parsed

        if len(buffer) > max_buffer_chars:
            logger.warning(
                "%s parser buffer exceeded %d chars without delimiter; "
                "flushing oversized block to prevent unbounded memory growth.",
                log_label,
                max_buffer_chars,
            )
            parsed = parse_sse_block(buffer)
            if parsed is not None:
                yield parsed
            buffer = ""

    # Flush whatever remained after the stream ended.
    buffer += normalize_sse_newlines(decoder.decode(b"", final=True))
    while "\n\n" in buffer:
        block, buffer = buffer.split("\n\n", 1)
        parsed = parse_sse_block(block)
        if parsed is not None:
            yield parsed

    if buffer.strip():
        parsed = parse_sse_block(buffer)
        if parsed is not None:
            yield parsed
