OPENCODE_PROVIDER_TYPE = "opencode"
"""Provider adapter type name, also used as `agent_runner_type`."""

OPENCODE_AGENT_RUNNER_PROVIDER_ID_KEY = "opencode_agent_runner_provider_id"
"""`provider_settings` key holding the selected OpenCode provider id."""

OPENCODE_SESSION_ID_KEY = "opencode_session_id"
"""Shared-preferences key mapping a umo to its OpenCode session id."""

OPENCODE_SESSION_PREFIX = "opencode-ephemeral"
"""Fallback session scope used when the request carries no session id."""

OPENCODE_DEFAULT_WORKSPACE_DIRNAME = "opencode"
"""Default workspace directory name under `data/workspaces/`."""

OPENCODE_DEFAULT_PORT = 4096
OPENCODE_DEFAULT_HOSTNAME = "127.0.0.1"
OPENCODE_DEFAULT_EXECUTABLE = "opencode"

OPENCODE_SERVER_READY_EVENT = "server.connected"
"""First event pushed on `GET /event`; used as a subscribe barrier."""

OPENCODE_HEARTBEAT_EVENT = "server.heartbeat"
"""Periodic keep-alive event; carries no session payload."""

# OpenCode exposes two self-consistent API generations over one event stream.
# The runner speaks the legacy one end to end, because only its prompt endpoint
# honours a per-request model (see OpencodeAPIClient.prompt). Mixing the two --
# a v2 prompt with legacy events, or vice versa -- silently yields no events.
OPENCODE_EVENT_PART_DELTA = "message.part.delta"
"""Incremental output: ``{sessionID, messageID, partID, field, delta}``."""

OPENCODE_EVENT_PART_UPDATED = "message.part.updated"
"""Whole-part update: ``{sessionID, part}``; carries tool state transitions."""

OPENCODE_EVENT_SESSION_IDLE = "session.idle"
"""Turn finished. Only emitted on the legacy path, never by the v2 one."""

OPENCODE_EVENT_SESSION_ERROR = "session.error"
"""Turn failed: ``{sessionID, error}``."""

OPENCODE_DELTA_TEXT_FIELD = "text"
"""`message.part.delta.field` value naming the part property being appended.

The field is a *property name*, not a content kind: reasoning parts store
their content in a property that is also called ``text``, so both answer text
and thinking stream under this same field value. Telling them apart requires
the owning part's ``type`` (see ``OPENCODE_PART_TYPE_*``), announced by the
``message.part.updated`` event that precedes a part's deltas.
"""

OPENCODE_DELTA_REASONING_FIELD = "reasoning"
"""`message.part.delta.field` value for servers that label reasoning deltas.

Observed servers stream reasoning under ``field == "text"`` instead (see
above); this value is kept for versions that do label it explicitly.
"""

OPENCODE_PART_TYPE_TEXT = "text"
"""Message part type carrying user-visible answer text."""

OPENCODE_PART_TYPE_REASONING = "reasoning"
"""Message part type carrying model thinking; must never reach the chat."""

OPENCODE_REPLY_FORMAT_RULE = (
    "Reply formatting: when your answer needs a line break, write a real "
    "newline character. Never write literal backslash-n (\\n) or backslash-r "
    "escape sequences in the reply text -- the messenger shows them to the "
    "user as raw text and cannot turn them into real line breaks."
)
"""Appended to every prompt's system field.

Coding-agent runtimes (OpenCode and the models behind them) habitually write
``\\n`` as two literal characters where a line break is meant; IM channels
display those as visible "\\n" litter and their per-line message splitting
never sees a break. Prompting alone is not a guarantee -- the runner also
normalizes its final reply (see `_literal_escapes_to_newlines`) -- but it keeps
most replies naturally multi-line instead of repaired after the fact.
"""
