"""Constants for the Antigravity (`agy acp`) agent runner."""

ANTIGRAVITY_PROVIDER_TYPE = "antigravity"
"""Provider adapter type name, also used as `agent_runner_type`."""

ANTIGRAVITY_SESSION_ID_KEY = "antigravity_session_id"
"""Shared-preferences key mapping a umo to its Antigravity session id."""

ANTIGRAVITY_SESSION_PREFIX = "antigravity-ephemeral"
"""Fallback session scope used when the request carries no session id."""

ANTIGRAVITY_DEFAULT_WORKSPACE_DIRNAME = "antigravity"
"""Default workspace directory name under `data/workspaces/`."""

ANTIGRAVITY_DEFAULT_EXECUTABLE = "agy"
"""Default `agy` command name; resolved through PATH (Windows: agy.exe)."""

ANTIGRAVITY_KNOWN_MODELS = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-4-hydrogen",
    "gemini-pro-orchestrator-neon",
    "gemini-pro-orchestrator",
    "gemini-pro-orchestrator-argon",
    "gemini-3.8-flash",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)
"""Model slugs observed from `agy acp` 1.5.x session config options.

Only a fallback for the dashboard picker's first paint; the live catalog
comes from `/agent_runner/antigravity/models`.
"""

ANTIGRAVITY_KNOWN_THOUGHT_LEVELS = ("low", "medium", "high", "xhigh")
"""Thinking-effort config values observed from `agy acp` 1.5.x."""

ANTIGRAVITY_SESSION_MODES = ("default", "accept-edits", "auto", "plan")
"""agy session permission modes (map loosely onto OpenCode permission presets)."""

ANTIGRAVITY_MCP_SERVER_NAME = "astrbot-tools"
"""Name agy shows for the AstrBot tool MCP server."""

ANTIGRAVITY_MCP_SHIM_FILENAME = "astrbot-antigravity-mcp.py"
"""Session-scoped MCP server script written into the workspace."""

ANTIGRAVITY_BRIDGE_CONFIG_FILENAME = "astrbot-bridge.json"
"""Bridge url/token file re-read by the MCP shim on every call."""

ANTIGRAVITY_REPLY_FORMAT_RULE = (
    "Reply formatting: when your answer needs a line break, write a real "
    "newline character. Never write literal backslash-n (\\n) or backslash-r "
    "escape sequences in the reply text -- the messenger shows them to the "
    "user as raw text and cannot turn them into real line breaks."
)
"""Written into the workspace context file alongside the persona.

Same rationale as the OpenCode runner: coding-agent runtimes habitually emit
literal ``\\n`` in IM replies, and the runner also normalizes the final text
(see `_literal_escapes_to_newlines` shared with the OpenCode runner).
"""
