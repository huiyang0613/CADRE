"""Read-only, schema-bound model transport shared by every Agent call.

A provider turns one prompt (plus optional images) into one JSON response file.
Call sites keep their own retries, validation, budgets and archives; only the
command, stdin, process options, response extraction and event reading differ.
The module uses only the standard library so frozen tools can load it by path.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil

PROVIDERS = ("codex_cli", "claude_cli")
DEFAULT_CODEX_MODEL = "gpt-6-astra"
DEFAULT_CODEX_EFFORT = "high"
CODEX_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
CODEX_TOOL_ITEMS = frozenset({"command_execution", "file_change", "mcp_tool_call", "web_search"})
# Claude Code returns --json-schema output through this built-in tool; it is the
# response channel, not tool access.
CLAUDE_OUTPUT_TOOL = "StructuredOutput"
# Linux rejects a single argv string above MAX_ARG_STRLEN (131072 bytes).
SCHEMA_ARGUMENT_LIMIT = 120000
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".webp": "image/webp", ".gif": "image/gif"}
# Variables describing a parent Claude Code session. A child inheriting them
# would join that session or take its effort; authentication variables remain.
PARENT_SESSION_VARIABLES = frozenset({"CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_AGENT_SDK_VERSION"})
KEPT_CLAUDE_CODE_VARIABLES = frozenset({"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "CLAUDE_CODE_SKIP_BEDROCK_AUTH",
    "CLAUDE_CODE_SKIP_VERTEX_AUTH", "CLAUDE_CODE_SKIP_FOUNDRY_AUTH"})


def provider(options):
    """The configured provider; the Codex CLI when none is named."""
    return options.get("provider", "codex_cli")


def executable(options):
    """The provider CLI: a configured name is looked up on PATH, a path is used as given."""
    configured = options["cli_path"]
    found = configured if os.sep in configured else shutil.which(configured)
    if not found or not Path(found).is_file():
        raise FileNotFoundError(f"Feedback CLI not found: {configured}")
    return str(Path(found).resolve())


def validate(options, *, agent_runtime):
    name = provider(options)
    if name not in PROVIDERS:
        raise ValueError(f"Unsupported feedback provider: {name}")
    if name == "codex_cli" and (options.get("effort") or DEFAULT_CODEX_EFFORT) not in CODEX_EFFORTS:
        raise ValueError("Unsupported Codex reasoning effort")
    if name == "claude_cli":
        # Claude Code is called only through the agent model-call path.
        if not agent_runtime:
            raise ValueError("claude_cli is supported only on the agent model-call path")
        if options.get("effort") not in CLAUDE_EFFORTS:
            raise ValueError("claude_cli requires an explicit effort: " + ", ".join(CLAUDE_EFFORTS))
        if not isinstance(options.get("model"), str) or not options["model"]:
            raise ValueError("claude_cli requires an explicit model")


def command(options, *, schema, response, workdir, images=()):
    """Complete argv, including the Codex stdin marker."""
    if provider(options) == "claude_cli":
        text = Path(schema).read_text()
        if len(text.encode()) > SCHEMA_ARGUMENT_LIMIT:
            raise ValueError("Response schema exceeds the Claude CLI argument limit")
        # The empty setting-source list keeps CLAUDE.md, AGENTS.md and user or
        # project settings out of the request; tools are limited to the output channel.
        return [options["cli_path"], "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                "--verbose", "--model", options["model"], "--effort", options["effort"], "--tools", "",
                "--json-schema", text, "--no-session-persistence", "--setting-sources", "",
                "--strict-mcp-config", "--disable-slash-commands"]
    argv = [options["cli_path"], "exec", "--sandbox", "read-only", "--ephemeral", "--json",
            "--model", options.get("model") or DEFAULT_CODEX_MODEL,
            "-c", 'model_reasoning_effort=' + json.dumps(options.get("effort") or DEFAULT_CODEX_EFFORT),
            "--output-schema", str(schema),
            "--output-last-message", str(response), "-C", str(workdir), "--skip-git-repo-check"]
    for filename in images:
        argv.extend(["--image", str(filename)])
    return [*argv, "-"]


def stdin(options, prompt, images=(), segments=None):
    """Provider input. ``segments`` lists (images, text) parts whose texts join to ``prompt``.

    Claude receives each part's images before its text, so a continuation that
    appends parts keeps the earlier request as an exact cacheable prefix.
    """
    if provider(options) != "claude_cli":
        return prompt
    segments = segments if segments is not None else [(images, prompt)]
    if "".join(text for _, text in segments) != prompt:
        raise ValueError("Request segments do not join to the request text")
    content = []
    for part_images, text in segments:
        for filename in part_images:
            media = IMAGE_TYPES.get(Path(filename).suffix.lower())
            if media is None:
                raise ValueError(f"Unsupported image type for claude_cli: {filename}")
            content.append({"type": "image", "source": {"type": "base64", "media_type": media,
                            "data": base64.b64encode(Path(filename).read_bytes()).decode()}})
        content.append({"type": "text", "text": text})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def process_options(options, workdir):
    """Extra subprocess arguments; Codex receives its directory through -C."""
    if provider(options) != "claude_cli":
        return {}
    env = {key: value for key, value in os.environ.items()
           if key not in PARENT_SESSION_VARIABLES
           and not (key.startswith("CLAUDE_CODE_") and key not in KEPT_CLAUDE_CODE_VARIABLES)}
    return {"cwd": str(workdir), "env": env}


def events(stdout):
    rows = []
    for line in stdout.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def collect_response(options, stdout, response):
    """Write the provider's final answer where Codex writes --output-last-message.

    Non-JSON text is kept, so the caller's validation reports and retries it
    exactly as it does for a malformed Codex message.
    """
    if provider(options) != "claude_cli":
        return
    result = next((e for e in reversed(events(stdout)) if e.get("type") == "result"), None)
    if result is None:
        return
    if result.get("structured_output") is not None:
        Path(response).write_text(json.dumps(result["structured_output"], ensure_ascii=False))
    elif isinstance(result.get("result"), str) and not result.get("is_error"):
        Path(response).write_text(result["result"])


def usage_limit(events):
    """The provider's refused usage window: {'resets_at': epoch seconds, ...}, or None.

    Claude Code reports a refused subscription window as a rate_limit_event
    followed by a 429 result; the request itself was never processed.
    """
    if not any(e.get("type") == "result" and e.get("api_error_status") == 429 for e in events):
        return None
    refused = [e["rate_limit_info"] for e in events if e.get("type") == "rate_limit_event"
               and e.get("rate_limit_info", {}).get("status") == "rejected"]
    info = refused[-1] if refused else {}
    return {"resets_at": info.get("resetsAt"), "window": info.get("rateLimitType"),
            "windows": info.get("unifiedWindows")}


def tool_event(event):
    """True when a provider event shows access beyond the supplied input."""
    if event.get("item", {}).get("type") in CODEX_TOOL_ITEMS:
        return True
    kind = event.get("type")
    if kind == "system" and event.get("subtype") == "init":
        return event.get("tools") != [CLAUDE_OUTPUT_TOOL] or bool(event.get("mcp_servers"))
    if kind == "assistant" and isinstance(event.get("message"), dict):
        return any(isinstance(block, dict) and (block.get("type") in ("server_tool_use", "mcp_tool_use")
                   or (block.get("type") == "tool_use" and block.get("name") != CLAUDE_OUTPUT_TOOL))
                   for block in event["message"].get("content") or [])
    if kind == "result":
        return bool(event.get("permission_denials"))
    return False


def usage(event):
    """Provider-reported usage carried by one event, or None.

    Claude totals are mapped to the Codex fields read by trace export: total
    input includes cache reads and writes, of which cache reads are cached.
    The provider's own accounting is kept beside them.
    """
    if event.get("type") == "turn.completed":
        return event.get("usage", {})
    if event.get("type") == "result" and isinstance(event.get("usage"), dict):
        raw = event["usage"]
        parts = [raw.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
        return {"input_tokens": sum(parts) if all(type(v) is int for v in parts) else None,
                "cached_input_tokens": raw.get("cache_read_input_tokens"),
                "output_tokens": raw.get("output_tokens"),
                "provider_usage": raw, "model_usage": event.get("modelUsage"),
                "total_cost_usd": event.get("total_cost_usd"), "num_turns": event.get("num_turns")}
    return None


def resolved_model(rows):
    """The model a provider reports serving; the Codex JSON events do not expose it."""
    for event in rows:
        if event.get("type") == "system" and event.get("subtype") == "init" and event.get("model"):
            return event["model"]
    return None


def identity(options):
    cli = executable(options)
    return {"provider": provider(options), "cli_path": cli, "cli_sha256": hashlib.sha256(Path(cli).read_bytes()).hexdigest()}


def load(source_root):
    """Load this module from a frozen source tree without changing sys.path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "frozen_agent_transport", Path(source_root)/"cadre/framework/agent_transport.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
