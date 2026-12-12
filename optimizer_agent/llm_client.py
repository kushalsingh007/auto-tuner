"""Transport-only LLM client supporting OpenAI HTTP APIs and Cursor SDK.

Purpose:
  Handles network/SDK communication with the configured language model and
  executes bounded tool-call turns, returning parsed JSON dictionaries.
  Contains zero RocksDB prompt text or domain rules (those live in
  `reasoner.py`).

Environment variables:
  - `OPTIMIZER_LLM_BACKEND`: `'openai'` (default) or `'cursor'`.
  - `OPTIMIZER_LLM_MODEL`: model identifier (default `'gpt-6.2-astra-high'`).
  - `OPENAI_API_KEY` / `OPENAI_BASE_URL`: credentials for `'openai'` backend.
  - `CURSOR_API_KEY`: credentials for `'cursor'` backend.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from optimizer_agent import agent_tools

DEFAULT_MODEL = "gpt-6.2-astra-high"
REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_CURSOR_MODEL_PREFIXES = (
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-5.6-sol",
    "claude-fable",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "composer-",
    "gemini-4-",
    "cursor-grok-",
    "grok-4.7",
)


class LLMError(RuntimeError):
    """Raised when an LLM API call fails or returns non-JSON text."""


def _get_env(name: str, default: str) -> str:
    return os.environ.get(name) or default


def _resolve_default_backend() -> str:
    configured = _get_env("OPTIMIZER_LLM_BACKEND", "")
    model = _get_env("OPTIMIZER_LLM_MODEL", DEFAULT_MODEL)
    if (
        model.startswith(_CURSOR_MODEL_PREFIXES)
        and os.environ.get("CURSOR_API_KEY")
        and not os.environ.get("OPENAI_BASE_URL")
    ):
        return "cursor"
    return configured or (
        "cursor" if os.environ.get("CURSOR_API_KEY") else "openai"
    )


@dataclass(frozen=True)
class LLMConfig:
    """Backend, model name, and endpoint settings for `ChatClient`."""

    backend: str = field(default_factory=_resolve_default_backend)
    model: str = field(
        default_factory=lambda: _get_env("OPTIMIZER_LLM_MODEL", DEFAULT_MODEL)
    )
    base_url: str = field(
        default_factory=lambda: _get_env(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
    )
    temperature: float = 0.2
    timeout_secs: int = 120

    @property
    def api_key_env(self) -> str:
        """Name of the environment variable holding the backend's API key."""
        return (
            "CURSOR_API_KEY" if self.backend == "cursor" else "OPENAI_API_KEY"
        )

    @property
    def api_key(self) -> str | None:
        """API key value read from the environment (never logged)."""
        return os.environ.get(self.api_key_env)


def build_cursor_model_selection(model: str) -> Any:
    """Converts `'gpt-6.2-astra-high'` into a `cursor_sdk.ModelSelection`."""
    from cursor_sdk import ModelParameterValue, ModelSelection

    base_model, _, effort = model.rpartition("-")
    if base_model and effort in REASONING_EFFORTS:
        return ModelSelection(
            id=base_model,
            params=[ModelParameterValue(id="reasoning", value=effort)],
        )
    return ModelSelection(id=model)


def _extract_json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise LLMError("reply contained no JSON object")
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LLMError(f"reply JSON did not parse: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMError("reply JSON was not an object")
    return parsed


class ChatClient:
    """Sends prompts and optional tool schemas to OpenAI or Cursor SDK."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        """Initializes the client with `config` or environment defaults."""
        self.config = config or LLMConfig()

    @property
    def available(self) -> bool:
        """Returns `True` if the required API key is set in `os.environ`."""
        return bool(self.config.api_key)

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        """Sends a single prompt without tools and returns parsed JSON."""
        reply, _ = self.complete_with_tools(system, user, tool_specs=None)
        return reply

    def complete_with_tools(
        self,
        system: str,
        user: str,
        tool_specs: Sequence[agent_tools.ToolSpec] | None = None,
        max_tool_steps: int = 4,
    ) -> tuple[dict[str, Any], int]:
        """Runs up to `max_tool_steps` tool calls, then parses final JSON.

        Args:
            system: System instructions prompt.
            user: User context payload.
            tool_specs: Optional read-only diagnostic tools the model may call.
            max_tool_steps: Maximum tool-invocation rounds before forcing a
                final JSON reply.

        Returns:
            Tuple of `(parsed_json_dict, num_tool_calls_executed)`.
        """
        if not self.available:
            raise LLMError(f"{self.config.api_key_env} is not set")
        if self.config.backend == "cursor":
            return self._complete_via_cursor(system, user, tool_specs)
        return self._complete_via_openai(
            system, user, tool_specs, max_tool_steps
        )

    def _send_openai_http(self, request_body: dict[str, Any]) -> dict[str, Any]:
        endpoint = self.config.base_url.rstrip("/") + "/chat/completions"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(request_body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.config.timeout_secs
            ) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMError(f"chat request failed: {exc}") from exc

    def _complete_via_openai(
        self,
        system: str,
        user: str,
        tool_specs: Sequence[agent_tools.ToolSpec] | None,
        max_tool_steps: int,
    ) -> tuple[dict[str, Any], int]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        tools_by_name = {spec.name: spec for spec in (tool_specs or ())}
        tool_calls_count = 0

        for step in range(max_tool_steps + 1):
            body: dict[str, Any] = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "messages": messages,
            }
            if tools_by_name and step < max_tool_steps:
                body["tools"] = [
                    spec.to_openai_tool() for spec in tools_by_name.values()
                ]
            else:
                body["response_format"] = {"type": "json_object"}

            response_data = self._send_openai_http(body)
            try:
                message = response_data["choices"][0]["message"]
            except (KeyError, IndexError) as exc:
                raise LLMError(f"unexpected chat response: {exc}") from exc

            requested_calls = message.get("tool_calls") or []
            if requested_calls and tools_by_name and step < max_tool_steps:
                messages.append(message)
                for call in requested_calls:
                    fn_info = call.get("function", {})
                    tool_name = fn_info.get("name", "")
                    raw_args = fn_info.get("arguments") or "{}"
                    parsed_args = (
                        json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else raw_args
                    )
                    spec = tools_by_name.get(tool_name)
                    tool_output = (
                        spec.handler(parsed_args)
                        if spec is not None
                        else {"error": f"unknown tool {tool_name}"}
                    )
                    tool_calls_count += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", ""),
                            "content": json.dumps(tool_output),
                        }
                    )
                continue

            content = message.get("content") or ""
            return _extract_json_object(content), tool_calls_count

        raise LLMError("exceeded max_tool_steps without final JSON reply")

    def _complete_via_cursor(
        self,
        system: str,
        user: str,
        tool_specs: Sequence[agent_tools.ToolSpec] | None,
    ) -> tuple[dict[str, Any], int]:
        try:
            from cursor_sdk import (
                Agent,
                AgentOptions,
                CursorAgentError,
                CustomTool,
                LocalAgentOptions,
            )
        except ImportError as exc:
            raise LLMError("cursor-sdk is not installed") from exc

        tool_calls_count = 0
        custom_tools: dict[str, Any] = {}
        for spec in tool_specs or ():

            def _bind_tool_handler(bound_spec: agent_tools.ToolSpec):
                def _execute(args: Any, _ctx: Any) -> Any:
                    nonlocal tool_calls_count
                    tool_calls_count += 1
                    return bound_spec.handler(dict(args or {}))

                return _execute

            custom_tools[spec.name] = CustomTool(
                execute=_bind_tool_handler(spec),
                description=spec.description,
                input_schema=spec.input_schema,
            )

        tool_instruction = (
            "You may call the provided custom diagnostic tools if helpful, "
            "then reply with the JSON object only."
            if custom_tools
            else "Do not use any tools. Reply with the JSON object only."
        )
        full_prompt = f"{system}\n\n{tool_instruction}\n\n{user}"
        with tempfile.TemporaryDirectory(prefix="autotuner-agent-") as empty_cwd:
            try:
                result = Agent.prompt(
                    full_prompt,
                    AgentOptions(
                        api_key=self.config.api_key,
                        model=build_cursor_model_selection(self.config.model),
                        local=LocalAgentOptions(
                            cwd=empty_cwd,
                            custom_tools=custom_tools or None,
                        ),
                    ),
                )
            except CursorAgentError as exc:
                raise LLMError(f"cursor agent failed: {exc}") from exc
        if result.status != "finished":
            raise LLMError(f"cursor agent status: {result.status}")
        return _extract_json_object(str(result.result)), tool_calls_count
