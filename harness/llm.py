"""Thin wrapper over an OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI

from .config import Config
from .errors import LLMError

RETRIES = 3
RETRY_DELAYS = (2, 5, 10)


# [Tool Calling / Model Client] OpenAI-compatible client with native function calling.
class LLM:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    # [Tool Calling] Sends messages + TOOL_SCHEMAS with retry backoff and normalizes
    # the assistant response (content + tool_calls) and token usage for the loop.
    # Models are tried in order: config.model, then config.fallback_models.
    # Permanent errors (400/401/404, e.g. a deprecated model) move straight to
    # the next model; transient errors retry with backoff on the same model.
    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        models: list[str] = []
        for name in [self.config.model, *self.config.fallback_models]:
            if name and name not in models:
                models.append(name)
        last_error: Exception | None = None
        for model in models:
            choice = None
            for attempt in range(RETRIES):
                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,  # type: ignore[arg-type]
                        tools=tools,  # type: ignore[arg-type]
                        tool_choice="auto",
                    )
                    choice = response.choices[0]
                except Exception as exc:  # transient HTTP/connection errors
                    last_error = exc
                    status = getattr(exc, "status_code", None)
                    if status in (400, 401, 404) or attempt == RETRIES - 1:
                        break
                    time.sleep(RETRY_DELAYS[attempt])
                    continue
                break
            if choice is None:
                continue
            message = choice.message
            out: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
            if message.tool_calls:
                out["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in message.tool_calls
                ]
            usage = None
            if response.usage is not None:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            return out, usage
        if last_error is not None:
            raise LLMError(f"{type(last_error).__name__}: {last_error}") from last_error
        raise LLMError("no model was configured")
