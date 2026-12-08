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
    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        last_error: Exception | None = None
        for attempt in range(RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,  # type: ignore[arg-type]
                    tools=tools,  # type: ignore[arg-type]
                    tool_choice="auto",
                )
            except Exception as exc:  # transient HTTP/connection errors
                last_error = exc
                if attempt < RETRIES - 1:
                    time.sleep(RETRY_DELAYS[attempt])
                    continue
                raise LLMError(f"{type(exc).__name__}: {exc}") from exc

            choice = response.choices[0]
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
        raise LLMError(str(last_error))
