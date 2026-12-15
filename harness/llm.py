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
        self._clients: dict[tuple[str, str], OpenAI] = {}
        try:
            self.client: OpenAI | None = OpenAI(
                api_key=config.api_key, base_url=config.base_url
            )
        except Exception:
            # Primary key may be empty when a later provider has the key;
            # per-provider clients are built lazily in _client_for.
            self.client = None

    def _attempts(self) -> list[tuple[str, str, str]]:
        """Ordered (model, base_url, api_key) attempts, keyed ones only."""
        if self.config.providers:
            raw = [(p.model, p.base_url, p.api_key) for p in self.config.providers]
        else:
            raw = [(self.config.model, self.config.base_url, self.config.api_key)]
            raw += [
                (m, self.config.base_url, self.config.api_key)
                for m in self.config.fallback_models
            ]
        attempts: list[tuple[str, str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for model, base_url, api_key in raw:
            ident = (model, base_url, api_key)
            if model and api_key and ident not in seen:
                seen.add(ident)
                attempts.append(ident)
        return attempts

    def _client_for(self, base_url: str, api_key: str) -> OpenAI:
        clients = getattr(self, "_clients", None)
        if clients is None:
            clients = {}
            self._clients = clients
        cache_key = (base_url, api_key)
        if cache_key not in clients:
            primary = getattr(self, "client", None)
            if (
                primary is not None
                and base_url == self.config.base_url
                and api_key == self.config.api_key
            ):
                clients[cache_key] = primary
            else:
                clients[cache_key] = OpenAI(api_key=api_key, base_url=base_url)
        return clients[cache_key]

    # [Tool Calling] Sends messages + TOOL_SCHEMAS with retry backoff and normalizes
    # the assistant response (content + tool_calls) and token usage for the loop.
    # Attempts are tried in order: providers list (or config.model, then
    # config.fallback_models on the same endpoint). Permanent errors
    # (400/401/404, e.g. a deprecated model) move straight to the next
    # attempt; transient errors retry with backoff on the same attempt.
    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        last_error: Exception | None = None
        for model, base_url, api_key in self._attempts():
            choice = None
            for attempt in range(RETRIES):
                try:
                    client = self._client_for(base_url, api_key)
                    response = client.chat.completions.create(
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
        raise LLMError("no provider attempt with an API key")
