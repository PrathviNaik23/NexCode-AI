"""Vendor-neutral HTTP client for Ollama chat completions."""
from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .errors import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMResponseError,
    LLMResponseTooLargeError,
    LLMTimeoutError,
)


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5-coder:3b"
    timeout: float = 120.0
    max_response_bytes: int = 200_000

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)

        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise LLMConfigurationError("Invalid Ollama base URL")

        if not self.model or not self.model.strip():
            raise LLMConfigurationError("Model name cannot be empty")

        if self.timeout <= 0:
            raise LLMConfigurationError("Timeout must be positive")

        if self.max_response_bytes <= 0:
            raise LLMConfigurationError("Response limit must be positive")


class OllamaClient:
    """Small synchronous client with bounded HTTP responses."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        """Send a chat request and return the assistant message content."""
        self._validate_messages(messages)

        if not 0.0 <= temperature <= 2.0:
            raise LLMConfigurationError("Temperature must be between 0 and 2")

        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }

        if json_mode:
            payload["format"] = "json"

        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        request = Request(
            f"{self.config.base_url.rstrip('/')}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read(self.config.max_response_bytes + 1)
        except HTTPError:
            raise LLMConnectionError("Ollama returned an HTTP error") from None
        except (TimeoutError, socket.timeout):
            raise LLMTimeoutError("Ollama request timed out") from None
        except (URLError, OSError):
            raise LLMConnectionError("Unable to connect to Ollama") from None

        if len(raw) > self.config.max_response_bytes:
            raise LLMResponseTooLargeError(
                "Ollama response exceeded the configured size limit"
            )

        try:
            result = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise LLMResponseError("Ollama returned invalid JSON") from None

        if not isinstance(result, dict) or result.get("done") is not True:
            raise LLMResponseError("Ollama returned an incomplete response")

        message = result.get("message")
        if not isinstance(message, dict):
            raise LLMResponseError("Ollama response is missing its message")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("Ollama returned empty message content")

        return content

    @staticmethod
    def _validate_messages(messages: list[dict[str, str]]) -> None:
        if not isinstance(messages, list) or not messages:
            raise LLMConfigurationError("At least one message is required")

        for message in messages:
            if not isinstance(message, dict):
                raise LLMConfigurationError("Messages must be dictionaries")

            if message.get("role") not in {"system", "user", "assistant"}:
                raise LLMConfigurationError("Unsupported message role")

            if not isinstance(message.get("content"), str):
                raise LLMConfigurationError("Message content must be text")