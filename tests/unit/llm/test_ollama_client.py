
import json
import socket
from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from intelligence.llm import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMResponseError,
    LLMResponseTooLargeError,
    LLMTimeoutError,
    OllamaClient,
    OllamaConfig,
)


def make_response(content="Hello", done=True):
    payload = json.dumps({
        "message": {"role": "assistant", "content": content},
        "done": done,
    }).encode()

    response = MagicMock()
    response.__enter__.return_value = BytesIO(payload)
    response.__exit__.return_value = False
    return response


def test_successful_chat_returns_assistant_content():
    client = OllamaClient()

    with patch(
        "intelligence.llm.client.urlopen",
        return_value=make_response("Hello NexCode"),
    ):
        result = client.chat([{"role": "user", "content": "Hello"}])

    assert result == "Hello NexCode"


def test_json_mode_is_included_in_request():
    client = OllamaClient()

    with patch(
        "intelligence.llm.client.urlopen",
        return_value=make_response('{"status":"success"}'),
    ) as mocked:
        client.chat(
            [{"role": "user", "content": "Return JSON"}],
            json_mode=True,
        )

    request = mocked.call_args.args[0]
    payload = json.loads(request.data)

    assert payload["format"] == "json"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0.0


def test_configurable_model_is_used():
    config = OllamaConfig(model="llama3.2:latest")
    client = OllamaClient(config)

    with patch(
        "intelligence.llm.client.urlopen",
        return_value=make_response(),
    ) as mocked:
        client.chat([{"role": "user", "content": "Hello"}])

    payload = json.loads(mocked.call_args.args[0].data)
    assert payload["model"] == "llama3.2:latest"


def test_invalid_message_is_rejected():
    client = OllamaClient()

    with pytest.raises(LLMConfigurationError):
        client.chat([])


def test_unsupported_role_is_rejected():
    client = OllamaClient()

    with pytest.raises(LLMConfigurationError):
        client.chat([{"role": "admin", "content": "Hello"}])


def test_invalid_temperature_is_rejected():
    client = OllamaClient()

    with pytest.raises(LLMConfigurationError):
        client.chat(
            [{"role": "user", "content": "Hello"}],
            temperature=3,
        )


def test_connection_failure_is_sanitized():
    client = OllamaClient()

    with patch(
        "intelligence.llm.client.urlopen",
        side_effect=URLError("private connection details"),
    ):
        with pytest.raises(LLMConnectionError, match="Unable to connect"):
            client.chat([{"role": "user", "content": "Hello"}])


def test_timeout_is_reported():
    client = OllamaClient()

    with patch(
        "intelligence.llm.client.urlopen",
        side_effect=socket.timeout(),
    ):
        with pytest.raises(LLMTimeoutError):
            client.chat([{"role": "user", "content": "Hello"}])


def test_http_error_is_sanitized():
    client = OllamaClient()

    error = HTTPError(
        url="http://localhost:11434/api/chat",
        code=500,
        msg="private server detail",
        hdrs=None,
        fp=BytesIO(b"private response"),
    )

    with patch(
        "intelligence.llm.client.urlopen",
        side_effect=error,
    ):
        with pytest.raises(LLMConnectionError):
            client.chat([{"role": "user", "content": "Hello"}])


def test_invalid_json_response_is_rejected():
    client = OllamaClient()
    response = MagicMock()
    response.__enter__.return_value = BytesIO(b"not-json")
    response.__exit__.return_value = False

    with patch(
        "intelligence.llm.client.urlopen",
        return_value=response,
    ):
        with pytest.raises(LLMResponseError):
            client.chat([{"role": "user", "content": "Hello"}])


def test_incomplete_response_is_rejected():
    client = OllamaClient()

    with patch(
        "intelligence.llm.client.urlopen",
        return_value=make_response(done=False),
    ):
        with pytest.raises(LLMResponseError):
            client.chat([{"role": "user", "content": "Hello"}])


def test_empty_content_is_rejected():
    client = OllamaClient()

    with patch(
        "intelligence.llm.client.urlopen",
        return_value=make_response("   "),
    ):
        with pytest.raises(LLMResponseError):
            client.chat([{"role": "user", "content": "Hello"}])


def test_oversized_response_is_rejected():
    config = OllamaConfig(max_response_bytes=20)
    client = OllamaClient(config)

    response = MagicMock()
    response.__enter__.return_value = BytesIO(b"x" * 21)
    response.__exit__.return_value = False

    with patch(
        "intelligence.llm.client.urlopen",
        return_value=response,
    ):
        with pytest.raises(LLMResponseTooLargeError):
            client.chat([{"role": "user", "content": "Hello"}])


def test_invalid_configuration_is_rejected():
    with pytest.raises(LLMConfigurationError):
        OllamaConfig(timeout=0)

    with pytest.raises(LLMConfigurationError):
        OllamaConfig(model="")
