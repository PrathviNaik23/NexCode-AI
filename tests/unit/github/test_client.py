"""Deterministic tests for the synchronous GitHub API client."""

import httpx
import pytest

from github import GitHubClient, GitHubConfig
from github.errors import (
    GitHubAPIError,
    GitHubAuthenticationError,
    GitHubConfigurationError,
    GitHubConnectionError,
    GitHubNotFoundError,
    GitHubPermissionError,
    GitHubRateLimitError,
    GitHubResponseError,
    GitHubResponseTooLargeError,
    GitHubTimeoutError,
)


def client_for(handler, **config_values):
    return GitHubClient(
        GitHubConfig(token="secret-token", **config_values),
        transport=httpx.MockTransport(handler),
    )


def test_valid_configuration_and_environment_token(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "environment-token")
    config = GitHubConfig()
    assert config.token == "environment-token"
    assert GitHubConfig(token="explicit-token").token == "explicit-token"
    assert GitHubConfig(base_url="http://localhost:8000/api").base_url.endswith("/api")


@pytest.mark.parametrize("kwargs", [
    {"base_url": "http://api.github.com"},
    {"base_url": "https://user:password@api.github.com"},
    {"base_url": "https://api.github.com?token=x"},
    {"base_url": "https://api.github.com/#fragment"},
    {"token": ""},
    {"token": "has whitespace"},
    {"timeout": 0},
    {"max_response_bytes": 0},
    {"max_pages": 0},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(GitHubConfigurationError):
        GitHubConfig(**kwargs)


def test_missing_token_is_allowed(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert GitHubConfig().token is None


def test_authentication_headers_and_successful_get():
    def handler(request):
        assert request.headers["authorization"] == "Bearer secret-token"
        assert request.headers["accept"] == "application/vnd.github+json"
        assert request.headers["x-github-api-version"] == "2022-11-28"
        return httpx.Response(200, json={"name": "sample"})

    with client_for(handler) as client:
        assert client.get("/repos/example/sample") == {"name": "sample"}


def test_invalid_json_error():
    with client_for(lambda request: httpx.Response(200, content=b"not json")) as client:
        with pytest.raises(GitHubResponseError, match="invalid JSON"):
            client.get("/x")


def test_oversized_response_is_rejected():
    with client_for(
        lambda request: httpx.Response(200, content=b"12345"),
        max_response_bytes=4,
    ) as client:
        with pytest.raises(GitHubResponseTooLargeError):
            client.get("/x")


def test_timeout_and_connection_failure_are_mapped_safely():
    def timeout(request):
        raise httpx.ReadTimeout("secret-token in transport details")

    def connection(request):
        raise httpx.ConnectError("secret-token in transport details")

    for handler, error_type in ((timeout, GitHubTimeoutError), (connection, GitHubConnectionError)):
        with client_for(handler) as client:
            with pytest.raises(error_type) as captured:
                client.get("/x")
        assert "secret-token" not in str(captured.value)


@pytest.mark.parametrize("status,error_type", [
    (401, GitHubAuthenticationError),
    (403, GitHubPermissionError),
    (404, GitHubNotFoundError),
    (429, GitHubRateLimitError),
    (500, GitHubAPIError),
])
def test_http_errors_are_mapped_without_response_body(status, error_type):
    def handler(request):
        return httpx.Response(status, text="secret-token response body")

    with client_for(handler) as client:
        with pytest.raises(error_type) as captured:
            client.get("/x")
    assert "secret-token" not in str(captured.value)


@pytest.mark.parametrize("headers", [
    {"X-RateLimit-Remaining": "0"},
    {"Retry-After": "60"},
])
def test_403_rate_limit_headers_are_detected(headers):
    with client_for(lambda request: httpx.Response(403, headers=headers)) as client:
        with pytest.raises(GitHubRateLimitError):
            client.get("/x")


def test_pagination_follows_same_origin_next_links():
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=[2])
        return httpx.Response(
            200,
            json=[1],
            headers={"Link": '<https://api.github.com/items?page=2>; rel="next"'},
        )

    with client_for(handler) as client:
        assert client.paginate("/items", params={"page": 1}) == [1, 2]
    assert len(calls) == 2


def test_pagination_enforces_page_limit():
    handler = lambda request: httpx.Response(
        200,
        json=[1],
        headers={"Link": '<https://api.github.com/items?page=2>; rel="next"'},
    )
    with client_for(handler, max_pages=1) as client:
        with pytest.raises(GitHubResponseError, match="page limit"):
            client.paginate("/items")


@pytest.mark.parametrize("link", [
    '<https://evil.example/items?page=2>; rel="next"',
    '<https://api.github.com/items?page=2>; rel="next"; rel="prev"',
    '<https://api.github.com/items?page=2 rel="next"',
    '<https://api.github.com/items?page=2>; title="broken',
])
def test_external_or_malformed_pagination_links_are_rejected(link):
    handler = lambda request: httpx.Response(200, json=[1], headers={"Link": link})
    with client_for(handler) as client:
        with pytest.raises(GitHubResponseError):
            client.paginate("/items")


def test_paginated_response_must_be_array():
    with client_for(lambda request: httpx.Response(200, json={"items": []})) as client:
        with pytest.raises(GitHubResponseError, match="JSON array"):
            client.paginate("/items")


def test_context_manager_closes_http_client():
    client = client_for(lambda request: httpx.Response(200, json={}))
    underlying = client._client
    with client:
        assert not underlying.is_closed
    assert underlying.is_closed
