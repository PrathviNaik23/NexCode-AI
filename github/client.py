"""Synchronous, bounded GitHub REST API client."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urljoin, urlsplit

import httpx

from .errors import (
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


def _positive_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class GitHubConfig:
    """Immutable configuration for one GitHub API client."""

    token: str | None = None
    base_url: str = "https://api.github.com"
    timeout: float = 15.0
    max_response_bytes: int = 2 * 1024 * 1024
    max_pages: int = 10

    def __post_init__(self) -> None:
        token = os.getenv("GITHUB_TOKEN") if self.token is None else self.token
        if token is not None and (
            not isinstance(token, str) or not token or any(char.isspace() for char in token)
        ):
            raise GitHubConfigurationError("GitHub token must be non-empty and contain no whitespace")
        object.__setattr__(self, "token", token)

        if not isinstance(self.base_url, str):
            raise GitHubConfigurationError("GitHub base URL must be a string")
        try:
            parsed = urlsplit(self.base_url)
            hostname = parsed.hostname
            _ = parsed.port
        except ValueError as error:
            raise GitHubConfigurationError("GitHub base URL is invalid") from error
        if (
            parsed.scheme not in {"http", "https"}
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise GitHubConfigurationError("GitHub base URL is invalid")
        local = hostname.lower() == "localhost" or hostname.lower().endswith(".localhost") or hostname in {
            "127.0.0.1", "::1",
        }
        if parsed.scheme != "https" and not local:
            raise GitHubConfigurationError("HTTPS is required for non-local GitHub API URLs")
        if not _positive_number(self.timeout):
            raise GitHubConfigurationError("GitHub timeout must be positive")
        if not isinstance(self.max_response_bytes, int) or isinstance(self.max_response_bytes, bool) or self.max_response_bytes <= 0:
            raise GitHubConfigurationError("GitHub response limit must be positive")
        if not isinstance(self.max_pages, int) or isinstance(self.max_pages, bool) or self.max_pages <= 0:
            raise GitHubConfigurationError("GitHub page limit must be positive")


class GitHubClient:
    """A synchronous client for bounded GitHub REST API requests."""

    def __init__(
        self,
        config: GitHubConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or GitHubConfig()
        if not isinstance(self.config, GitHubConfig):
            raise GitHubConfigurationError("config must be a GitHubConfig")
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "NexCode-AI",
        }
        if self.config.token is not None:
            headers["Authorization"] = f"Bearer {self.config.token}"
        self._client = httpx.Client(
            headers=headers,
            timeout=self.config.timeout,
            transport=transport,
            follow_redirects=False,
        )
        self._closed = False
        self._origin = self._url_origin(self.config.base_url)

    def __enter__(self) -> GitHubClient:
        if self._closed:
            raise GitHubConnectionError("GitHub client is closed")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        if not self._closed:
            self._client.close()
            self._closed = True

    def get(self, path: str, *, params: Mapping[str, Any] | None = None) -> Any:
        """GET one API resource and return its decoded JSON value."""
        self._ensure_open()
        url = self._api_url(path)
        return self._request_json(url, params=params)[0]

    def paginate(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Collect JSON arrays from same-origin pages, subject to ``max_pages``."""
        self._ensure_open()
        next_url = self._api_url(path)
        next_params = params
        results: list[Any] = []

        for page_number in range(1, self.config.max_pages + 1):
            payload, headers = self._request_json(next_url, params=next_params)
            if not isinstance(payload, list):
                raise GitHubResponseError("Paginated GitHub response must be a JSON array")
            results.extend(payload)
            links = self._parse_links(headers.get("link", ""))
            next_link = links.get("next")
            if next_link is None:
                return results
            if page_number == self.config.max_pages:
                raise GitHubResponseError("GitHub pagination page limit exceeded")
            self._validate_pagination_url(next_link)
            next_url = next_link
            next_params = None

        return results

    def _request_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> tuple[Any, httpx.Headers]:
        try:
            with self._client.stream("GET", url, params=params) as response:
                self._raise_for_status(response)
                data = self._read_bounded(response)
                try:
                    payload = json.loads(data)
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as error:
                    raise GitHubResponseError("GitHub returned invalid JSON") from error
                return payload, response.headers
        except httpx.TimeoutException as error:
            raise GitHubTimeoutError("GitHub request timed out") from error
        except httpx.RequestError as error:
            raise GitHubConnectionError("GitHub connection failed") from error

    def _read_bounded(self, response: httpx.Response) -> bytes:
        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > self.config.max_response_bytes:
                    raise GitHubResponseTooLargeError("GitHub response exceeded the configured size limit")
                chunks.append(chunk)
        except GitHubResponseTooLargeError:
            raise
        except httpx.TimeoutException:
            raise
        except httpx.RequestError as error:
            raise GitHubConnectionError("GitHub response could not be read") from error
        return b"".join(chunks)

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        status = response.status_code
        if 200 <= status < 300:
            return
        if status == 401:
            raise GitHubAuthenticationError("GitHub authentication failed")
        if status == 403:
            if (
                response.headers.get("x-ratelimit-remaining") == "0"
                or "retry-after" in response.headers
            ):
                raise GitHubRateLimitError("GitHub rate limit exceeded")
            raise GitHubPermissionError("GitHub denied permission for this request")
        if status == 404:
            raise GitHubNotFoundError("GitHub resource was not found")
        if status == 429:
            raise GitHubRateLimitError("GitHub rate limit exceeded")
        raise GitHubAPIError(f"GitHub API returned HTTP {status}")

    def _api_url(self, path: str) -> str:
        if not isinstance(path, str) or not path or path.startswith("//"):
            raise GitHubConfigurationError("GitHub API path must be a non-empty relative path")
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc or parsed.fragment:
            raise GitHubConfigurationError("GitHub API path must be relative")
        return urljoin(self.config.base_url.rstrip("/") + "/", path.lstrip("/"))

    def _validate_pagination_url(self, url: str) -> None:
        try:
            parsed = urlsplit(url)
            valid = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname is not None
                and parsed.username is None
                and parsed.password is None
                and not parsed.fragment
                and self._url_origin(url) == self._origin
            )
        except ValueError:
            valid = False
        if not valid:
            raise GitHubResponseError("GitHub pagination link is invalid or outside the API origin")

    @staticmethod
    def _url_origin(url: str) -> tuple[str, str, int | None]:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        port = parsed.port
        if port == (443 if scheme == "https" else 80):
            port = None
        return scheme, (parsed.hostname or "").lower(), port

    def _parse_links(self, header: str) -> dict[str, str]:
        links: dict[str, str] = {}
        if not header:
            return links
        entries = self._split_link_header(header)
        for entry in entries:
            match = re.fullmatch(r"\s*<([^<>]+)>\s*((?:;\s*[^;]+)*)\s*", entry)
            if not match:
                raise GitHubResponseError("GitHub pagination link header is malformed")
            url, raw_params = match.groups()
            self._validate_pagination_url(url)
            params: dict[str, str] = {}
            for part in re.findall(r";\s*([^;]+)", raw_params):
                parameter = re.fullmatch(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*(?:\"([^\"]*)\"|([^\s]+))", part)
                if not parameter:
                    raise GitHubResponseError("GitHub pagination link header is malformed")
                key = parameter.group(1).lower()
                if key in params:
                    raise GitHubResponseError("GitHub pagination link header is malformed")
                params[key] = parameter.group(2) if parameter.group(2) is not None else parameter.group(3)
            relation = params.get("rel")
            if relation is None:
                raise GitHubResponseError("GitHub pagination link is missing a relation")
            for rel in relation.split():
                if rel == "next":
                    if "next" in links:
                        raise GitHubResponseError("GitHub pagination link is ambiguous")
                    links[rel] = url
        return links

    @staticmethod
    def _split_link_header(header: str) -> list[str]:
        entries: list[str] = []
        start = 0
        in_url = False
        for index, char in enumerate(header):
            if char == "<":
                if in_url:
                    raise GitHubResponseError("GitHub pagination link header is malformed")
                in_url = True
            elif char == ">":
                if not in_url:
                    raise GitHubResponseError("GitHub pagination link header is malformed")
                in_url = False
            elif char == "," and not in_url:
                entries.append(header[start:index])
                start = index + 1
        if in_url:
            raise GitHubResponseError("GitHub pagination link header is malformed")
        entries.append(header[start:])
        return entries

    def _ensure_open(self) -> None:
        if self._closed:
            raise GitHubConnectionError("GitHub client is closed")
