"""Validated repository metadata and contents operations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast
from urllib.parse import quote, urlsplit

from .client import GitHubClient
from .errors import GitHubConfigurationError, GitHubResponseError


_OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?\Z")
_REPO_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9_-])?\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class RepositoryMetadata:
    """Validated metadata returned by GitHub's repository endpoint."""

    id: int
    full_name: str
    name: str
    owner_login: str
    description: str | None
    private: bool
    default_branch: str
    html_url: str
    api_url: str
    created_at: datetime
    updated_at: datetime
    stars: int
    forks: int
    open_issues: int
    archived: bool


@dataclass(frozen=True)
class RepositoryContent:
    """A file, directory, symlink, or submodule entry from repository contents."""

    name: str
    path: str
    sha: str
    kind: Literal["file", "dir", "symlink", "submodule"]
    size: int
    api_url: str | None = None
    html_url: str | None = None
    download_url: str | None = None

    @property
    def is_file(self) -> bool:
        """Whether this entry is an ordinary downloadable file."""
        return self.kind == "file"

    @property
    def is_directory(self) -> bool:
        """Whether this entry is a directory."""
        return self.kind == "dir"


class GitHubRepository:
    """Repository operations backed by a caller-owned GitHub client."""

    def __init__(self, client: GitHubClient) -> None:
        if not isinstance(client, GitHubClient):
            raise TypeError("client must be a GitHubClient")
        self.client = client

    def get_repository(self, owner: str, repo: str) -> RepositoryMetadata:
        """Fetch and validate repository metadata."""
        data = self.client.get(self._repo_path(owner, repo))
        if not isinstance(data, dict):
            raise GitHubResponseError("GitHub repository response must be an object")
        owner_data = data.get("owner")
        if not isinstance(owner_data, dict):
            raise GitHubResponseError("GitHub repository response has an invalid owner")
        default_branch = self._string(data, "default_branch")
        try:
            default_branch = self._validate_ref(default_branch)
        except GitHubConfigurationError as error:
            raise GitHubResponseError("GitHub repository response has an invalid default branch") from error

        return RepositoryMetadata(
            id=self._integer(data, "id"),
            full_name=self._string(data, "full_name"),
            name=self._string(data, "name"),
            owner_login=self._string(owner_data, "login"),
            description=self._optional_string(data, "description"),
            private=self._boolean(data, "private"),
            default_branch=default_branch,
            html_url=self._url(data, "html_url"),
            api_url=self._url(data, "url"),
            created_at=self._timestamp(data, "created_at"),
            updated_at=self._timestamp(data, "updated_at"),
            stars=self._integer(data, "stargazers_count"),
            forks=self._integer(data, "forks_count"),
            open_issues=self._integer(data, "open_issues_count"),
            archived=self._boolean(data, "archived"),
        )

    def get_repository_contents(
        self,
        owner: str,
        repo: str,
        path: str = "",
        ref: str | None = None,
    ) -> RepositoryContent | list[RepositoryContent]:
        """Fetch the root, a directory listing, or a file without following links."""
        api_path = self._repo_path(owner, repo) + "/contents"
        normalized_path = self._validate_contents_path(path)
        if normalized_path:
            api_path += "/" + "/".join(quote(part, safe="-._~") for part in normalized_path.split("/"))
        params = None
        if ref is not None:
            params = {"ref": self._validate_ref(ref)}
        data = self.client.get(api_path, params=params)
        if isinstance(data, list):
            return [self._content(item) for item in data]
        if isinstance(data, dict):
            return self._content(data)
        raise GitHubResponseError("GitHub contents response must be an object or array")

    def get_repository_languages(self, owner: str, repo: str) -> dict[str, int]:
        """Return language byte counts in deterministic name order."""
        data = self.client.get(self._repo_path(owner, repo) + "/languages")
        if not isinstance(data, dict):
            raise GitHubResponseError("GitHub languages response must be an object")
        result: dict[str, int] = {}
        for name, count in data.items():
            if not isinstance(name, str) or not name or not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise GitHubResponseError("GitHub languages response contains invalid counts")
            result[name] = count
        return dict(sorted(result.items()))

    def get_default_branch(self, owner: str, repo: str) -> str:
        """Return the validated default branch from repository metadata."""
        return self.get_repository(owner, repo).default_branch

    @classmethod
    def _repo_path(cls, owner: str, repo: str) -> str:
        if not isinstance(owner, str) or not _OWNER_RE.fullmatch(owner) or "--" in owner:
            raise GitHubConfigurationError("owner is invalid")
        if not isinstance(repo, str) or not _REPO_RE.fullmatch(repo) or repo in {".", ".."}:
            raise GitHubConfigurationError("repository name is invalid")
        return f"/repos/{quote(owner, safe='-._~')}/{quote(repo, safe='-._~')}"

    @staticmethod
    def _validate_contents_path(path: str) -> str:
        if not isinstance(path, str) or _CONTROL_RE.search(path) or "\\" in path or "?" in path or "#" in path:
            raise GitHubConfigurationError("repository path is invalid")
        if path.startswith("/"):
            raise GitHubConfigurationError("repository path must be relative")
        if path == "":
            return ""
        parts = path.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise GitHubConfigurationError("repository path is invalid")
        return path

    @staticmethod
    def _validate_ref(ref: str) -> str:
        if not isinstance(ref, str) or not ref or _CONTROL_RE.search(ref) or "\\" in ref or "?" in ref or "#" in ref:
            raise GitHubConfigurationError("repository ref is invalid")
        if ref.startswith("/") or ref.endswith("/") or any(part in {"", ".", ".."} for part in ref.split("/")):
            raise GitHubConfigurationError("repository ref is invalid")
        return ref

    @classmethod
    def _content(cls, value: Any) -> RepositoryContent:
        if not isinstance(value, dict):
            raise GitHubResponseError("GitHub contents entry must be an object")
        name = cls._string(value, "name")
        path = cls._string(value, "path")
        sha = cls._string(value, "sha")
        raw_kind = cls._string(value, "type")
        if raw_kind not in {"file", "dir", "symlink", "submodule"}:
            raise GitHubResponseError("GitHub contents entry has an unsupported type")
        # GitHub represents submodules with a submodule_git_url and may label
        # the entry as "file" for compatibility. Keep them non-file entries.
        if "submodule_git_url" in value:
            if not isinstance(value["submodule_git_url"], str):
                raise GitHubResponseError("GitHub contents entry has an invalid submodule URL")
            raw_kind = "submodule"
        size = value.get("size", 0)
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise GitHubResponseError("GitHub contents entry has an invalid size")
        return RepositoryContent(
            name=name,
            path=path,
            sha=sha,
            kind=cast(Literal["file", "dir", "symlink", "submodule"], raw_kind),
            size=size,
            api_url=cls._optional_string(value, "url"),
            html_url=cls._optional_string(value, "html_url"),
            download_url=cls._optional_string(value, "download_url"),
        )

    @staticmethod
    def _string(value: dict[str, Any], key: str) -> str:
        result = value.get(key)
        if not isinstance(result, str) or not result:
            raise GitHubResponseError(f"GitHub response field {key} is invalid")
        return result

    @staticmethod
    def _optional_string(value: dict[str, Any], key: str) -> str | None:
        result = value.get(key)
        if result is not None and not isinstance(result, str):
            raise GitHubResponseError(f"GitHub response field {key} is invalid")
        return result

    @staticmethod
    def _integer(value: dict[str, Any], key: str) -> int:
        result = value.get(key)
        if not isinstance(result, int) or isinstance(result, bool) or result < 0:
            raise GitHubResponseError(f"GitHub response field {key} is invalid")
        return result

    @staticmethod
    def _boolean(value: dict[str, Any], key: str) -> bool:
        result = value.get(key)
        if not isinstance(result, bool):
            raise GitHubResponseError(f"GitHub response field {key} is invalid")
        return result

    @classmethod
    def _url(cls, value: dict[str, Any], key: str) -> str:
        result = cls._string(value, key)
        try:
            parsed = urlsplit(result)
        except ValueError as error:
            raise GitHubResponseError(f"GitHub response field {key} is invalid") from error
        if parsed.scheme not in {"https", "http"} or not parsed.netloc or parsed.username is not None:
            raise GitHubResponseError(f"GitHub response field {key} is invalid")
        return result

    @classmethod
    def _timestamp(cls, value: dict[str, Any], key: str) -> datetime:
        raw = cls._string(value, key)
        try:
            timestamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as error:
            raise GitHubResponseError(f"GitHub response field {key} is invalid") from error
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise GitHubResponseError(f"GitHub response field {key} is invalid")
        return timestamp
