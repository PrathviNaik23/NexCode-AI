"""Validated commit operations using a caller-owned GitHub client."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import quote

from .client import GitHubClient
from .errors import GitHubConfigurationError, GitHubResponseError
from .branches import _validate_branch_name
from .repository import GitHubRepository


_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")


@dataclass(frozen=True)
class CommitPerson:
    """Author or committer information embedded in a Git commit."""

    name: str | None
    email: str | None
    date: datetime | None


@dataclass(frozen=True)
class ChangedFile:
    """Validated metadata for one changed file."""

    filename: str
    status: str
    additions: int
    deletions: int
    changes: int
    patch: str | None = None


@dataclass(frozen=True)
class Commit:
    """Validated GitHub commit metadata."""

    sha: str
    message: str
    author: CommitPerson | None
    committer: CommitPerson | None
    html_url: str
    parent_shas: tuple[str, ...]
    files: tuple[ChangedFile, ...] | None
    additions: int | None
    deletions: int | None
    total_changes: int | None


def _validate_sha(sha: str) -> str:
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        raise GitHubConfigurationError("commit SHA is invalid")
    return sha


def _count(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise GitHubResponseError(f"GitHub commit field {field} is invalid")
    return value


def _person(value: Any, field: str) -> CommitPerson | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise GitHubResponseError(f"GitHub commit field {field} is invalid")
    name = value.get("name")
    email = value.get("email")
    raw_date = value.get("date")
    if name is not None and not isinstance(name, str):
        raise GitHubResponseError(f"GitHub commit field {field} is invalid")
    if email is not None and not isinstance(email, str):
        raise GitHubResponseError(f"GitHub commit field {field} is invalid")
    if raw_date is None:
        timestamp = None
    elif isinstance(raw_date, str):
        try:
            timestamp = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
        except ValueError as error:
            raise GitHubResponseError(f"GitHub commit field {field} has an invalid date") from error
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise GitHubResponseError(f"GitHub commit field {field} has an invalid date")
    else:
        raise GitHubResponseError(f"GitHub commit field {field} has an invalid date")
    return CommitPerson(name=name, email=email, date=timestamp)


def _parse_file(value: Any) -> ChangedFile:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub commit file entry must be an object")
    filename = value.get("filename")
    status = value.get("status")
    patch = value.get("patch")
    if not isinstance(filename, str) or not filename or not isinstance(status, str) or not status:
        raise GitHubResponseError("GitHub commit file entry has invalid metadata")
    if patch is not None and not isinstance(patch, str):
        raise GitHubResponseError("GitHub commit file entry has an invalid patch")
    return ChangedFile(
        filename=filename,
        status=status,
        additions=_count(value.get("additions"), "file additions"),
        deletions=_count(value.get("deletions"), "file deletions"),
        changes=_count(value.get("changes"), "file changes"),
        patch=patch,
    )


def _parse_commit(value: Any) -> Commit:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub commit response must be an object")
    sha = value.get("sha")
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        raise GitHubResponseError("GitHub commit response has an invalid SHA")
    commit_data = value.get("commit")
    if not isinstance(commit_data, dict):
        raise GitHubResponseError("GitHub commit response has invalid commit metadata")
    message = commit_data.get("message")
    html_url = value.get("html_url")
    if not isinstance(message, str) or not isinstance(html_url, str) or not html_url:
        raise GitHubResponseError("GitHub commit response has invalid metadata")

    parent_data = value.get("parents")
    if not isinstance(parent_data, list):
        raise GitHubResponseError("GitHub commit response has invalid parents")
    parents: list[str] = []
    for parent in parent_data:
        if not isinstance(parent, dict) or not isinstance(parent.get("sha"), str) or not _SHA_RE.fullmatch(parent["sha"]):
            raise GitHubResponseError("GitHub commit response has an invalid parent")
        parents.append(parent["sha"])

    files_value = value.get("files")
    if files_value is None:
        files = None
    elif isinstance(files_value, list):
        files = tuple(sorted((_parse_file(item) for item in files_value), key=lambda item: item.filename))
    else:
        raise GitHubResponseError("GitHub commit response has invalid files")

    stats = value.get("stats")
    if stats is None:
        additions = deletions = total_changes = None
    elif isinstance(stats, dict):
        additions = _count(stats.get("additions"), "additions")
        deletions = _count(stats.get("deletions"), "deletions")
        total_changes = _count(stats.get("total"), "total changes")
    else:
        raise GitHubResponseError("GitHub commit response has invalid statistics")

    return Commit(
        sha=sha,
        message=message,
        author=_person(commit_data.get("author"), "author"),
        committer=_person(commit_data.get("committer"), "committer"),
        html_url=html_url,
        parent_shas=tuple(parents),
        files=files,
        additions=additions,
        deletions=deletions,
        total_changes=total_changes,
    )


def list_commits(
    client: GitHubClient,
    owner: str,
    repo: str,
    branch: str | None = None,
    per_page: int = 100,
) -> list[Commit]:
    """List commits on a branch, using the client's bounded pagination."""
    if not isinstance(client, GitHubClient):
        raise GitHubConfigurationError("client must be a GitHubClient")
    if not isinstance(per_page, int) or isinstance(per_page, bool) or not 1 <= per_page <= 100:
        raise GitHubConfigurationError("per_page must be between 1 and 100")
    path = GitHubRepository._repo_path(owner, repo) + "/commits"
    params: dict[str, Any] = {"per_page": per_page}
    if branch is not None:
        params["sha"] = _validate_branch_name(branch)
    data = client.paginate(path, params=params)
    return [_parse_commit(item) for item in data]


def get_commit(client: GitHubClient, owner: str, repo: str, commit_sha: str) -> Commit:
    """Fetch one commit by a 40 or 64 character hexadecimal SHA."""
    if not isinstance(client, GitHubClient):
        raise GitHubConfigurationError("client must be a GitHubClient")
    sha = _validate_sha(commit_sha)
    path = GitHubRepository._repo_path(owner, repo) + f"/commits/{quote(sha, safe='') }"
    return _parse_commit(client.get(path))
