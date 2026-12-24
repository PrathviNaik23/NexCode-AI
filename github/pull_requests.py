"""Validated GitHub pull request operations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .client import GitHubClient
from .errors import GitHubConfigurationError, GitHubResponseError
from .repository import GitHubRepository


_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")
_PR_STATES = frozenset({"open", "closed", "all"})


@dataclass(frozen=True)
class PullRequest:
    """Validated GitHub pull request metadata."""

    number: int
    title: str
    body: str | None
    state: str
    draft: bool
    author_login: str | None
    head_branch: str
    head_sha: str
    base_branch: str
    base_sha: str
    html_url: str
    created_at: datetime
    updated_at: datetime
    merged_at: datetime | None
    additions: int | None
    deletions: int | None
    changed_files: int | None
    commits: int | None
    review_comments: int | None


@dataclass(frozen=True)
class PullRequestFile:
    """Validated changed-file information from a pull request."""

    filename: str
    previous_filename: str | None
    status: str
    additions: int
    deletions: int
    changes: int
    patch: str | None
    blob_url: str | None
    raw_url: str | None


@dataclass(frozen=True)
class PullRequestCommit:
    """Commit summary returned by a pull request commit listing."""

    sha: str
    message: str
    author: str | None
    committer: str | None
    timestamp: datetime | None


@dataclass(frozen=True)
class PullRequestReview:
    """Review submitted for a pull request."""

    review_id: int
    reviewer_login: str | None
    state: str
    body: str | None
    submitted_at: datetime | None
    commit_sha: str | None


@dataclass(frozen=True)
class PullRequestComment:
    """Inline review comment attached to a pull request."""

    comment_id: int
    author_login: str | None
    body: str
    path: str | None
    line: int | None
    original_line: int | None
    created_at: datetime
    updated_at: datetime


def _number(value: Any, field: str, *, allow_none: bool = False) -> int | None:
    if allow_none and value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise GitHubResponseError(f"GitHub pull request field {field} is invalid")
    return value


def _positive_input(value: int, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise GitHubConfigurationError(f"{label} must be a positive integer")
    return value


def _string(value: dict[str, Any], key: str, *, allow_none: bool = False) -> str | None:
    item = value.get(key)
    if allow_none and item is None:
        return None
    if not isinstance(item, str):
        raise GitHubResponseError(f"GitHub pull request field {key} is invalid")
    return item


def _timestamp(value: dict[str, Any], key: str, *, allow_none: bool = False) -> datetime | None:
    raw = value.get(key)
    if allow_none and raw is None:
        return None
    if not isinstance(raw, str):
        raise GitHubResponseError(f"GitHub pull request field {key} is invalid")
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as error:
        raise GitHubResponseError(f"GitHub pull request field {key} is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise GitHubResponseError(f"GitHub pull request field {key} is invalid")
    return parsed


def _login(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise GitHubResponseError(f"GitHub pull request field {field} is invalid")
    login = value.get("login")
    if login is not None and (not isinstance(login, str) or not login):
        raise GitHubResponseError(f"GitHub pull request field {field} is invalid")
    return login


def _parse_pull_request(value: Any) -> PullRequest:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub pull request response must be an object")
    number = _number(value.get("number"), "number")
    if number is None or number == 0:
        raise GitHubResponseError("GitHub pull request number is invalid")
    title = _string(value, "title")
    state = _string(value, "state")
    if not title or state not in {"open", "closed"}:
        raise GitHubResponseError("GitHub pull request state or title is invalid")
    draft = value.get("draft")
    if not isinstance(draft, bool):
        raise GitHubResponseError("GitHub pull request draft status is invalid")
    head = value.get("head")
    base = value.get("base")
    if not isinstance(head, dict) or not isinstance(base, dict):
        raise GitHubResponseError("GitHub pull request branches are invalid")
    head_branch = _string(head, "ref")
    base_branch = _string(base, "ref")
    head_sha = head.get("sha")
    base_sha = base.get("sha")
    if (
        not head_branch
        or not base_branch
        or not isinstance(head_sha, str)
        or not _SHA_RE.fullmatch(head_sha)
        or not isinstance(base_sha, str)
        or not _SHA_RE.fullmatch(base_sha)
    ):
        raise GitHubResponseError("GitHub pull request branch data is invalid")
    html_url = _string(value, "html_url")
    if not html_url:
        raise GitHubResponseError("GitHub pull request URL is invalid")
    body = _string(value, "body", allow_none=True)

    return PullRequest(
        number=number,
        title=title,
        body=body,
        state=state,
        draft=draft,
        author_login=_login(value.get("user"), "user"),
        head_branch=head_branch,
        head_sha=head_sha,
        base_branch=base_branch,
        base_sha=base_sha,
        html_url=html_url,
        created_at=_timestamp(value, "created_at"),  # type: ignore[arg-type]
        updated_at=_timestamp(value, "updated_at"),  # type: ignore[arg-type]
        merged_at=_timestamp(value, "merged_at", allow_none=True),
        additions=_number(value.get("additions"), "additions", allow_none=True),
        deletions=_number(value.get("deletions"), "deletions", allow_none=True),
        changed_files=_number(value.get("changed_files"), "changed_files", allow_none=True),
        commits=_number(value.get("commits"), "commits", allow_none=True),
        review_comments=_number(value.get("review_comments"), "review_comments", allow_none=True),
    )


def _parse_file(value: Any) -> PullRequestFile:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub pull request file must be an object")
    filename = _string(value, "filename")
    status = _string(value, "status")
    previous = _string(value, "previous_filename", allow_none=True)
    patch = _string(value, "patch", allow_none=True)
    blob_url = _string(value, "blob_url", allow_none=True)
    raw_url = _string(value, "raw_url", allow_none=True)
    if not filename or not status:
        raise GitHubResponseError("GitHub pull request file metadata is invalid")
    return PullRequestFile(
        filename=filename,
        previous_filename=previous,
        status=status,
        additions=_number(value.get("additions"), "file additions"),  # type: ignore[arg-type]
        deletions=_number(value.get("deletions"), "file deletions"),  # type: ignore[arg-type]
        changes=_number(value.get("changes"), "file changes"),  # type: ignore[arg-type]
        patch=patch,
        blob_url=blob_url,
        raw_url=raw_url,
    )


def _parse_commit(value: Any) -> PullRequestCommit:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub pull request commit must be an object")
    sha = value.get("sha")
    commit = value.get("commit")
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha) or not isinstance(commit, dict):
        raise GitHubResponseError("GitHub pull request commit metadata is invalid")
    message = commit.get("message")
    if not isinstance(message, str):
        raise GitHubResponseError("GitHub pull request commit message is invalid")
    author_data = commit.get("author")
    committer_data = commit.get("committer")
    if author_data is not None and not isinstance(author_data, dict):
        raise GitHubResponseError("GitHub pull request commit author is invalid")
    if committer_data is not None and not isinstance(committer_data, dict):
        raise GitHubResponseError("GitHub pull request commit committer is invalid")
    author = _string(author_data, "name", allow_none=True) if isinstance(author_data, dict) else None
    committer = _string(committer_data, "name", allow_none=True) if isinstance(committer_data, dict) else None
    timestamp = _timestamp(author_data, "date", allow_none=True) if isinstance(author_data, dict) else None
    if timestamp is None and isinstance(committer_data, dict):
        timestamp = _timestamp(committer_data, "date", allow_none=True)
    return PullRequestCommit(sha, message, author, committer, timestamp)


def _parse_review(value: Any) -> PullRequestReview:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub pull request review must be an object")
    review_id = _number(value.get("id"), "review id")
    state = _string(value, "state")
    if review_id is None or review_id == 0 or not state:
        raise GitHubResponseError("GitHub pull request review metadata is invalid")
    commit_sha = value.get("commit_id")
    if commit_sha is not None and (not isinstance(commit_sha, str) or not _SHA_RE.fullmatch(commit_sha)):
        raise GitHubResponseError("GitHub pull request review commit SHA is invalid")
    return PullRequestReview(
        review_id=review_id,
        reviewer_login=_login(value.get("user"), "review user"),
        state=state,
        body=_string(value, "body", allow_none=True),
        submitted_at=_timestamp(value, "submitted_at", allow_none=True),
        commit_sha=commit_sha,
    )


def _parse_comment(value: Any) -> PullRequestComment:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub pull request comment must be an object")
    comment_id = _number(value.get("id"), "comment id")
    body = _string(value, "body")
    path = _string(value, "path", allow_none=True)
    line = _number(value.get("line"), "comment line", allow_none=True)
    original_line = _number(value.get("original_line"), "original comment line", allow_none=True)
    if line == 0 or original_line == 0:
        raise GitHubResponseError("GitHub pull request comment line is invalid")
    if comment_id is None or comment_id == 0 or not body:
        raise GitHubResponseError("GitHub pull request comment metadata is invalid")
    return PullRequestComment(
        comment_id=comment_id,
        author_login=_login(value.get("user"), "comment user"),
        body=body,
        path=path,
        line=line,
        original_line=original_line,
        created_at=_timestamp(value, "created_at"),  # type: ignore[arg-type]
        updated_at=_timestamp(value, "updated_at"),  # type: ignore[arg-type]
    )


def _validate_page_size(per_page: int) -> int:
    if not isinstance(per_page, int) or isinstance(per_page, bool) or not 1 <= per_page <= 100:
        raise GitHubConfigurationError("per_page must be between 1 and 100")
    return per_page


def _list(
    client: GitHubClient,
    owner: str,
    repo: str,
    number: int,
    suffix: str,
    parser,
    per_page: int,
) -> list[Any]:
    if not isinstance(client, GitHubClient):
        raise GitHubConfigurationError("client must be a GitHubClient")
    number = _positive_input(number, "pull request number")
    per_page = _validate_page_size(per_page)
    path = GitHubRepository._repo_path(owner, repo) + f"/pulls/{number}/{suffix}"
    return [parser(item) for item in client.paginate(path, params={"per_page": per_page})]


def list_pull_requests(
    client: GitHubClient,
    owner: str,
    repo: str,
    state: str = "open",
    per_page: int = 100,
) -> list[PullRequest]:
    """List open, closed, or all pull requests with bounded pagination."""
    if not isinstance(client, GitHubClient):
        raise GitHubConfigurationError("client must be a GitHubClient")
    if not isinstance(state, str) or state not in _PR_STATES:
        raise GitHubConfigurationError("pull request state must be open, closed, or all")
    per_page = _validate_page_size(per_page)
    path = GitHubRepository._repo_path(owner, repo) + "/pulls"
    return [_parse_pull_request(item) for item in client.paginate(path, params={"state": state, "per_page": per_page})]


def get_pull_request(client: GitHubClient, owner: str, repo: str, number: int) -> PullRequest:
    """Fetch one pull request by its positive number."""
    if not isinstance(client, GitHubClient):
        raise GitHubConfigurationError("client must be a GitHubClient")
    number = _positive_input(number, "pull request number")
    path = GitHubRepository._repo_path(owner, repo) + f"/pulls/{number}"
    return _parse_pull_request(client.get(path))


def list_pull_request_files(client: GitHubClient, owner: str, repo: str, number: int, per_page: int = 100) -> list[PullRequestFile]:
    """List changed files for a pull request."""
    return _list(client, owner, repo, number, "files", _parse_file, per_page)


def list_pull_request_commits(client: GitHubClient, owner: str, repo: str, number: int, per_page: int = 100) -> list[PullRequestCommit]:
    """List commits included in a pull request."""
    return _list(client, owner, repo, number, "commits", _parse_commit, per_page)


def list_pull_request_reviews(client: GitHubClient, owner: str, repo: str, number: int, per_page: int = 100) -> list[PullRequestReview]:
    """List submitted reviews for a pull request."""
    return _list(client, owner, repo, number, "reviews", _parse_review, per_page)


def list_pull_request_comments(client: GitHubClient, owner: str, repo: str, number: int, per_page: int = 100) -> list[PullRequestComment]:
    """List inline review comments for a pull request."""
    return _list(client, owner, repo, number, "comments", _parse_comment, per_page)
