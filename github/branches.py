"""Validated branch operations using a caller-owned GitHub client."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote

from .client import GitHubClient
from .errors import GitHubConfigurationError, GitHubResponseError
from .repository import GitHubRepository


_FORBIDDEN_REF_CHARS = re.compile(r"[\x00-\x20\x7f~^:?*\\\[]")


@dataclass(frozen=True)
class BranchCommit:
    """Commit pointer attached to a GitHub branch."""

    sha: str
    url: str


@dataclass(frozen=True)
class Branch:
    """Validated GitHub branch metadata."""

    name: str
    protected: bool
    commit: BranchCommit


def _validate_branch_name(branch: str) -> str:
    """Validate a branch name using Git ref-format restrictions."""
    if not isinstance(branch, str) or not branch or branch == "@":
        raise GitHubConfigurationError("branch name is invalid")
    if (
        branch.startswith("/")
        or branch.endswith(("/", "."))
        or "//" in branch
        or ".." in branch
        or "@{" in branch
        or _FORBIDDEN_REF_CHARS.search(branch)
    ):
        raise GitHubConfigurationError("branch name is invalid")
    if any(part.startswith(".") or part.lower().endswith(".lock") for part in branch.split("/")):
        raise GitHubConfigurationError("branch name is invalid")
    return branch


def _branch_path(owner: str, repo: str, branch: str) -> str:
    base = GitHubRepository._repo_path(owner, repo)
    valid_branch = _validate_branch_name(branch)
    return f"{base}/branches/{quote(valid_branch, safe='-._~') }"


def _parse_branch(value: object) -> Branch:
    if not isinstance(value, dict):
        raise GitHubResponseError("GitHub branch response must be an object")
    name = value.get("name")
    protected = value.get("protected")
    commit_data = value.get("commit")
    if not isinstance(name, str) or not name:
        raise GitHubResponseError("GitHub branch response has an invalid name")
    try:
        _validate_branch_name(name)
    except GitHubConfigurationError as error:
        raise GitHubResponseError("GitHub branch response has an invalid name") from error
    if not isinstance(protected, bool):
        raise GitHubResponseError("GitHub branch response has an invalid protection status")
    if not isinstance(commit_data, dict):
        raise GitHubResponseError("GitHub branch response has an invalid commit")
    sha = commit_data.get("sha")
    url = commit_data.get("url")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", sha):
        raise GitHubResponseError("GitHub branch response has an invalid commit SHA")
    if not isinstance(url, str) or not url:
        raise GitHubResponseError("GitHub branch response has an invalid commit URL")
    return Branch(name=name, protected=protected, commit=BranchCommit(sha=sha, url=url))


def list_branches(
    client: GitHubClient,
    owner: str,
    repo: str,
    per_page: int = 100,
) -> list[Branch]:
    """List branches using bounded GitHub pagination."""
    if not isinstance(client, GitHubClient):
        raise GitHubConfigurationError("client must be a GitHubClient")
    if not isinstance(per_page, int) or isinstance(per_page, bool) or not 1 <= per_page <= 100:
        raise GitHubConfigurationError("per_page must be between 1 and 100")
    path = GitHubRepository._repo_path(owner, repo) + "/branches"
    data = client.paginate(path, params={"per_page": per_page})
    return [_parse_branch(item) for item in data]


def get_branch(client: GitHubClient, owner: str, repo: str, branch: str) -> Branch:
    """Fetch one branch by its full Git branch name."""
    if not isinstance(client, GitHubClient):
        raise GitHubConfigurationError("client must be a GitHubClient")
    data = client.get(_branch_path(owner, repo, branch))
    return _parse_branch(data)
