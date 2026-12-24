"""Mocked tests for GitHub branch operations."""

import httpx
import pytest

from github import Branch, GitHubClient, GitHubConfig, get_branch, list_branches
from github.errors import GitHubConfigurationError, GitHubNotFoundError, GitHubRateLimitError, GitHubResponseError


SHA = "a" * 40


def branch_data(name="main", protected=False):
    return {
        "name": name,
        "protected": protected,
        "commit": {"sha": SHA, "url": "https://api.github.com/repos/o/r/commits/" + SHA},
    }


def make_client(handler, *, max_pages=10, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    return GitHubClient(
        GitHubConfig(max_pages=max_pages),
        transport=httpx.MockTransport(handler),
    )


def test_valid_protected_and_unprotected_branches(monkeypatch):
    client = make_client(lambda request: httpx.Response(200, json=branch_data(protected=True)), monkeypatch=monkeypatch)
    with client:
        branch = get_branch(client, "octo", "repo", "main")
    assert isinstance(branch, Branch)
    assert branch.name == "main"
    assert branch.protected is True
    assert branch.commit.sha == SHA

    client = make_client(lambda request: httpx.Response(200, json=branch_data()), monkeypatch=monkeypatch)
    with client:
        assert get_branch(client, "octo", "repo", "main").protected is False


def test_branch_names_with_valid_special_characters_are_encoded(monkeypatch):
    requests = []
    client = make_client(lambda request: (requests.append(request) or httpx.Response(200, json=branch_data("feature/ui#42"))), monkeypatch=monkeypatch)
    with client:
        result = get_branch(client, "octo", "repo", "feature/ui#42")
    assert result.name == "feature/ui#42"
    assert str(requests[0].url).endswith("/branches/feature%2Fui%2342")


def test_list_branches_handles_empty_response(monkeypatch):
    client = make_client(lambda request: httpx.Response(200, json=[]), monkeypatch=monkeypatch)
    with client:
        assert list_branches(client, "octo", "repo") == []


@pytest.mark.parametrize("payload", [{}, ["bad"], {"name": "main"}, {"name": "bad name", "protected": False, "commit": {"sha": SHA, "url": "x"}}, {**branch_data(), "protected": 1}, {**branch_data(), "commit": {"sha": "bad", "url": "x"}}])
def test_malformed_branch_responses_are_rejected(monkeypatch, payload):
    client = make_client(lambda request: httpx.Response(200, json=payload), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseError):
        get_branch(client, "octo", "repo", "main")


@pytest.mark.parametrize("owner,repo", [("../x", "repo"), ("octo", "../repo")])
def test_invalid_owner_and_repository_are_rejected(monkeypatch, owner, repo):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubConfigurationError):
        list_branches(client, owner, repo)


@pytest.mark.parametrize("branch", ["", "../main", "main//next", "main.lock", "bad name", "bad?name"])
def test_invalid_branch_names_are_rejected(monkeypatch, branch):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubConfigurationError):
        get_branch(client, "octo", "repo", branch)


def test_branch_pagination_is_bounded_and_parsed(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=[branch_data("release/v1")])
        return httpx.Response(
            200,
            json=[branch_data("main")],
            headers={"Link": '<https://api.github.com/repos/octo/repo/branches?per_page=1&page=2>; rel="next"'},
        )

    client = make_client(handler, max_pages=2, monkeypatch=monkeypatch)
    with client:
        branches = list_branches(client, "octo", "repo", per_page=1)
    assert [branch.name for branch in branches] == ["main", "release/v1"]
    assert len(requests) == 2


def test_branch_pagination_limit_is_enforced(monkeypatch):
    client = make_client(
        lambda request: httpx.Response(
            200,
            json=[branch_data()],
            headers={"Link": '<https://api.github.com/repos/octo/repo/branches?page=2>; rel="next"'},
        ),
        max_pages=1,
        monkeypatch=monkeypatch,
    )
    with client, pytest.raises(GitHubResponseError, match="page limit"):
        list_branches(client, "octo", "repo")


def test_api_and_rate_limit_errors_propagate(monkeypatch):
    client = make_client(lambda request: httpx.Response(404), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubNotFoundError):
        get_branch(client, "octo", "repo", "main")
    client = make_client(lambda request: httpx.Response(403, headers={"X-RateLimit-Remaining": "0"}), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubRateLimitError):
        list_branches(client, "octo", "repo")


def test_branch_operation_never_fetches_response_commit_url(monkeypatch):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=branch_data())

    client = make_client(handler, monkeypatch=monkeypatch)
    with client:
        get_branch(client, "octo", "repo", "main")
    assert calls == ["https://api.github.com/repos/octo/repo/branches/main"]
    assert all("secret" not in call for call in calls)
