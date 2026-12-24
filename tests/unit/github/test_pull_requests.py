"""Mocked HTTPX tests for GitHub pull request operations."""

import httpx
import pytest

from github import (
    GitHubClient,
    GitHubConfig,
    get_pull_request,
    list_pull_request_comments,
    list_pull_request_commits,
    list_pull_request_files,
    list_pull_request_reviews,
    list_pull_requests,
)
from github.errors import (
    GitHubConfigurationError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    GitHubResponseError,
    GitHubResponseTooLargeError,
)


SHA = "a" * 40


def pull_request_data(**updates):
    data = {
        "number": 7,
        "title": "Improve safety",
        "body": "A description",
        "state": "open",
        "draft": False,
        "user": {"login": "octocat"},
        "head": {"ref": "feature/safety", "sha": SHA},
        "base": {"ref": "main", "sha": "b" * 40},
        "html_url": "https://github.com/octo/repo/pull/7",
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-02T00:00:00Z",
        "merged_at": None,
        "additions": 4,
        "deletions": 1,
        "changed_files": 2,
        "commits": 3,
        "review_comments": 1,
    }
    data.update(updates)
    return data


def make_client(handler, *, max_pages=10, max_response_bytes=2 * 1024 * 1024, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    return GitHubClient(
        GitHubConfig(max_pages=max_pages, max_response_bytes=max_response_bytes),
        transport=httpx.MockTransport(handler),
    )


def test_pull_request_metadata_open_closed_draft_and_nullable_fields(monkeypatch):
    payloads = [
        pull_request_data(),
        pull_request_data(state="closed", draft=True, body=None, user=None, merged_at="2024-01-03T00:00:00Z"),
    ]
    client = make_client(lambda request: httpx.Response(200, json=payloads.pop(0)), monkeypatch=monkeypatch)
    with client:
        opened = get_pull_request(client, "octo", "repo", 7)
        closed = get_pull_request(client, "octo", "repo", 7)
    assert opened.state == "open" and opened.draft is False
    assert opened.author_login == "octocat"
    assert opened.head_branch == "feature/safety"
    assert opened.head_sha == SHA and opened.base_sha == "b" * 40
    assert opened.additions == 4 and opened.review_comments == 1
    assert closed.state == "closed" and closed.draft is True
    assert closed.body is None and closed.author_login is None
    assert closed.merged_at.isoformat() == "2024-01-03T00:00:00+00:00"


@pytest.mark.parametrize("state", ["open", "closed", "all"])
def test_list_pull_requests_accepts_supported_states(monkeypatch, state):
    requests = []
    client = make_client(lambda request: (requests.append(request) or httpx.Response(200, json=[pull_request_data()])), monkeypatch=monkeypatch)
    with client:
        result = list_pull_requests(client, "octo", "repo", state=state, per_page=30)
    assert len(result) == 1
    assert requests[0].url.params["state"] == state
    assert requests[0].url.params["per_page"] == "30"


@pytest.mark.parametrize("payload", [
    [],
    {**pull_request_data(), "number": True},
    {**pull_request_data(), "title": 7},
    {**pull_request_data(), "draft": "false"},
    {**pull_request_data(), "head": []},
    {**pull_request_data(), "head": {"ref": "main", "sha": "bad"}},
    {**pull_request_data(), "created_at": "invalid"},
    {**pull_request_data(), "additions": False},
])
def test_malformed_pull_request_response_is_rejected(monkeypatch, payload):
    client = make_client(lambda request: httpx.Response(200, json=payload), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseError):
        get_pull_request(client, "octo", "repo", 7)


@pytest.mark.parametrize("number", [0, -1, True, "7"])
def test_invalid_pull_request_number_is_rejected(monkeypatch, number):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubConfigurationError):
        get_pull_request(client, "octo", "repo", number)


@pytest.mark.parametrize("state", ["merged", "pending", "", None, []])
def test_invalid_pull_request_state_is_rejected(monkeypatch, state):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubConfigurationError):
        list_pull_requests(client, "octo", "repo", state=state)


@pytest.mark.parametrize("owner,repo", [("../bad", "repo"), ("octo", "../repo")])
def test_invalid_owner_or_repository_is_rejected(monkeypatch, owner, repo):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubConfigurationError):
        list_pull_requests(client, owner, repo)


@pytest.mark.parametrize("per_page", [0, 101, True, "20"])
def test_invalid_page_size_is_rejected(monkeypatch, per_page):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubConfigurationError):
        list_pull_requests(client, "octo", "repo", per_page=per_page)


def test_pull_request_files_cover_renames_deletes_and_missing_patch(monkeypatch):
    payload = [
        {"filename": "new.py", "previous_filename": "old.py", "status": "renamed", "additions": 1, "deletions": 0, "changes": 1, "blob_url": "https://evil.example/blob", "raw_url": "https://evil.example/raw"},
        {"filename": "gone.py", "previous_filename": None, "status": "removed", "additions": 0, "deletions": 3, "changes": 3},
    ]
    calls = []
    client = make_client(lambda request: (calls.append(str(request.url)) or httpx.Response(200, json=payload)), monkeypatch=monkeypatch)
    with client:
        files = list_pull_request_files(client, "octo", "repo", 7)
    assert files[0].previous_filename == "old.py"
    assert files[0].patch is None
    assert files[1].status == "removed"
    assert files[1].raw_url is None
    assert calls == ["https://api.github.com/repos/octo/repo/pulls/7/files?per_page=100"]


def test_pull_request_commit_listing_handles_missing_author(monkeypatch):
    payload = [{
        "sha": SHA,
        "commit": {"message": "Commit message", "author": None, "committer": {"name": "Committer", "date": "2024-01-01T00:00:00Z"}},
    }]
    client = make_client(lambda request: httpx.Response(200, json=payload), monkeypatch=monkeypatch)
    with client:
        commits = list_pull_request_commits(client, "octo", "repo", 7)
    assert commits[0].author is None
    assert commits[0].committer == "Committer"
    assert commits[0].timestamp is not None


def test_pull_request_reviews_allow_missing_reviewer(monkeypatch):
    payload = [{"id": 8, "user": None, "state": "COMMENTED", "body": None, "submitted_at": None, "commit_id": None}]
    client = make_client(lambda request: httpx.Response(200, json=payload), monkeypatch=monkeypatch)
    with client:
        reviews = list_pull_request_reviews(client, "octo", "repo", 7)
    assert reviews[0].reviewer_login is None
    assert reviews[0].body is None
    assert reviews[0].submitted_at is None


def test_pull_request_comments_allow_missing_line_numbers_and_reviewer(monkeypatch):
    payload = [{
        "id": 9,
        "user": None,
        "body": "Comment",
        "path": "src/app.py",
        "line": None,
        "original_line": None,
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-02T00:00:00Z",
    }]
    client = make_client(lambda request: httpx.Response(200, json=payload), monkeypatch=monkeypatch)
    with client:
        comments = list_pull_request_comments(client, "octo", "repo", 7)
    assert comments[0].author_login is None
    assert comments[0].line is None and comments[0].original_line is None


@pytest.mark.parametrize("operation,payload", [
    (list_pull_request_files, [{"filename": "x", "status": "added", "additions": -1, "deletions": 0, "changes": 1}]),
    (list_pull_request_commits, [{"sha": "bad", "commit": {"message": "x"}}]),
    (list_pull_request_reviews, [{"id": True, "state": "APPROVED"}]),
    (list_pull_request_comments, [{"id": 1, "body": "x", "line": False}]),
])
def test_malformed_collection_items_are_rejected(monkeypatch, operation, payload):
    client = make_client(lambda request: httpx.Response(200, json=payload), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseError):
        operation(client, "octo", "repo", 7)


def test_pull_request_pagination_and_limit(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200,
            json=[pull_request_data()],
            headers={"Link": '<https://api.github.com/repos/octo/repo/pulls?state=open&page=2>; rel="next"'},
        )

    client = make_client(handler, max_pages=1, monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseError, match="page limit"):
        list_pull_requests(client, "octo", "repo")
    assert len(calls) == 1


def test_api_errors_and_response_size_limit_propagate(monkeypatch):
    client = make_client(lambda request: httpx.Response(404, text="private body"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubNotFoundError) as missing:
        get_pull_request(client, "octo", "repo", 7)
    assert "private body" not in str(missing.value)

    client = make_client(lambda request: httpx.Response(403, headers={"X-RateLimit-Remaining": "0"}), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubRateLimitError):
        get_pull_request(client, "octo", "repo", 7)

    client = make_client(lambda request: httpx.Response(200, json=pull_request_data()), max_response_bytes=12, monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseTooLargeError):
        get_pull_request(client, "octo", "repo", 7)


def test_operations_preserve_caller_owned_client_and_do_not_fetch_response_urls(monkeypatch):
    calls = []
    client = make_client(
        lambda request: (calls.append(str(request.url)) or httpx.Response(200, json=pull_request_data(html_url="https://evil.example/pr"))),
        monkeypatch=monkeypatch,
    )
    underlying = client._client
    result = get_pull_request(client, "octo", "repo", 7)
    assert result.html_url == "https://evil.example/pr"
    assert not underlying.is_closed
    assert calls == ["https://api.github.com/repos/octo/repo/pulls/7"]
    client.close()
