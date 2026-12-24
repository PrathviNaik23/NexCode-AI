"""Mocked tests for GitHub commit operations."""

import httpx
import pytest

from github import GitHubClient, GitHubConfig, get_commit, list_commits
from github.errors import GitHubConfigurationError, GitHubNotFoundError, GitHubRateLimitError, GitHubResponseError


SHA = "a" * 40
PARENT = "b" * 40


def commit_data(**updates):
    payload = {
        "sha": SHA,
        "commit": {
            "message": "Update source",
            "author": {"name": "Author", "email": "author@example.test", "date": "2024-01-02T03:04:05Z"},
            "committer": {"name": "Committer", "email": "committer@example.test", "date": "2024-01-03T03:04:05Z"},
        },
        "html_url": "https://github.com/octo/repo/commit/" + SHA,
        "parents": [{"sha": PARENT}, {"sha": "c" * 40}],
        "files": [
            {"filename": "z.py", "status": "modified", "additions": 2, "deletions": 1, "changes": 3},
            {"filename": "a.py", "status": "added", "additions": 4, "deletions": 0, "changes": 4, "patch": "+added"},
        ],
        "stats": {"additions": 6, "deletions": 1, "total": 7},
    }
    payload.update(updates)
    return payload


def make_client(handler, *, max_pages=10, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    return GitHubClient(
        GitHubConfig(max_pages=max_pages),
        transport=httpx.MockTransport(handler),
    )


def test_valid_commit_metadata_and_changed_files(monkeypatch):
    client = make_client(lambda request: httpx.Response(200, json=commit_data()), monkeypatch=monkeypatch)
    with client:
        result = get_commit(client, "octo", "repo", SHA)
    assert result.sha == SHA
    assert result.message == "Update source"
    assert result.author.name == "Author"
    assert result.author.email == "author@example.test"
    assert result.author.date.isoformat() == "2024-01-02T03:04:05+00:00"
    assert result.committer.name == "Committer"
    assert result.parent_shas == (PARENT, "c" * 40)
    assert [file.filename for file in result.files] == ["a.py", "z.py"]
    assert result.files[0].patch == "+added"
    assert result.files[1].patch is None
    assert (result.additions, result.deletions, result.total_changes) == (6, 1, 7)


def test_commit_can_have_missing_author_committer_and_files(monkeypatch):
    data = commit_data(
        commit={"message": "Root commit", "author": None, "committer": None},
        parents=[],
    )
    data.pop("files")
    data.pop("stats")
    client = make_client(lambda request: httpx.Response(200, json=data), monkeypatch=monkeypatch)
    with client:
        result = get_commit(client, "octo", "repo", SHA)
    assert result.author is None
    assert result.committer is None
    assert result.parent_shas == ()
    assert result.files is None
    assert result.additions is None


@pytest.mark.parametrize("sha", ["", "../bad", "a" * 39, "g" * 40, "a" * 41, "a" * 40 + "?x=1"])
def test_invalid_sha_is_rejected_before_request(monkeypatch, sha):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubConfigurationError):
        get_commit(client, "octo", "repo", sha)


@pytest.mark.parametrize("stats", [
    {"additions": -1, "deletions": 0, "total": 1},
    {"additions": True, "deletions": 0, "total": 1},
    {"additions": 0, "deletions": 0, "total": False},
])
def test_invalid_commit_statistics_are_rejected(monkeypatch, stats):
    client = make_client(lambda request: httpx.Response(200, json=commit_data(stats=stats)), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseError):
        get_commit(client, "octo", "repo", SHA)


@pytest.mark.parametrize("file_data", [
    {"filename": "x", "status": "modified", "additions": -1, "deletions": 0, "changes": 1},
    {"filename": "x", "status": "modified", "additions": True, "deletions": 0, "changes": 1},
    {"filename": "x", "status": "modified", "additions": 1, "deletions": 0, "changes": 1, "patch": 3},
])
def test_invalid_changed_file_metadata_is_rejected(monkeypatch, file_data):
    client = make_client(lambda request: httpx.Response(200, json=commit_data(files=[file_data])), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseError):
        get_commit(client, "octo", "repo", SHA)


@pytest.mark.parametrize("updates", [
    {"sha": "not-a-sha"},
    {"commit": []},
    {"parents": {}},
    {"parents": [{"sha": "bad"}]},
    {"files": "not-an-array"},
    {"stats": []},
    {"html_url": None},
])
def test_malformed_commit_responses_are_rejected(monkeypatch, updates):
    client = make_client(lambda request: httpx.Response(200, json=commit_data(**updates)), monkeypatch=monkeypatch)
    with client, pytest.raises(GitHubResponseError):
        get_commit(client, "octo", "repo", SHA)


def test_list_commits_supports_branch_and_pagination(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=[commit_data(sha="d" * 40)])
        return httpx.Response(
            200,
            json=[commit_data()],
            headers={"Link": '<https://api.github.com/repos/octo/repo/commits?per_page=1&page=2>; rel="next"'},
        )

    client = make_client(handler, max_pages=2, monkeypatch=monkeypatch)
    with client:
        results = list_commits(client, "octo", "repo", branch="feature/ui", per_page=1)
    assert [item.sha for item in results] == [SHA, "d" * 40]
    assert requests[0].url.params["sha"] == "feature/ui"
    assert len(requests) == 2


def test_list_commits_rejects_invalid_per_page_and_branch(monkeypatch):
    client = make_client(lambda request: pytest.fail("unexpected request"), monkeypatch=monkeypatch)
    with client:
        with pytest.raises(GitHubConfigurationError):
            list_commits(client, "octo", "repo", per_page=101)
        with pytest.raises(GitHubConfigurationError):
            list_commits(client, "octo", "repo", branch="../main")


def test_api_errors_propagate_without_following_response_urls(monkeypatch):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if request.url.path.endswith("/commits"):
            return httpx.Response(403, headers={"X-RateLimit-Remaining": "0"})
        return httpx.Response(404, json={"url": "https://evil.example/secret"})

    client = make_client(handler, monkeypatch=monkeypatch)
    with client:
        with pytest.raises(GitHubRateLimitError):
            list_commits(client, "octo", "repo")
        with pytest.raises(GitHubNotFoundError):
            get_commit(client, "octo", "repo", SHA)
    assert all(url.startswith("https://api.github.com/") for url in calls)


def test_commit_response_urls_are_never_fetched_and_errors_do_not_show_token(monkeypatch):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=commit_data(html_url="https://evil.example/private"))

    client = GitHubClient(
        GitHubConfig(token="do-not-leak"),
        transport=httpx.MockTransport(handler),
    )
    with client:
        result = get_commit(client, "octo", "repo", SHA)
    assert result.html_url == "https://evil.example/private"
    assert calls == [f"https://api.github.com/repos/octo/repo/commits/{SHA}"]
