"""Tests for validated GitHub repository operations."""

import httpx
import pytest

from github import GitHubClient, GitHubConfig, GitHubRepository
from github.errors import GitHubConfigurationError, GitHubNotFoundError, GitHubResponseError


def make_repo_payload(**updates):
    payload = {
        "id": 12,
        "full_name": "octo/project",
        "name": "project",
        "owner": {"login": "octo"},
        "description": "Sample project",
        "private": False,
        "default_branch": "main",
        "html_url": "https://github.com/octo/project",
        "url": "https://api.github.com/repos/octo/project",
        "created_at": "2024-01-02T03:04:05Z",
        "updated_at": "2024-02-03T04:05:06Z",
        "stargazers_count": 3,
        "forks_count": 2,
        "open_issues_count": 1,
        "archived": False,
    }
    payload.update(updates)
    return payload


def content_payload(kind="file", **updates):
    payload = {
        "name": "README.md",
        "path": "README.md",
        "sha": "abc123",
        "size": 10,
        "type": kind,
        "url": "https://api.github.com/repos/octo/project/contents/README.md",
        "html_url": "https://github.com/octo/project/blob/main/README.md",
        "download_url": "https://raw.githubusercontent.com/octo/project/main/README.md",
    }
    payload.update(updates)
    return payload


@pytest.fixture
def make_operations(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    def factory(handler):
        client = GitHubClient(
            GitHubConfig(),
            transport=httpx.MockTransport(handler),
        )
        return client, GitHubRepository(client)

    return factory


def test_valid_repository_metadata(make_operations):
    client, repository = make_operations(lambda request: httpx.Response(200, json=make_repo_payload()))
    with client:
        metadata = repository.get_repository("octo", "project")
    assert metadata.id == 12
    assert metadata.full_name == "octo/project"
    assert metadata.owner_login == "octo"
    assert metadata.private is False
    assert metadata.default_branch == "main"
    assert metadata.stars == 3
    assert metadata.forks == 2
    assert metadata.open_issues == 1
    assert metadata.archived is False
    assert metadata.created_at.isoformat() == "2024-01-02T03:04:05+00:00"


def test_optional_description_and_private_archived_repository(make_operations):
    client, repository = make_operations(lambda request: httpx.Response(
        200,
        json=make_repo_payload(description=None, private=True, archived=True),
    ))
    with client:
        metadata = repository.get_repository("octo", "project")
    assert metadata.description is None
    assert metadata.private is True
    assert metadata.archived is True


@pytest.mark.parametrize("remove_key", ["id", "full_name", "name", "owner", "private", "default_branch", "html_url", "url", "created_at", "updated_at", "stargazers_count", "forks_count", "open_issues_count", "archived"])
def test_missing_required_metadata_is_rejected(make_operations, remove_key):
    payload = make_repo_payload()
    payload.pop(remove_key)
    client, repository = make_operations(lambda request: httpx.Response(200, json=payload))
    with client, pytest.raises(GitHubResponseError):
        repository.get_repository("octo", "project")


@pytest.mark.parametrize("updates", [
    {"id": True},
    {"full_name": 42},
    {"private": "false"},
    {"stargazers_count": -1},
    {"forks_count": True},
    {"created_at": "not-a-date"},
    {"updated_at": "2024-01-01T00:00:00"},
    {"default_branch": "../secret"},
])
def test_invalid_metadata_types_and_values_are_rejected(make_operations, updates):
    client, repository = make_operations(lambda request: httpx.Response(200, json=make_repo_payload(**updates)))
    with client, pytest.raises(GitHubResponseError):
        repository.get_repository("octo", "project")


def test_contents_root_and_nested_path_with_ref(make_operations):
    observed = []

    def handler(request):
        observed.append(request)
        if request.url.path.endswith("/contents/docs/guide.md"):
            return httpx.Response(200, json=content_payload(path="docs/guide.md", name="guide.md"))
        return httpx.Response(200, json=[content_payload("dir", name="docs", path="docs", size=0)])

    client, repository = make_operations(handler)
    with client:
        root = repository.get_repository_contents("octo", "project")
        nested = repository.get_repository_contents("octo", "project", "docs/guide.md", ref="feature/docs")
    assert isinstance(root, list)
    assert root[0].is_directory
    assert isinstance(nested, type(root[0]))
    assert nested.is_file
    assert observed[0].url.path == "/repos/octo/project/contents"
    assert observed[1].url.path == "/repos/octo/project/contents/docs/guide.md"
    assert observed[1].url.params["ref"] == "feature/docs"


def test_contents_distinguishes_symlinks_and_submodules(make_operations):
    payloads = [
        content_payload("symlink", name="link", path="link", target="target.txt", size=0),
        content_payload("file", name="vendor", path="vendor", submodule_git_url="https://github.com/org/vendor.git"),
    ]

    def handler(request):
        return httpx.Response(200, json=payloads.pop(0))

    client, repository = make_operations(handler)
    with client:
        link = repository.get_repository_contents("octo", "project", "link")
        submodule = repository.get_repository_contents("octo", "project", "vendor")
    assert link.kind == "symlink" and not link.is_file
    assert submodule.kind == "submodule" and not submodule.is_file


@pytest.mark.parametrize("path", ["../secret", "/etc/passwd", "a//b", "a/./b", "a\\b", "a?x=1", "a#frag", "a\x00b"])
def test_invalid_contents_paths_are_rejected_before_request(make_operations, path):
    client, repository = make_operations(lambda request: pytest.fail("unexpected request"))
    with client, pytest.raises(GitHubConfigurationError):
        repository.get_repository_contents("octo", "project", path)


@pytest.mark.parametrize("ref", ["", "../main", "/main", "main/", "a//b", "main?x", "main#frag", "a\\b"])
def test_invalid_refs_are_rejected_before_request(make_operations, ref):
    client, repository = make_operations(lambda request: pytest.fail("unexpected request"))
    with client, pytest.raises(GitHubConfigurationError):
        repository.get_repository_contents("octo", "project", ref=ref)


def test_languages_are_sorted_and_validated(make_operations):
    client, repository = make_operations(lambda request: httpx.Response(200, json={"Python": 100, "C++": 20}))
    with client:
        assert repository.get_repository_languages("octo", "project") == {"C++": 20, "Python": 100}


@pytest.mark.parametrize("payload", [{"Python": -1}, {"Python": True}, {"Python": "1"}, {"": 1}, []])
def test_invalid_language_counts_are_rejected(make_operations, payload):
    client, repository = make_operations(lambda request: httpx.Response(200, json=payload))
    with client, pytest.raises(GitHubResponseError):
        repository.get_repository_languages("octo", "project")


def test_default_branch_uses_repository_metadata(make_operations):
    client, repository = make_operations(lambda request: httpx.Response(200, json=make_repo_payload(default_branch="release/next")))
    with client:
        assert repository.get_default_branch("octo", "project") == "release/next"


def test_api_errors_are_propagated(make_operations):
    client, repository = make_operations(lambda request: httpx.Response(404, json={"message": "hidden"}))
    with client, pytest.raises(GitHubNotFoundError):
        repository.get_repository("octo", "project")


@pytest.mark.parametrize("owner,repo", [
    ("../evil", "project"),
    ("octo?x=1", "project"),
    ("octo", "../evil"),
    ("octo", "project#fragment"),
    ("octo", "a/b"),
])
def test_malicious_owner_or_repository_is_rejected(make_operations, owner, repo):
    client, repository = make_operations(lambda request: pytest.fail("unexpected request"))
    with client, pytest.raises(GitHubConfigurationError):
        repository.get_repository(owner, repo)


def test_inputs_are_encoded_in_api_path(make_operations):
    observed = []
    client, repository = make_operations(lambda request: (observed.append(str(request.url)) or httpx.Response(200, json={"Python": 1})))
    with client:
        repository.get_repository_languages("octo", "project")
    assert observed == ["https://api.github.com/repos/octo/project/languages"]
