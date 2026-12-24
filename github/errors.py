"""Typed errors raised by the GitHub API client."""


class GitHubError(Exception):
    """Base class for safe GitHub client errors."""


class GitHubConfigurationError(GitHubError):
    """Client configuration is missing or invalid."""


class GitHubAuthenticationError(GitHubError):
    """GitHub rejected the supplied credentials."""


class GitHubPermissionError(GitHubError):
    """The credentials do not permit the requested operation."""


class GitHubNotFoundError(GitHubError):
    """The requested GitHub resource does not exist or is inaccessible."""


class GitHubRateLimitError(GitHubError):
    """GitHub rejected a request because of rate limiting."""


class GitHubAPIError(GitHubError):
    """GitHub returned an unsuccessful API response."""


class GitHubConnectionError(GitHubError):
    """A connection to GitHub could not be established."""


class GitHubTimeoutError(GitHubConnectionError):
    """A GitHub request exceeded its configured timeout."""


class GitHubResponseError(GitHubError):
    """GitHub returned a malformed or unsupported response."""


class GitHubResponseTooLargeError(GitHubResponseError):
    """A GitHub response exceeded the configured size limit."""
