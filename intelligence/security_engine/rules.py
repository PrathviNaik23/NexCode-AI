"""Independent AST rules for high-confidence security-sensitive patterns."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from typing import ClassVar, Protocol

from .models import (
    SecurityCategory,
    SecurityConfidence,
    SecurityFinding,
    SecuritySeverity,
)


class SecurityRule(Protocol):
    """Contract implemented by independently testable security rules."""

    rule_id: str
    severity: SecuritySeverity
    category: SecurityCategory
    confidence: SecurityConfidence
    description: str

    def analyze(self, module: ast.Module, relative_file_path: str) -> Iterable[SecurityFinding]:
        """Return findings for an already parsed Python module."""


class _SecurityContext:
    """Resolve direct import aliases within one module, without runtime imports."""

    def __init__(self, module: ast.Module) -> None:
        self.modules: dict[str, str] = {}
        self.symbols: dict[str, str] = {}
        self.bound_names: set[str] = set()
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".", maxsplit=1)[0]
                    target = alias.name if alias.asname else local
                    self.modules[local] = target
                    self.bound_names.add(local)
            elif isinstance(node, ast.ImportFrom):
                base = "." * node.level + (node.module or "")
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name
                    self.symbols[local] = f"{base}.{alias.name}" if base else alias.name
                    self.bound_names.add(local)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param)):
                self.bound_names.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.bound_names.add(node.name)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.bound_names.update(argument.arg for argument in _arguments(node.args))

    def resolve_expr(self, expression: ast.AST) -> str | None:
        """Resolve a name/attribute chain using imports explicitly present in the AST."""
        if isinstance(expression, ast.Name):
            return self.symbols.get(expression.id, self.modules.get(expression.id))
        if not isinstance(expression, ast.Attribute):
            return None
        parent = self.resolve_expr(expression.value)
        return f"{parent}.{expression.attr}" if parent else None

    def resolve_call(self, call: ast.Call) -> str | None:
        expression = call.func
        if isinstance(expression, ast.Name):
            return self.symbols.get(expression.id, expression.id)
        return self.resolve_expr(expression)

    def is_unshadowed_builtin(self, name: str) -> bool:
        return name not in self.bound_names


class _RuleBase:
    rule_id: ClassVar[str]
    severity: ClassVar[SecuritySeverity]
    category: ClassVar[SecurityCategory]
    confidence: ClassVar[SecurityConfidence]
    description: ClassVar[str]
    remediation: ClassVar[str]

    def finding(
        self,
        node: ast.AST,
        path: str,
        message: str,
        *,
        evidence: str | None = None,
        confidence: SecurityConfidence | None = None,
        symbol_name: str | None = None,
    ) -> SecurityFinding:
        """Build a location-aware finding with the rule's default metadata."""
        return SecurityFinding(
            rule_id=self.rule_id,
            severity=self.severity,
            category=self.category,
            message=message,
            relative_file_path=path,
            line_number=max(1, int(getattr(node, "lineno", 1))),
            column_offset=max(0, int(getattr(node, "col_offset", 0))),
            evidence=evidence if evidence is not None else _evidence(node),
            confidence=confidence or self.confidence,
            remediation=self.remediation,
            symbol_name=symbol_name,
        )


class DangerousEvalRule(_RuleBase):
    """Detect direct calls to the eval builtin or its explicit builtins path."""

    rule_id = "SEC001"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.CODE_EXECUTION
    confidence = SecurityConfidence.HIGH
    description = "Avoid evaluating dynamically constructed Python expressions."
    remediation = "Avoid eval for untrusted input. Prefer safe parsing or explicit dispatch."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        results = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue
            target = context.resolve_call(node)
            direct_builtin = isinstance(node.func, ast.Name) and context.is_unshadowed_builtin("eval")
            if (target == "eval" and direct_builtin) or target in {"builtins.eval", "builtins.eval"}:
                results.append(self.finding(
                    node, relative_file_path,
                    "Evaluating dynamically constructed input can execute arbitrary Python expressions depending on that input.",
                ))
        return results


class DangerousExecRule(_RuleBase):
    """Detect direct calls to the exec builtin or its explicit builtins path."""

    rule_id = "SEC002"
    severity = SecuritySeverity.CRITICAL
    category = SecurityCategory.CODE_EXECUTION
    confidence = SecurityConfidence.HIGH
    description = "Avoid dynamically executing Python code."
    remediation = "Avoid dynamic code execution with untrusted input. Use explicit APIs or structured data."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        results = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue
            target = context.resolve_call(node)
            direct_builtin = isinstance(node.func, ast.Name) and context.is_unshadowed_builtin("exec")
            if (target == "exec" and direct_builtin) or target == "builtins.exec":
                results.append(self.finding(
                    node, relative_file_path,
                    "Dynamic code execution can execute arbitrary Python statements depending on the supplied code.",
                ))
        return results


class UnsafeSubprocessShellRule(_RuleBase):
    """Detect recognized subprocess calls explicitly configured with shell=True."""

    rule_id = "SEC003"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.COMMAND_INJECTION
    confidence = SecurityConfidence.HIGH
    description = "Avoid shell execution when command arguments can be passed directly."
    remediation = "Avoid shell=True for untrusted input. Prefer argument lists and shell=False."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        results = []
        methods = {"run", "Popen", "call", "check_call", "check_output"}
        for node in ast.walk(module):
            if not isinstance(node, ast.Call) or context.resolve_call(node) not in {
                f"subprocess.{method}" for method in methods
            }:
                continue
            shell = next((keyword.value for keyword in node.keywords if keyword.arg == "shell"), None)
            if isinstance(shell, ast.Constant) and shell.value is True:
                results.append(self.finding(
                    node, relative_file_path,
                    "Subprocess is explicitly invoked through a shell; command strings may be interpreted by the shell.",
                    evidence=f"shell={_evidence(shell)}",
                ))
        return results


class UnsafeYamlLoadRule(_RuleBase):
    """Detect PyYAML load calls with absent, unsafe, or unverified loaders."""

    rule_id = "SEC004"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.DESERIALIZATION
    confidence = SecurityConfidence.HIGH
    description = "Use safe PyYAML loaders for data that is not fully trusted."
    remediation = "Use yaml.safe_load/safe_load_all or explicitly select SafeLoader."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        results = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call) or context.resolve_call(node) not in {"yaml.load", "yaml.load_all"}:
                continue
            loader = next((keyword.value for keyword in node.keywords if keyword.arg == "Loader"), None)
            if loader is None:
                results.append(self.finding(
                    node, relative_file_path,
                    "YAML is loaded without an explicit safe loader; behavior depends on the PyYAML version and defaults.",
                ))
                continue
            loader_name = context.resolve_expr(loader)
            if loader_name is None and isinstance(loader, ast.Name):
                loader_name = loader.id
            final_name = loader_name.rsplit(".", maxsplit=1)[-1] if loader_name else ""
            if final_name in {"SafeLoader", "CSafeLoader"}:
                continue
            if final_name in {"Loader", "UnsafeLoader"}:
                confidence = SecurityConfidence.HIGH
                message = "YAML is loaded with a loader explicitly associated with unsafe object construction."
            else:
                confidence = SecurityConfidence.LOW
                message = "YAML loader safety cannot be established from this call's static syntax."
            results.append(self.finding(node, relative_file_path, message, confidence=confidence))
        return results


class InsecurePickleRule(_RuleBase):
    """Detect pickle-like object deserialization calls."""

    rule_id = "SEC005"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.DESERIALIZATION
    confidence = SecurityConfidence.HIGH
    description = "Avoid pickle-like deserialization for data that is not fully trusted."
    remediation = "Avoid pickle for untrusted data. Use a safe data-only format such as JSON where appropriate."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        targets = {f"{package}.{method}" for package in {"pickle", "dill"} for method in {"load", "loads"}}
        return [
            self.finding(node, relative_file_path,
                         "Deserializing untrusted pickle-like data can lead to arbitrary code execution.")
            for node in ast.walk(module)
            if isinstance(node, ast.Call) and context.resolve_call(node) in targets
        ]


class WeakHashRule(_RuleBase):
    """Detect MD5 and SHA-1 construction through hashlib."""

    rule_id = "SEC006"
    severity = SecuritySeverity.MEDIUM
    category = SecurityCategory.CRYPTOGRAPHY
    confidence = SecurityConfidence.HIGH
    description = "Avoid MD5 and SHA-1 for security-sensitive hashing contexts."
    remediation = "Use a modern cryptographic algorithm appropriate to the use case."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        weak = {"hashlib.md5", "hashlib.sha1"}
        return [
            self.finding(
                node, relative_file_path,
                "MD5 and SHA-1 are unsuitable for security-sensitive hashing such as password storage or authentication integrity.",
            )
            for node in ast.walk(module)
            if isinstance(node, ast.Call) and context.resolve_call(node) in weak
        ]


_SECRET_NAMES = frozenset({
    "password", "passwd", "pwd", "secret", "token", "api_key", "apikey",
    "access_token", "auth_token", "private_key",
})
_PLACEHOLDERS = frozenset({
    "changeme", "change_me", "example", "sample", "placeholder", "your_password",
    "your_password_here", "your_api_key", "your_token", "todo", "xxx", "redacted",
})


class HardcodedSecretRule(_RuleBase):
    """Detect non-placeholder string literals assigned to curated secret names."""

    rule_id = "SEC007"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.SECRET_EXPOSURE
    confidence = SecurityConfidence.MEDIUM
    description = "Avoid storing credential-like string literals in source code."
    remediation = "Load credentials from environment variables or a dedicated secret manager."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        results: list[SecurityFinding] = []
        for node in ast.walk(module):
            if isinstance(node, ast.Assign):
                targets = node.targets
                value = node.value
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
                value = node.value
            else:
                continue
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                continue
            if not value.value.strip() or _is_placeholder(value.value):
                continue
            for target in targets:
                for name_node in _target_names(target):
                    name = name_node.id.lower()
                    if name in _SECRET_NAMES:
                        results.append(self.finding(
                            node, relative_file_path,
                            f"Potential hardcoded secret assigned to {name!r}.",
                            evidence=f"{name} = <string literal redacted>",
                            symbol_name=name,
                        ))
        return results


class SqlStringInterpolationRule(_RuleBase):
    """Detect direct dynamic SQL expressions passed to execute-like methods."""

    rule_id = "SEC008"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.SQL_INJECTION
    confidence = SecurityConfidence.MEDIUM
    description = "Prefer parameterized queries to dynamically formatted SQL strings."
    remediation = "Use parameterized queries or prepared statements for values."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        results = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call) or not _execute_like(node):
                continue
            argument = _sql_argument(node)
            if argument is not None and _is_dynamic_string(argument):
                results.append(self.finding(
                    node, relative_file_path,
                    "SQL statement is dynamically constructed before execution; parameterized queries are safer for untrusted values.",
                    evidence=_evidence(argument),
                ))
        return results


class UnsafeTempFileRule(_RuleBase):
    """Detect use of tempfile.mktemp, which does not create the file safely."""

    rule_id = "SEC009"
    severity = SecuritySeverity.MEDIUM
    category = SecurityCategory.FILE_SECURITY
    confidence = SecurityConfidence.HIGH
    description = "Avoid generating temporary names without safely creating the file."
    remediation = "Use NamedTemporaryFile or TemporaryDirectory as appropriate."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        return [
            self.finding(
                node, relative_file_path,
                "mktemp creates a temporary filename without safely creating the file and can introduce race conditions.",
            )
            for node in ast.walk(module)
            if isinstance(node, ast.Call) and context.resolve_call(node) == "tempfile.mktemp"
        ]


class PathTraversalPatternRule(_RuleBase):
    """Detect direct request-like values interpolated into builtin open paths."""

    rule_id = "SEC010"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.PATH_TRAVERSAL
    confidence = SecurityConfidence.MEDIUM
    description = "Validate request-derived paths before opening files."
    remediation = "Validate and normalize paths, restrict access to an intended directory, and reject traversal sequences where appropriate."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        results = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue
            target = context.resolve_call(node)
            is_open = target == "open" and isinstance(node.func, ast.Name) and context.is_unshadowed_builtin("open")
            is_builtin_path = target == "builtins.open"
            if not (is_open or is_builtin_path) or not node.args:
                continue
            path_expression = node.args[0]
            if _contains_request_like_value(path_expression):
                results.append(self.finding(
                    node, relative_file_path,
                    "Potential path traversal risk: a request-like value is directly combined with a filesystem path.",
                    evidence=_evidence(path_expression),
                    confidence=SecurityConfidence.LOW,
                ))
        return results


class InsecureRandomRule(_RuleBase):
    """Detect non-cryptographic random values assigned to token-like names."""

    rule_id = "SEC011"
    severity = SecuritySeverity.MEDIUM
    category = SecurityCategory.AUTHENTICATION
    confidence = SecurityConfidence.MEDIUM
    description = "Use cryptographically secure randomness for authentication tokens and codes."
    remediation = "Use secrets.token_urlsafe(), secrets.randbelow(), or secrets.choice()."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        sensitive_names = {
            "token", "session_token", "reset_token", "verification_code", "otp",
            "password_reset", "secret",
        }
        results = []
        for node in ast.walk(module):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if not isinstance(value, ast.Call) or context.resolve_call(value) not in {
                "random.random", "random.randint", "random.choice"
            }:
                continue
            for target in targets:
                if any(name.id.lower() in sensitive_names for name in _target_names(target)):
                    results.append(self.finding(
                        node, relative_file_path,
                        "A security-sensitive value is generated with the non-cryptographic random module.",
                        symbol_name=next(name.id for name in _target_names(target) if name.id.lower() in sensitive_names),
                    ))
        return results


class AssertSecurityCheckRule(_RuleBase):
    """Detect assertions whose expression visibly represents an authz check."""

    rule_id = "SEC012"
    severity = SecuritySeverity.MEDIUM
    category = SecurityCategory.AUTHENTICATION
    confidence = SecurityConfidence.MEDIUM
    description = "Do not enforce authentication or authorization with assert statements."
    remediation = "Use explicit conditional checks that raise or return an authorization failure."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        results = []
        for node in ast.walk(module):
            if isinstance(node, ast.Assert) and _looks_security_sensitive(node.test):
                results.append(self.finding(
                    node, relative_file_path,
                    "Assertions can be disabled with optimization and should not be relied upon for security enforcement.",
                ))
        return results


class HttpWithoutTlsRule(_RuleBase):
    """Detect hardcoded cleartext URLs passed to recognized network clients."""

    rule_id = "SEC013"
    severity = SecuritySeverity.MEDIUM
    category = SecurityCategory.NETWORK_SECURITY
    confidence = SecurityConfidence.MEDIUM
    description = "Use HTTPS for network calls requiring transport confidentiality or integrity."
    remediation = "Use HTTPS when transport confidentiality or integrity is required."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        results = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call) or not _is_http_client_call(node, context):
                continue
            url = _network_url_argument(node)
            if isinstance(url, ast.Constant) and isinstance(url.value, str):
                if url.value.lower().startswith("http://") and not _is_loopback_url(url.value):
                    results.append(self.finding(
                        node, relative_file_path,
                        "HTTP connection detected in a security-sensitive network call; HTTPS should be used when transport confidentiality/integrity is required.",
                        evidence=_evidence(url),
                    ))
        return results


class DangerousTelnetRule(_RuleBase):
    """Detect direct use of the standard-library Telnet client."""

    rule_id = "SEC014"
    severity = SecuritySeverity.HIGH
    category = SecurityCategory.NETWORK_SECURITY
    confidence = SecurityConfidence.HIGH
    description = "Avoid the unprotected Telnet protocol for network communication."
    remediation = "Use a secure protocol such as SSH or TLS-protected transport as appropriate."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        return [
            self.finding(
                node, relative_file_path,
                "Telnet transmits communication without the protections expected from secure protocols.",
            )
            for node in ast.walk(module)
            if isinstance(node, ast.Call) and context.resolve_call(node) == "telnetlib.Telnet"
        ]


class UnsafeFormatStringRule(_RuleBase):
    """Detect non-constant first arguments to common logging functions."""

    rule_id = "SEC015"
    severity = SecuritySeverity.LOW
    category = SecurityCategory.GENERAL_SECURITY
    confidence = SecurityConfidence.MEDIUM
    description = "Use constant format strings and structured logging arguments."
    remediation = "Use a constant format string with separate arguments, for example logging.info('value: %s', value)."

    def analyze(self, module: ast.Module, relative_file_path: str) -> list[SecurityFinding]:
        context = _SecurityContext(module)
        methods = {"logging.info", "logging.warning", "logging.error"}
        results = []
        for node in ast.walk(module):
            if not isinstance(node, ast.Call) or context.resolve_call(node) not in methods or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                continue
            results.append(self.finding(
                node, relative_file_path,
                "Logging uses a non-constant format expression, which can cause formatting issues and reduce structured-log safety.",
                evidence=_evidence(first),
            ))
        return results


def default_security_rules() -> tuple[SecurityRule, ...]:
    """Return a fresh ordered tuple of the default independent security rules."""
    return (
        DangerousEvalRule(), DangerousExecRule(), UnsafeSubprocessShellRule(),
        UnsafeYamlLoadRule(), InsecurePickleRule(), WeakHashRule(), HardcodedSecretRule(),
        SqlStringInterpolationRule(), UnsafeTempFileRule(), PathTraversalPatternRule(),
        InsecureRandomRule(), AssertSecurityCheckRule(), HttpWithoutTlsRule(),
        DangerousTelnetRule(), UnsafeFormatStringRule(),
    )


def _arguments(arguments: ast.arguments) -> list[ast.arg]:
    result = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg:
        result.append(arguments.vararg)
    if arguments.kwarg:
        result.append(arguments.kwarg)
    return result


def _target_names(target: ast.AST) -> list[ast.Name]:
    return [node for node in ast.walk(target) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]


def _evidence(node: ast.AST) -> str:
    try:
        return ast.unparse(node)[:180]
    except (AttributeError, TypeError, ValueError):
        return type(node).__name__


def _is_placeholder(value: str) -> bool:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    return (
        normalized in _PLACEHOLDERS
        or normalized.startswith("your_")
        or normalized.startswith("example_")
        or (normalized.startswith("<") and normalized.endswith(">"))
        or normalized.startswith("placeholder_")
    )


def _execute_like(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in {"execute", "executemany"}:
        return False
    receiver = call.func.value
    receiver_name = receiver.id.lower() if isinstance(receiver, ast.Name) else ""
    return receiver_name in {
        "cursor", "cur", "connection", "conn", "db", "database", "session",
    }


def _sql_argument(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    return next((keyword.value for keyword in call.keywords if keyword.arg in {"sql", "query", "operation"}), None)


def _is_dynamic_string(node: ast.AST) -> bool:
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(value, ast.FormattedValue) for value in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return True
    return False


def _contains_request_like_value(node: ast.AST) -> bool:
    names = [name.id.lower() for name in ast.walk(node) if isinstance(name, ast.Name)]
    request_markers = ("user", "request", "input")
    return any(any(marker in name for marker in request_markers) for name in names)


def _looks_security_sensitive(node: ast.AST) -> bool:
    sensitive = {"authenticated", "is_authenticated", "authorized", "is_admin", "permission", "role", "access"}
    if any(
        isinstance(item, ast.Name) and any(word in item.id.lower() for word in sensitive)
        or isinstance(item, ast.Attribute) and any(word in item.attr.lower() for word in sensitive)
        for item in ast.walk(node)
    ):
        return True
    privileged_values = {"admin", "root", "owner", "superuser"}
    return any(
        isinstance(item, ast.Constant) and isinstance(item.value, str)
        and item.value.lower() in privileged_values
        for item in ast.walk(node)
    )


def _is_http_client_call(call: ast.Call, context: _SecurityContext) -> bool:
    target = context.resolve_call(call)
    return target in {
        "requests.get", "requests.post", "requests.put", "requests.patch",
        "requests.delete", "requests.head", "requests.request", "urllib.request.urlopen",
        "http.client.HTTPConnection",
    }


def _network_url_argument(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    return next((keyword.value for keyword in call.keywords if keyword.arg in {"url", "host"}), None)


def _is_loopback_url(url: str) -> bool:
    host = url.lower().split("://", maxsplit=1)[-1].split("/", maxsplit=1)[0].split(":", maxsplit=1)[0]
    return host in {"localhost", "127.0.0.1", "::1", "[::1]"}
