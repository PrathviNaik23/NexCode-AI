
"""Rule registration and deterministic finding collection."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import PurePosixPath

from .models import (
    SecurityCategory,
    SecurityConfidence,
    SecurityFinding,
    SecuritySeverity,
)
from .rules import SecurityRule, default_security_rules


class SecurityAnalysisError(ValueError):
    """Raised for invalid AST, paths, rule registration, or rule output."""


class SecurityDetector:
    """Run independently registered security rules and return stable findings."""

    def __init__(
        self,
        rules: Iterable[SecurityRule] | None = None,
    ) -> None:
        self._rules: list[SecurityRule] = []

        try:
            configured = (
                default_security_rules() if rules is None else rules
            )

            for rule in configured:
                self.register_rule(rule)

        except TypeError as error:
            raise SecurityAnalysisError(
                "rules must be an iterable of SecurityRule objects"
            ) from error

    @property
    def rules(self) -> tuple[SecurityRule, ...]:
        """Registered rules in deterministic rule ID order."""
        return tuple(
            sorted(self._rules, key=lambda rule: rule.rule_id)
        )

    def register_rule(self, rule: SecurityRule) -> None:
        """Register a rule after checking its contract and unique stable ID."""

        required = (
            "rule_id",
            "severity",
            "category",
            "confidence",
            "description",
            "remediation",
            "analyze",
        )

        if any(not hasattr(rule, attribute) for attribute in required):
            raise SecurityAnalysisError(
                "rule must provide rule_id, severity, category, confidence, "
                "description, remediation, and analyze"
            )

        if not isinstance(rule.rule_id, str) or not rule.rule_id.strip():
            raise SecurityAnalysisError(
                "rule_id must be a non-empty string"
            )

        if not callable(rule.analyze):
            raise SecurityAnalysisError(
                "rule analyze member must be callable"
            )

        if not isinstance(rule.description, str) or not rule.description.strip():
            raise SecurityAnalysisError(
                "rule description must be non-empty"
            )

        if not isinstance(rule.remediation, str) or not rule.remediation.strip():
            raise SecurityAnalysisError(
                "rule remediation must be non-empty"
            )

        if not isinstance(rule.severity, SecuritySeverity):
            raise SecurityAnalysisError(
                "rule severity must be a SecuritySeverity"
            )

        if not isinstance(rule.category, SecurityCategory):
            raise SecurityAnalysisError(
                "rule category must be a SecurityCategory"
            )

        if not isinstance(rule.confidence, SecurityConfidence):
            raise SecurityAnalysisError(
                "rule confidence must be a SecurityConfidence"
            )

        if any(
            registered.rule_id == rule.rule_id
            for registered in self._rules
        ):
            raise SecurityAnalysisError(
                f"duplicate rule ID: {rule.rule_id}"
            )

        self._rules.append(rule)

    def analyze(
        self,
        module: ast.Module,
        relative_file_path: str,
    ) -> list[SecurityFinding]:
        """Run all rules and return deduplicated findings in source order."""

        path = _validate_file_path(relative_file_path)

        if not isinstance(module, ast.Module):
            raise SecurityAnalysisError(
                "module must be an ast.Module"
            )

        _validate_ast(module)

        findings: dict[
            tuple[str, str, int, int],
            SecurityFinding,
        ] = {}

        for rule in self.rules:
            try:
                results = rule.analyze(module, path)

                if results is None or isinstance(results, (str, bytes)):
                    raise SecurityAnalysisError(
                        f"rule {rule.rule_id} returned invalid findings"
                    )

                for finding in results:
                    _validate_finding(finding, rule, path)

                    key = (
                        finding.rule_id,
                        finding.relative_file_path,
                        finding.line_number,
                        finding.column_offset,
                    )

                    previous = findings.get(key)

                    if previous is None or finding.message < previous.message:
                        findings[key] = finding

            except SecurityAnalysisError:
                raise

            except Exception as error:
                raise SecurityAnalysisError(
                    f"rule {rule.rule_id} failed on the supplied AST"
                ) from error

        return sorted(
            findings.values(),
            key=_finding_sort_key,
        )


def _validate_finding(
    finding: object,
    rule: SecurityRule,
    path: str,
) -> None:
    if not isinstance(finding, SecurityFinding):
        raise SecurityAnalysisError(
            f"rule {rule.rule_id} emitted a non-SecurityFinding value"
        )

    if finding.rule_id != rule.rule_id:
        raise SecurityAnalysisError(
            f"rule {rule.rule_id} emitted a mismatched rule ID"
        )

    if finding.relative_file_path != path:
        raise SecurityAnalysisError(
            f"rule {rule.rule_id} emitted a mismatched file path"
        )

    if (
        finding.severity is not rule.severity
        or finding.category is not rule.category
    ):
        raise SecurityAnalysisError(
            f"rule {rule.rule_id} emitted mismatched severity/category metadata"
        )

    if finding.remediation != rule.remediation:
        raise SecurityAnalysisError(
            f"rule {rule.rule_id} emitted mismatched remediation metadata"
        )


def _finding_sort_key(
    finding: SecurityFinding,
) -> tuple[str, int, int, str, str]:
    return (
        finding.relative_file_path,
        finding.line_number,
        finding.column_offset,
        finding.rule_id,
        finding.message,
    )


def _validate_file_path(file_path: str) -> str:
    if not isinstance(file_path, str) or not file_path.strip():
        raise SecurityAnalysisError(
            "relative_file_path must be a non-empty repository-relative path"
        )

    if "\\" in file_path:
        raise SecurityAnalysisError(
            "relative_file_path must use POSIX separators"
        )

    path = PurePosixPath(file_path)

    if path.is_absolute() or any(
        part in {"", ".", ".."} for part in file_path.split("/")
    ):
        raise SecurityAnalysisError(
            "relative_file_path must be normalized and relative"
        )

    return path.as_posix()


def _validate_ast(module: ast.Module) -> None:
    """Validate AST structure while allowing legitimate optional entries."""

    if not isinstance(module.body, list) or not isinstance(
        module.type_ignores, list
    ):
        raise SecurityAnalysisError(
            "malformed AST module fields"
        )

    pending: list[ast.AST] = [module]
    seen: set[int] = set()

    while pending:
        current = pending.pop()

        if id(current) in seen:
            continue

        seen.add(id(current))

        try:
            for field_name, value in ast.iter_fields(current):

                if isinstance(value, ast.AST):
                    pending.append(value)

                elif isinstance(value, list):
                    for child in value:

                        if isinstance(child, ast.AST):
                            pending.append(child)

                        elif child is None and (
                            (
                                isinstance(current, ast.arguments)
                                and field_name == "kw_defaults"
                            )
                            or (
                                isinstance(current, ast.Dict)
                                and field_name == "keys"
                            )
                        ):
                            # Valid AST representation for optional
                            # keyword-only defaults and dictionary unpacking.
                            continue

                        elif not isinstance(child, str):
                            raise SecurityAnalysisError(
                                "malformed AST contains a non-AST child"
                            )

        except (AttributeError, TypeError, ValueError) as error:
            raise SecurityAnalysisError(
                "malformed AST module"
            ) from error
