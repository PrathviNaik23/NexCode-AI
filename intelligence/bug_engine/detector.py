
"""Rule registry and deterministic finding collection for Python ASTs."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import PurePosixPath

from .models import BugCategory, BugFinding, BugSeverity
from .rules import BugRule, default_bug_rules


class BugAnalysisError(ValueError):
    """Raised for invalid source metadata, rule registration, or AST input."""


class BugDetector:
    """Run configured independent rules and return deduplicated findings."""

    def __init__(self, rules: Iterable[BugRule] | None = None) -> None:
        self._rules: list[BugRule] = []
        for rule in default_bug_rules() if rules is None else rules:
            self.register_rule(rule)

    @property
    def rules(self) -> tuple[BugRule, ...]:
        """Registered rules in stable rule ID order."""
        return tuple(sorted(self._rules, key=lambda rule: rule.rule_id))

    def register_rule(self, rule: BugRule) -> None:
        """Register a rule after validating its metadata and unique identifier."""
        required = (
            "rule_id",
            "severity",
            "category",
            "description",
            "analyze",
        )

        if any(not hasattr(rule, name) for name in required):
            raise BugAnalysisError(
                "rule must provide rule_id, severity, category, description, and analyze"
            )

        if not isinstance(rule.rule_id, str) or not rule.rule_id.strip():
            raise BugAnalysisError("rule_id must be a non-empty string")

        if not callable(rule.analyze):
            raise BugAnalysisError("rule analyze member must be callable")

        if not isinstance(rule.description, str) or not rule.description.strip():
            raise BugAnalysisError("rule description must be a non-empty string")

        if not isinstance(rule.severity, BugSeverity):
            raise BugAnalysisError("rule severity must be a BugSeverity")

        if not isinstance(rule.category, BugCategory):
            raise BugAnalysisError("rule category must be a BugCategory")

        if any(existing.rule_id == rule.rule_id for existing in self._rules):
            raise BugAnalysisError(f"duplicate rule ID: {rule.rule_id}")

        self._rules.append(rule)

    def analyze(
        self,
        module: ast.Module,
        relative_file_path: str,
    ) -> list[BugFinding]:
        """Run every configured rule and return stable, unique findings."""

        path = _validate_file_path(relative_file_path)

        if not isinstance(module, ast.Module):
            raise BugAnalysisError("module must be an ast.Module")

        _validate_ast_module(module)

        unique: dict[tuple[str, str, int, int], BugFinding] = {}

        for rule in self.rules:
            try:
                findings = rule.analyze(module, path)

                if isinstance(findings, (str, bytes)) or findings is None:
                    raise BugAnalysisError(
                        f"rule {rule.rule_id} returned invalid findings"
                    )

                for finding in findings:
                    _validate_finding(finding, rule, path)

                    key = (
                        finding.rule_id,
                        finding.relative_file_path,
                        finding.line_number,
                        finding.column_offset,
                    )

                    previous = unique.get(key)

                    if previous is None or finding.message < previous.message:
                        unique[key] = finding

            except BugAnalysisError:
                raise

            except Exception as error:
                raise BugAnalysisError(
                    f"rule {rule.rule_id} failed on the supplied AST"
                ) from error

        return sorted(unique.values(), key=_finding_sort_key)


def _validate_finding(
    finding: object,
    rule: BugRule,
    path: str,
) -> None:
    if not isinstance(finding, BugFinding):
        raise BugAnalysisError(
            f"rule {rule.rule_id} emitted a non-BugFinding value"
        )

    if finding.rule_id != rule.rule_id:
        raise BugAnalysisError(
            f"rule {rule.rule_id} emitted a finding with a different rule ID"
        )

    if finding.relative_file_path != path:
        raise BugAnalysisError(
            f"rule {rule.rule_id} emitted a finding for a different file"
        )

    if (
        finding.severity is not rule.severity
        or finding.category is not rule.category
    ):
        raise BugAnalysisError(
            f"rule {rule.rule_id} finding metadata does not match its registration"
        )


def _finding_sort_key(
    finding: BugFinding,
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
        raise BugAnalysisError(
            "relative_file_path must be a non-empty path"
        )

    if "\\" in file_path:
        raise BugAnalysisError(
            "relative_file_path must use POSIX separators"
        )

    path = PurePosixPath(file_path)

    if path.is_absolute() or any(
        part in {"", ".", ".."} for part in file_path.split("/")
    ):
        raise BugAnalysisError(
            "relative_file_path must be normalized and relative"
        )

    return path.as_posix()


def _validate_ast_module(module: ast.Module) -> None:
    """Validate AST structure without rejecting valid optional AST entries."""

    if not isinstance(module.body, list) or not isinstance(
        module.type_ignores, list
    ):
        raise BugAnalysisError(
            "malformed AST module has invalid module fields"
        )

    pending: list[ast.AST] = [module]
    seen: set[int] = set()

    while pending:
        node = pending.pop()

        if id(node) in seen:
            continue

        seen.add(id(node))

        try:
            for field_name, value in ast.iter_fields(node):

                if isinstance(value, ast.AST):
                    pending.append(value)

                elif isinstance(value, list):
                    for child in value:

                        if isinstance(child, ast.AST):
                            pending.append(child)

                        elif child is None and (
                            (
                                isinstance(node, ast.arguments)
                                and field_name == "kw_defaults"
                            )
                            or (
                                isinstance(node, ast.Dict)
                                and field_name == "keys"
                            )
                        ):
                            # None is valid for keyword-only parameters
                            # without defaults and dictionary unpacking.
                            continue

                        elif not isinstance(child, str):
                            raise BugAnalysisError(
                                "malformed AST module contains a non-AST child"
                            )

        except (AttributeError, TypeError, ValueError) as error:
            raise BugAnalysisError(
                "malformed AST module"
            ) from error
