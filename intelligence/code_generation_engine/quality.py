"""Static code-quality analysis for generated Python source."""
from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class QualityIssue:
    """One static code-quality finding."""

    code: str
    message: str
    line: int
    severity: str = "warning"


@dataclass(frozen=True)
class QualityReport:
    """Result of static code-quality analysis."""

    issues: tuple[QualityIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Return False when syntax errors are present."""
        return not any(issue.code == "SYNTAX_ERROR" for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)


def analyze_python_code(source: str) -> QualityReport:
    """Analyze Python source without executing it."""

    if not isinstance(source, str):
        raise TypeError("source must be a string")

    issues: list[QualityIssue] = []

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return QualityReport(
            issues=(
                QualityIssue(
                    code="SYNTAX_ERROR",
                    message=exc.msg,
                    line=exc.lineno or 1,
                    severity="error",
                ),
            )
        )

    # Check module-level documentation.
    if ast.get_docstring(tree) is None:
        issues.append(
            QualityIssue(
                code="MISSING_MODULE_DOCSTRING",
                message="Module is missing a docstring.",
                line=1,
            )
        )

    # Collect all names referenced by the source.
    used_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }

    # Respect names explicitly exported through __all__.
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            )
            and isinstance(node.value, (ast.List, ast.Tuple))
        ):
            used_names.update(
                item.value
                for item in node.value.elts
                if isinstance(item, ast.Constant)
                and isinstance(item.value, str)
            )

    # Detect unused imports.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_name = alias.asname or alias.name.split(".")[0]

                if imported_name not in used_names:
                    issues.append(
                        QualityIssue(
                            code="UNUSED_IMPORT",
                            message=f"Imported name '{imported_name}' is not used.",
                            line=node.lineno,
                        )
                    )

        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue

            for alias in node.names:
                if alias.name == "*":
                    continue

                imported_name = alias.asname or alias.name

                if imported_name not in used_names:
                    issues.append(
                        QualityIssue(
                            code="UNUSED_IMPORT",
                            message=f"Imported name '{imported_name}' is not used.",
                            line=node.lineno,
                        )
                    )

    # Check functions and methods.
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node) is None:
                issues.append(
                    QualityIssue(
                        code="MISSING_FUNCTION_DOCSTRING",
                        message=f"Function '{node.name}' is missing a docstring.",
                        line=node.lineno,
                    )
                )

            arguments = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )

            if node.args.vararg is not None:
                arguments.append(node.args.vararg)

            if node.args.kwarg is not None:
                arguments.append(node.args.kwarg)

            for argument in arguments:
                if argument.arg in {"self", "cls"}:
                    continue

                if argument.annotation is None:
                    issues.append(
                        QualityIssue(
                            code="MISSING_TYPE_HINT",
                            message=(
                                f"Parameter '{argument.arg}' in "
                                f"'{node.name}' is missing a type hint."
                            ),
                            line=argument.lineno,
                        )
                    )

            if node.returns is None:
                issues.append(
                    QualityIssue(
                        code="MISSING_RETURN_TYPE",
                        message=f"Function '{node.name}' is missing a return type.",
                        line=node.lineno,
                    )
                )

    # Return findings in deterministic order.
    issues.sort(key=lambda issue: (issue.line, issue.code, issue.message))

    return QualityReport(issues=tuple(issues))

@dataclass(frozen=True)
class GeneratedFileQuality:
    """Quality analysis associated with one generated file."""

    file_path: str
    report: QualityReport


@dataclass(frozen=True)
class CandidateQualityReport:
    """Combined quality analysis for a generated candidate."""

    files: tuple[GeneratedFileQuality, ...]

    @property
    def is_valid(self) -> bool:
        return all(item.report.is_valid for item in self.files)

    @property
    def total_issues(self) -> int:
        return sum(len(item.report.issues) for item in self.files)

    @property
    def total_errors(self) -> int:
        return sum(item.report.error_count for item in self.files)

    @property
    def total_warnings(self) -> int:
        return sum(item.report.warning_count for item in self.files)


def analyze_candidate_quality(candidate, language: str) -> CandidateQualityReport:
    """Analyze all generated Python files without executing them."""
    from intelligence.code_generation_engine.models import CodeGenerationResult

    if not isinstance(candidate, CodeGenerationResult):
        raise TypeError("candidate must be a CodeGenerationResult")

    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be non-empty text")

    if language.strip().lower() not in {"python", "py"}:
        raise ValueError("static quality analysis currently supports Python only")

    results = []

    for generated_file in candidate.files:
        report = analyze_python_code(generated_file.content)

        results.append(
            GeneratedFileQuality(
                file_path=generated_file.file_path,
                report=report,
            )
        )

    return CandidateQualityReport(files=tuple(results))