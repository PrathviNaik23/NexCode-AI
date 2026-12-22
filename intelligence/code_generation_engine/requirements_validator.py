
"""AST-based validation of structured code-generation requirements."""
from __future__ import annotations

import ast
from dataclasses import dataclass

from .models import CodeGenerationRequirements


@dataclass(frozen=True)
class RequirementIssue:
    """A structured requirement that generated source code does not satisfy."""

    code: str
    message: str
    line: int | None = None


@dataclass(frozen=True)
class RequirementValidationReport:
    """Results of checking generated Python against explicit requirements."""

    file_path: str
    issues: tuple[RequirementIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Return whether all explicit requirements were satisfied."""
        return not self.issues


def validate_python_requirements(
    source: str,
    file_path: str,
    requirements: CodeGenerationRequirements,
) -> RequirementValidationReport:
    """Validate Python source against explicit structural requirements."""

    if not isinstance(source, str):
        raise TypeError("source must be a string")

    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be non-empty text")

    if not isinstance(requirements, CodeGenerationRequirements):
        raise TypeError(
            "requirements must be a CodeGenerationRequirements instance"
        )

    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        return RequirementValidationReport(
            file_path=file_path,
            issues=(
                RequirementIssue(
                    code="SYNTAX_ERROR",
                    message=exc.msg,
                    line=exc.lineno,
                ),
            ),
        )

    issues: list[RequirementIssue] = []

    classes = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }

    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    if requirements.require_module_docstring:
        if ast.get_docstring(tree) is None:
            issues.append(
                RequirementIssue(
                    code="MISSING_MODULE_DOCSTRING",
                    message="Module is missing a docstring.",
                    line=1,
                )
            )

    for class_name in requirements.required_classes:
        if class_name not in classes:
            issues.append(
                RequirementIssue(
                    code="MISSING_REQUIRED_CLASS",
                    message=f"Required class '{class_name}' is missing.",
                )
            )

    for function_name in requirements.required_functions:
        if function_name not in functions:
            issues.append(
                RequirementIssue(
                    code="MISSING_REQUIRED_FUNCTION",
                    message=f"Required function '{function_name}' is missing.",
                )
            )

    for class_name, required_methods in requirements.required_methods.items():
        class_node = classes.get(class_name)

        if class_node is None:
            if class_name not in requirements.required_classes:
                issues.append(
                    RequirementIssue(
                        code="MISSING_REQUIRED_CLASS",
                        message=(
                            f"Class '{class_name}' is required "
                            "because methods were requested."
                        ),
                    )
                )
            continue

        methods = {
            node.name: node
            for node in class_node.body
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            )
        }

        for method_name in required_methods:
            if method_name not in methods:
                issues.append(
                    RequirementIssue(
                        code="MISSING_REQUIRED_METHOD",
                        message=(
                            f"Required method '{method_name}' "
                            f"is missing from class '{class_name}'."
                        ),
                    )
                )

    if requirements.require_class_docstrings:
        for class_name in requirements.required_classes:
            class_node = classes.get(class_name)

            if class_node is not None and ast.get_docstring(class_node) is None:
                issues.append(
                    RequirementIssue(
                        code="MISSING_CLASS_DOCSTRING",
                        message=f"Class '{class_name}' is missing a docstring.",
                        line=class_node.lineno,
                    )
                )

    if requirements.require_function_docstrings:
        required_function_nodes = [
            functions[name]
            for name in requirements.required_functions
            if name in functions
        ]

        for class_name, method_names in requirements.required_methods.items():
            class_node = classes.get(class_name)

            if class_node is None:
                continue

            methods = {
                node.name: node
                for node in class_node.body
                if isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef),
                )
            }

            required_function_nodes.extend(
                methods[name]
                for name in method_names
                if name in methods
            )

        for node in required_function_nodes:
            if ast.get_docstring(node) is None:
                issues.append(
                    RequirementIssue(
                        code="MISSING_FUNCTION_DOCSTRING",
                        message=(
                            f"Function or method '{node.name}' "
                            "is missing a docstring."
                        ),
                        line=node.lineno,
                    )
                )

    return RequirementValidationReport(
        file_path=file_path,
        issues=tuple(issues),
    )
