
import pytest

from intelligence.code_generation_engine.models import (
    CodeGenerationRequirements,
)
from intelligence.code_generation_engine.requirements_validator import (
    validate_python_requirements,
)


def test_valid_calculator_requirements():
    source = '''"""Calculator module."""

class Calculator:
    """Perform basic arithmetic."""

    def add(self, a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    def subtract(self, a: int, b: int) -> int:
        """Subtract two numbers."""
        return a - b

    def multiply(self, a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b

    def divide(self, a: float, b: float) -> float:
        """Divide two numbers."""
        if b == 0:
            raise ValueError("Division by zero")
        return a / b
'''

    requirements = CodeGenerationRequirements(
        required_classes=["Calculator"],
        required_methods={
            "Calculator": ["add", "subtract", "multiply", "divide"]
        },
        require_module_docstring=True,
        require_class_docstrings=True,
        require_function_docstrings=True,
    )

    report = validate_python_requirements(
        source,
        "calculator.py",
        requirements,
    )

    assert report.is_valid
    assert report.issues == ()


def test_missing_required_class_is_detected():
    requirements = CodeGenerationRequirements(
        required_classes=["Calculator"]
    )

    report = validate_python_requirements(
        "def calculate():\n    return 10\n",
        "calculator.py",
        requirements,
    )

    assert not report.is_valid
    assert any(
        issue.code == "MISSING_REQUIRED_CLASS"
        for issue in report.issues
    )


def test_missing_required_function_is_detected():
    requirements = CodeGenerationRequirements(
        required_functions=["calculate"]
    )

    report = validate_python_requirements(
        "def add(a, b):\n    return a + b\n",
        "calculator.py",
        requirements,
    )

    assert not report.is_valid
    assert any(
        issue.code == "MISSING_REQUIRED_FUNCTION"
        for issue in report.issues
    )


def test_missing_required_method_is_detected():
    requirements = CodeGenerationRequirements(
        required_classes=["Calculator"],
        required_methods={
            "Calculator": ["add", "subtract"]
        },
    )

    source = """
class Calculator:
    def add(self, a, b):
        return a + b
"""

    report = validate_python_requirements(
        source,
        "calculator.py",
        requirements,
    )

    assert not report.is_valid
    assert any(
        issue.code == "MISSING_REQUIRED_METHOD"
        for issue in report.issues
    )


def test_missing_module_docstring_is_detected():
    requirements = CodeGenerationRequirements(
        require_module_docstring=True
    )

    report = validate_python_requirements(
        "def calculate():\n    return 10\n",
        "calculator.py",
        requirements,
    )

    assert any(
        issue.code == "MISSING_MODULE_DOCSTRING"
        for issue in report.issues
    )


def test_missing_class_docstring_is_detected():
    requirements = CodeGenerationRequirements(
        required_classes=["Calculator"],
        require_class_docstrings=True,
    )

    report = validate_python_requirements(
        "class Calculator:\n    pass\n",
        "calculator.py",
        requirements,
    )

    assert any(
        issue.code == "MISSING_CLASS_DOCSTRING"
        for issue in report.issues
    )


def test_missing_method_docstring_is_detected():
    requirements = CodeGenerationRequirements(
        required_classes=["Calculator"],
        required_methods={"Calculator": ["add"]},
        require_function_docstrings=True,
    )

    source = """
class Calculator:
    def add(self, a, b):
        return a + b
"""

    report = validate_python_requirements(
        source,
        "calculator.py",
        requirements,
    )

    assert any(
        issue.code == "MISSING_FUNCTION_DOCSTRING"
        for issue in report.issues
    )


def test_invalid_python_syntax_is_detected():
    requirements = CodeGenerationRequirements(
        required_classes=["Calculator"]
    )

    report = validate_python_requirements(
        "class Calculator(:\n    pass\n",
        "calculator.py",
        requirements,
    )

    assert not report.is_valid
    assert report.issues[0].code == "SYNTAX_ERROR"


def test_wrong_source_type_is_rejected():
    requirements = CodeGenerationRequirements()

    with pytest.raises(TypeError):
        validate_python_requirements(
            123,
            "calculator.py",
            requirements,
        )


def test_wrong_requirements_type_is_rejected():
    with pytest.raises(TypeError):
        validate_python_requirements(
            "print('hello')",
            "calculator.py",
            {},
        )
