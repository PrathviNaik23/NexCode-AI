import hashlib

import pytest
from pydantic import ValidationError

from intelligence.code_generation_engine.models import (
    CodeGenerationRequest,
    CodeGenerationResult,
    FileChangeType,
    GeneratedFile,
)


def test_valid_generation_request():
    request = CodeGenerationRequest(
        task="Create a Python calculator module",
        language="python",
        target_files=["app/calculator.py"],
        constraints=["Use type hints"],
    )

    assert request.language == "python"
    assert request.target_files == ["app/calculator.py"]


@pytest.mark.parametrize(
    "path",
    [
        "../outside.py",
        "/etc/passwd",
        "app/../secret.py",
        "app//service.py",
        "app/./service.py",
        r"app\service.py",
        "",
    ],
)
def test_request_rejects_unsafe_target_paths(path):
    with pytest.raises(ValidationError):
        CodeGenerationRequest(
            task="Create a Python module",
            language="python",
            target_files=[path],
        )


def test_target_files_must_be_sorted_and_unique():
    with pytest.raises(ValidationError):
        CodeGenerationRequest(
            task="Create a Python module",
            language="python",
            target_files=["z.py", "a.py"],
        )


def test_valid_new_file():
    candidate = GeneratedFile(
        file_path="app/service.py",
        change_type=FileChangeType.CREATE,
        content="def calculate():\n    return 42\n",
    )

    assert candidate.change_type is FileChangeType.CREATE


def test_valid_modified_file_requires_original_hash():
    original = "def calculate():\n    return 10\n"
    digest = hashlib.sha256(original.encode()).hexdigest()

    candidate = GeneratedFile(
        file_path="app/service.py",
        change_type=FileChangeType.MODIFY,
        content="def calculate():\n    return 42\n",
        expected_original_sha256=digest,
    )

    assert candidate.expected_original_sha256 == digest


def test_modified_file_without_hash_is_rejected():
    with pytest.raises(ValidationError):
        GeneratedFile(
            file_path="app/service.py",
            change_type=FileChangeType.MODIFY,
            content="print('hello')\n",
        )


def test_new_file_with_original_hash_is_rejected():
    with pytest.raises(ValidationError):
        GeneratedFile(
            file_path="app/service.py",
            change_type=FileChangeType.CREATE,
            content="print('hello')\n",
            expected_original_sha256="a" * 64,
        )


def test_invalid_hash_is_rejected():
    with pytest.raises(ValidationError):
        GeneratedFile(
            file_path="app/service.py",
            change_type=FileChangeType.MODIFY,
            content="print('hello')\n",
            expected_original_sha256="invalid",
        )


def test_generated_content_with_null_byte_is_rejected():
    with pytest.raises(ValidationError):
        GeneratedFile(
            file_path="app/service.py",
            change_type=FileChangeType.CREATE,
            content="hello\x00world",
        )


def test_duplicate_candidate_paths_are_rejected():
    file_data = {
        "file_path": "app/service.py",
        "change_type": FileChangeType.CREATE,
        "content": "print('hello')\n",
    }

    with pytest.raises(ValidationError):
        CodeGenerationResult(
            summary="Create service",
            files=[
                GeneratedFile(**file_data),
                GeneratedFile(**file_data),
            ],
        )


def test_candidate_files_must_be_sorted():
    with pytest.raises(ValidationError):
        CodeGenerationResult(
            summary="Create modules",
            files=[
                GeneratedFile(
                    file_path="z.py",
                    change_type=FileChangeType.CREATE,
                    content="pass\n",
                ),
                GeneratedFile(
                    file_path="a.py",
                    change_type=FileChangeType.CREATE,
                    content="pass\n",
                ),
            ],
        )


def test_valid_generation_result():
    result = CodeGenerationResult(
        summary="Create a calculator module",
        files=[
            GeneratedFile(
                file_path="app/calculator.py",
                change_type=FileChangeType.CREATE,
                content="def add(a, b):\n    return a + b\n",
            ),
        ],
    )

    assert len(result.files) == 1
    assert result.summary == "Create a calculator module"


def test_source_context_verifies_sha256():
    from intelligence.code_generation_engine.models import SourceFileContext

    content = "def calculate():\n    return 10\n"
    digest = hashlib.sha256(content.encode()).hexdigest()

    source = SourceFileContext(
        file_path="app/service.py",
        content=content,
        sha256=digest,
    )

    assert source.sha256 == digest


def test_source_context_rejects_mismatched_hash():
    from intelligence.code_generation_engine.models import SourceFileContext

    with pytest.raises(ValidationError):
        SourceFileContext(
            file_path="app/service.py",
            content="print('hello')",
            sha256="a" * 64,
        )


def test_source_context_rejects_duplicate_paths():
    from intelligence.code_generation_engine.models import SourceFileContext

    content = "print('hello')"
    digest = hashlib.sha256(content.encode()).hexdigest()

    source = SourceFileContext(
        file_path="app/service.py",
        content=content,
        sha256=digest,
    )

    with pytest.raises(ValidationError):
        CodeGenerationRequest(
            task="Modify the existing Python service",
            language="python",
            target_files=["app/service.py"],
            source_files=[source, source],
        )


def test_source_context_must_be_in_target_files():
    from intelligence.code_generation_engine.models import SourceFileContext

    content = "print('hello')"
    digest = hashlib.sha256(content.encode()).hexdigest()

    source = SourceFileContext(
        file_path="app/service.py",
        content=content,
        sha256=digest,
    )

    with pytest.raises(ValidationError):
        CodeGenerationRequest(
            task="Modify the existing Python service",
            language="python",
            target_files=["app/other.py"],
            source_files=[source],
        )


def test_source_context_rejects_null_bytes():
    from intelligence.code_generation_engine.models import SourceFileContext

    with pytest.raises(ValidationError):
        SourceFileContext(
            file_path="app/service.py",
            content="hello\x00world",
            sha256="a" * 64,
        )


def test_source_context_rejects_oversized_content():
    from intelligence.code_generation_engine.models import SourceFileContext

    from intelligence.code_generation_engine.models import MAX_SOURCE_CONTEXT_BYTES

    content = "a" * (MAX_SOURCE_CONTEXT_BYTES + 1)
    digest = hashlib.sha256(content.encode()).hexdigest()

    with pytest.raises(ValidationError):
        SourceFileContext(
            file_path="app/service.py",
            content=content,
            sha256=digest,
        )

def test_valid_code_generation_requirements():
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    requirements = CodeGenerationRequirements(
        required_classes=["Calculator"],
        required_functions=["calculate"],
        required_methods={
            "Calculator": [
                "add",
                "subtract",
                "multiply",
                "divide",
            ]
        },
        require_module_docstring=True,
        require_class_docstrings=True,
        require_function_docstrings=True,
    )

    assert requirements.required_classes == ["Calculator"]
    assert "add" in requirements.required_methods["Calculator"]
    assert requirements.require_module_docstring is True


def test_generation_request_supports_structured_requirements():
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    request = CodeGenerationRequest(
        task="Create a Python calculator module",
        language="python",
        target_files=["calculator.py"],
        requirements=CodeGenerationRequirements(
            required_classes=["Calculator"],
            required_methods={
                "Calculator": ["add", "subtract"]
            },
        ),
    )

    assert request.requirements.required_classes == ["Calculator"]


def test_generation_request_has_empty_requirements_by_default():
    request = CodeGenerationRequest(
        task="Create a Python calculator module",
        language="python",
        target_files=["calculator.py"],
    )

    assert request.requirements.required_classes == []
    assert request.requirements.required_functions == []
    assert request.requirements.required_methods == {}


def test_requirements_reject_duplicate_classes():
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    with pytest.raises(ValidationError):
        CodeGenerationRequirements(
            required_classes=["Calculator", "Calculator"]
        )


def test_requirements_reject_invalid_class_identifier():
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    with pytest.raises(ValidationError):
        CodeGenerationRequirements(
            required_classes=["Invalid Class"]
        )


def test_requirements_reject_duplicate_methods():
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    with pytest.raises(ValidationError):
        CodeGenerationRequirements(
            required_methods={
                "Calculator": ["add", "add"]
            }
        )


def test_requirements_reject_invalid_method_identifier():
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    with pytest.raises(ValidationError):
        CodeGenerationRequirements(
            required_methods={
                "Calculator": ["invalid method"]
            }
        )