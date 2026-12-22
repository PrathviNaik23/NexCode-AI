import hashlib
import json

import pytest
from pydantic import ValidationError

from intelligence.code_generation_engine.generator import (
    generate_code,
)
from intelligence.code_generation_engine.models import (
    CodeGenerationRequest,
    CodeGenerationResult,
    SourceFileContext,
)
from intelligence.code_generation_engine.provider import (
    FakeCodeGenerationProvider,
)


def make_request():
    content = "def calculate():\n    return 10\n"
    source = SourceFileContext(
        file_path="app/service.py",
        content=content,
        sha256=hashlib.sha256(content.encode()).hexdigest(),
    )

    return CodeGenerationRequest(
        task="Improve the calculation function",
        language="python",
        target_files=["app/new_service.py", "app/service.py"],
        source_files=[source],
        constraints=["Preserve existing behavior"],
    )


def make_modify_response(request):
    source = request.source_files[0]

    return {
        "summary": "Improve the calculation function.",
        "files": [
            {
                "file_path": source.file_path,
                "change_type": "modify",
                "content": "def calculate():\n    return 20\n",
                "expected_original_sha256": source.sha256,
            }
        ],
    }


def make_create_response():
    return {
        "summary": "Create a new service module.",
        "files": [
            {
                "file_path": "app/new_service.py",
                "change_type": "create",
                "content": "def calculate():\n    return 20\n",
                "expected_original_sha256": None,
            }
        ],
    }


def test_generate_code_returns_valid_candidate():
    request = make_request()
    provider = FakeCodeGenerationProvider(make_modify_response(request))

    result = generate_code(request, provider)

    assert isinstance(result, CodeGenerationResult)
    assert result.files[0].file_path == "app/service.py"
    assert provider.calls == 1


def test_generate_code_accepts_new_file():
    request = make_request()
    provider = FakeCodeGenerationProvider(make_create_response())

    result = generate_code(request, provider)

    assert result.files[0].change_type.value == "create"
    assert result.files[0].expected_original_sha256 is None


def test_generate_code_rejects_path_outside_allowlist():
    request = make_request()
    response = make_create_response()
    response["files"][0]["file_path"] = "outside/secret.py"

    provider = FakeCodeGenerationProvider(response)

    with pytest.raises(ValueError, match="outside the target_files allowlist"):
        generate_code(request, provider)


def test_generate_code_rejects_modify_without_source_context():
    request = make_request()
    response = make_create_response()
    response["files"][0].update({
        "file_path": "app/new_service.py",
        "change_type": "modify",
        "expected_original_sha256": "a" * 64,
    })

    provider = FakeCodeGenerationProvider(response)

    with pytest.raises(ValueError, match="without supplied source context"):
        generate_code(request, provider)


def test_generate_code_rejects_create_for_existing_source_file():
    request = make_request()
    response = make_create_response()
    response["files"][0].update({
        "file_path": "app/service.py",
        "change_type": "create",
    })

    provider = FakeCodeGenerationProvider(response)

    with pytest.raises(ValueError, match="already exists in source context"):
        generate_code(request, provider)


def test_generate_code_rejects_incorrect_original_hash():
    request = make_request()
    response = make_modify_response(request)
    response["files"][0]["expected_original_sha256"] = "a" * 64

    provider = FakeCodeGenerationProvider(response)

    with pytest.raises(ValueError, match="does not match trusted source context"):
        generate_code(request, provider)


def test_generate_code_rejects_invalid_json():
    provider = FakeCodeGenerationProvider("{invalid json")

    with pytest.raises(ValueError, match="invalid JSON"):
        generate_code(make_request(), provider)


def test_generate_code_rejects_duplicate_json_keys():
    response = """
    {
        "summary": "First summary",
        "summary": "Second summary",
        "files": [{
            "file_path": "app/new_service.py",
            "change_type": "create",
            "content": "print('hello')",
            "expected_original_sha256": null
        }]
    }
    """

    provider = FakeCodeGenerationProvider(response)

    with pytest.raises(ValueError, match="invalid JSON"):
        generate_code(make_request(), provider)


def test_generate_code_rejects_invalid_response_schema():
    provider = FakeCodeGenerationProvider({
        "summary": "Invalid response",
        "files": [],
        "unexpected": "field",
    })

    with pytest.raises(ValueError, match="does not match"):
        generate_code(make_request(), provider)


def test_generate_code_rejects_non_object_response():
    provider = FakeCodeGenerationProvider(["not", "an", "object"])

    with pytest.raises(ValueError, match="JSON object"):
        generate_code(make_request(), provider)


def test_generate_code_rejects_empty_target_allowlist():
    request = make_request().model_copy(update={"target_files": []})
    provider = FakeCodeGenerationProvider(make_create_response())

    with pytest.raises(ValueError, match="target_files allowlist"):
        generate_code(request, provider)

    assert provider.calls == 0


def test_generate_code_does_not_modify_original_file(tmp_path):
    request = make_request()
    original_file = tmp_path / "app" / "service.py"
    original_file.parent.mkdir(parents=True)
    original_content = "original repository content\n"
    original_file.write_text(original_content, encoding="utf-8")

    provider = FakeCodeGenerationProvider(make_modify_response(request))

    result = generate_code(request, provider)

    assert result.files[0].content != original_content
    assert original_file.read_text(encoding="utf-8") == original_content


def test_generate_code_rejects_wrong_request_type():
    provider = FakeCodeGenerationProvider(make_create_response())

    with pytest.raises(TypeError, match="CodeGenerationRequest"):
        generate_code({"task": "invalid"}, provider)

    assert provider.calls == 0


def test_generate_code_with_quality_returns_candidate_and_report():
    from intelligence.code_generation_engine.generator import (
        generate_code_with_quality,
    )

    request = make_request()

    response = {
        "summary": "Generate a calculator.",
        "files": [
            {
                "file_path": "app/service.py",
                "change_type": "modify",
                "content": (
                    '"""Calculator module."""\n'
                    "def calculate(a, b):\n"
                    "    return a + b\n"
                ),
                "expected_original_sha256": request.source_files[0].sha256,
            }
        ],
    }

    provider = FakeCodeGenerationProvider(response)

    result = generate_code_with_quality(request, provider)

    assert result.candidate.summary == "Generate a calculator."
    assert len(result.quality_report.files) == 1
    assert result.quality_report.total_warnings > 0
    assert provider.calls == 1


def test_generate_code_with_quality_detects_clean_code():
    from intelligence.code_generation_engine.generator import (
        generate_code_with_quality,
    )

    request = make_request()

    response = {
        "summary": "Generate clean code.",
        "files": [
            {
                "file_path": "app/service.py",
                "change_type": "modify",
                "content": (
                    '"""Calculator module."""\n'
                    "def calculate(a: int, b: int) -> int:\n"
                    '    """Calculate the sum."""\n'
                    "    return a + b\n"
                ),
                "expected_original_sha256": request.source_files[0].sha256,
            }
        ],
    }

    provider = FakeCodeGenerationProvider(response)

    result = generate_code_with_quality(request, provider)

    assert result.quality_report.is_valid
    assert result.quality_report.total_issues == 0


def test_generate_code_with_quality_does_not_call_provider_twice():
    from intelligence.code_generation_engine.generator import (
        generate_code_with_quality,
    )

    request = make_request()
    provider = FakeCodeGenerationProvider(make_modify_response(request))

    generate_code_with_quality(request, provider)

    assert provider.calls == 1


def test_generate_code_removes_complete_markdown_fence():
    response = make_create_response()
    response["files"][0]["content"] = (
        "```python\n"
        '"""Calculator module."""\n'
        "def calculate() -> int:\n"
        '    """Return the calculated value."""\n'
        "    return 20\n"
        "```"
    )

    provider = FakeCodeGenerationProvider(response)

    result = generate_code(make_request(), provider)

    content = result.files[0].content

    assert content.startswith('"""Calculator module."""')
    assert "```python" not in content
    assert content.rstrip().endswith("return 20")


def test_generate_code_accepts_valid_python_without_markdown():
    response = make_create_response()
    response["files"][0]["content"] = (
        '"""Calculator module."""\n'
        "def calculate() -> int:\n"
        '    """Return the calculated value."""\n'
        "    return 20\n"
    )

    provider = FakeCodeGenerationProvider(response)

    result = generate_code(make_request(), provider)

    assert "def calculate()" in result.files[0].content


def test_generate_code_rejects_invalid_python_syntax():
    response = make_create_response()
    response["files"][0]["content"] = "def calculate(:\n    return 20\n"

    provider = FakeCodeGenerationProvider(response)

    with pytest.raises(ValueError, match="invalid syntax"):
        generate_code(make_request(), provider)


def test_generate_code_rejects_malformed_markdown_fence():
    response = make_create_response()
    response["files"][0]["content"] = (
        "```python\n"
        "def calculate() -> int:\n"
        "    return 20\n"
    )

    provider = FakeCodeGenerationProvider(response)

    with pytest.raises(ValueError, match="malformed Markdown fence"):
        generate_code(make_request(), provider)


def test_generate_code_with_quality_detects_missing_required_class():
    from intelligence.code_generation_engine.generator import (
        generate_code_with_quality,
    )
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    request = make_request().model_copy(
        update={
            "requirements": CodeGenerationRequirements(
                required_classes=["Calculator"],
            )
        }
    )

    response = make_create_response()
    response["files"][0]["content"] = (
        '"""Calculator module."""\n'
        "def add(a: int, b: int) -> int:\n"
        '    """Add two numbers."""\n'
        "    return a + b\n"
    )

    provider = FakeCodeGenerationProvider(response)

    result = generate_code_with_quality(request, provider)

    assert not result.requirements_valid
    assert any(
        issue.code == "MISSING_REQUIRED_CLASS"
        for report in result.requirement_reports
        for issue in report.issues
    )


def test_generate_code_with_quality_accepts_required_class():
    from intelligence.code_generation_engine.generator import (
        generate_code_with_quality,
    )
    from intelligence.code_generation_engine.models import (
        CodeGenerationRequirements,
    )

    request = make_request().model_copy(
        update={
            "requirements": CodeGenerationRequirements(
                required_classes=["Calculator"],
                required_methods={
                    "Calculator": ["add", "subtract"],
                },
                require_module_docstring=True,
                require_class_docstrings=True,
                require_function_docstrings=True,
            )
        }
    )

    response = make_create_response()
    response["files"][0]["content"] = (
        '"""Calculator module."""\n'
        "class Calculator:\n"
        '    """Perform calculations."""\n'
        "    def add(self, a: int, b: int) -> int:\n"
        '        """Add two numbers."""\n'
        "        return a + b\n"
        "    def subtract(self, a: int, b: int) -> int:\n"
        '        """Subtract two numbers."""\n'
        "        return a - b\n"
    )

    provider = FakeCodeGenerationProvider(response)

    result = generate_code_with_quality(request, provider)

    assert result.requirements_valid
    assert len(result.requirement_reports) == 1
    assert result.requirement_reports[0].is_valid
