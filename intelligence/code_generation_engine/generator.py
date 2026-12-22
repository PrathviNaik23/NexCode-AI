"""Safe orchestration for AI-generated code candidates."""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from .models import (
    CodeGenerationRequest,
    CodeGenerationResult,
    FileChangeType,
)
from .prompt import build_code_generation_prompt
from .provider import CodeGenerationProvider
from .quality import (
    CandidateQualityReport,
    analyze_candidate_quality,
)
from .requirements_validator import (
    RequirementValidationReport,
    validate_python_requirements,
)

MAX_PROVIDER_RESPONSE_BYTES = 6_000_000

_FENCED_SOURCE_PATTERN = re.compile(
    r"\A```(?:python|py)?[ \t]*\r?\n"
    r"(?P<source>[\s\S]*?)"
    r"\r?\n```[ \t]*\Z",
    re.IGNORECASE,
)


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Reject duplicate keys instead of silently accepting ambiguous JSON."""
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value

    return result


def _parse_provider_response(
    response: CodeGenerationResult | str | dict,
) -> CodeGenerationResult:
    """Parse and strictly validate a provider response."""

    if isinstance(response, CodeGenerationResult):
        return response

    if isinstance(response, str):
        if len(response.encode("utf-8")) > MAX_PROVIDER_RESPONSE_BYTES:
            raise ValueError("provider response exceeds the size limit")

        try:
            payload = json.loads(
                response,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError("provider returned invalid JSON") from exc

    elif isinstance(response, dict):
        try:
            encoded = json.dumps(
                response,
                ensure_ascii=True,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "provider returned an invalid response object"
            ) from exc

        if len(encoded) > MAX_PROVIDER_RESPONSE_BYTES:
            raise ValueError("provider response exceeds the size limit")

        payload = response

    else:
        raise ValueError("provider response must be a JSON object")

    if not isinstance(payload, dict):
        raise ValueError("provider response must be a JSON object")

    # JSON represents enum values as strings. Convert only the known enum
    # field explicitly, keeping strict validation enabled for every model.
    normalized = dict(payload)
    raw_files = normalized.get("files")

    if isinstance(raw_files, list):
        normalized_files = []

        for item in raw_files:
            if not isinstance(item, dict):
                normalized_files.append(item)
                continue

            normalized_item = dict(item)
            change_type = normalized_item.get("change_type")

            if isinstance(change_type, str):
                try:
                    normalized_item["change_type"] = FileChangeType(
                        change_type
                    )
                except ValueError:
                    pass

            normalized_files.append(normalized_item)

        normalized["files"] = normalized_files

    try:
        return CodeGenerationResult.model_validate(normalized)
    except ValidationError as exc:
        raise ValueError(
            "provider response does not match the code-generation schema"
        ) from exc


def _normalize_python_source(
    source: str,
    file_path: str,
) -> str:
    """Normalize a complete Markdown code fence and validate Python syntax."""

    match = _FENCED_SOURCE_PATTERN.fullmatch(source)

    if match is not None:
        source = match.group("source")

    elif source.startswith("```") or source.rstrip().endswith("```"):
        raise ValueError(
            f"generated source contains a malformed Markdown fence: {file_path}"
        )

    try:
        ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        raise ValueError(
            f"generated Python source has invalid syntax in {file_path} "
            f"at line {exc.lineno}: {exc.msg}"
        ) from exc

    return source


def _validate_and_normalize_candidate(
    candidate: CodeGenerationResult,
    language: str,
) -> CodeGenerationResult:
    """Normalize and validate generated source before returning a candidate."""

    if language.strip().lower() not in {"python", "py"}:
        return candidate

    normalized_files = []

    for generated_file in candidate.files:
        normalized_source = _normalize_python_source(
            generated_file.content,
            generated_file.file_path,
        )

        normalized_files.append(
            generated_file.model_copy(
                update={"content": normalized_source}
            )
        )

    return CodeGenerationResult.model_validate(
        {
            "summary": candidate.summary,
            "files": normalized_files,
        }
    )


def _validate_candidate_against_request(
    candidate: CodeGenerationResult,
    request: CodeGenerationRequest,
) -> None:
    """Verify generated files against the trusted request context."""

    if not request.target_files:
        raise ValueError(
            "code generation requires an explicit target_files allowlist"
        )

    allowed_paths = set(request.target_files)
    source_by_path = {
        source.file_path: source
        for source in request.source_files
    }

    for generated_file in candidate.files:
        path = generated_file.file_path

        if path not in allowed_paths:
            raise ValueError(
                f"generated file is outside the target_files allowlist: {path}"
            )

        source = source_by_path.get(path)

        if generated_file.change_type is FileChangeType.CREATE:
            if source is not None:
                raise ValueError(
                    f"cannot create a file that already exists "
                    f"in source context: {path}"
                )

            if generated_file.expected_original_sha256 is not None:
                raise ValueError(
                    f"new file must not include an original hash: {path}"
                )

        elif generated_file.change_type is FileChangeType.MODIFY:
            if source is None:
                raise ValueError(
                    f"cannot modify a file without supplied "
                    f"source context: {path}"
                )

            if generated_file.expected_original_sha256 != source.sha256:
                raise ValueError(
                    f"original content hash does not match "
                    f"trusted source context: {path}"
                )


def generate_code(
    request: CodeGenerationRequest,
    provider: CodeGenerationProvider,
) -> CodeGenerationResult:
    """Generate a validated code candidate without modifying repository files."""

    if not isinstance(request, CodeGenerationRequest):
        raise TypeError("request must be a CodeGenerationRequest")

    prompt = build_code_generation_prompt(request)

    response = provider.generate_code(request, prompt)
    candidate = _parse_provider_response(response)

    # Validate trusted target paths and source hashes before processing content.
    _validate_candidate_against_request(candidate, request)

    # Normalize Markdown wrappers and reject invalid Python syntax.
    candidate = _validate_and_normalize_candidate(
        candidate,
        request.language,
    )

    return candidate


@dataclass(frozen=True)
class CodeGenerationAnalysis:
    """Generated candidate and its quality and requirement reports."""

    candidate: CodeGenerationResult
    quality_report: CandidateQualityReport
    requirement_reports: tuple[RequirementValidationReport, ...]

    @property
    def requirements_valid(self) -> bool:
        """Return whether all structured requirements are satisfied."""
        return all(report.is_valid for report in self.requirement_reports)


def generate_code_with_quality(
    request: CodeGenerationRequest,
    provider: CodeGenerationProvider,
) -> CodeGenerationAnalysis:
    """Generate, validate, and analyze a code candidate."""

    candidate = generate_code(request, provider)

    quality_report = analyze_candidate_quality(
        candidate,
        request.language,
    )

    requirement_reports = ()

    if request.language.strip().lower() in {"python", "py"}:
        requirement_reports = tuple(
            validate_python_requirements(
                source=file.content,
                file_path=file.file_path,
                requirements=request.requirements,
            )
            for file in candidate.files
        )

    return CodeGenerationAnalysis(
        candidate=candidate,
        quality_report=quality_report,
        requirement_reports=requirement_reports,
    )