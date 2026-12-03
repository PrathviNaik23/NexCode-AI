"""Dependency-aware execution of the deterministic intelligence stages."""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, JsonValue

from .context import PipelineContext
from .errors import PipelineRequestError
from .models import (
    PipelineIssue, PipelineReport, PipelineRequest, PipelineStage, PipelineStatus,
    PipelineSummary, StageError, StageResult, StageStatus,
)
from .stages import STAGE_DEFINITIONS, StageOutcome, StageSkipped


def run_pipeline(request: PipelineRequest) -> PipelineReport:
    """Run stages in declared dependency order and return a serializable report."""
    if not isinstance(request, PipelineRequest):
        raise PipelineRequestError("request must be a PipelineRequest")
    try:
        context = PipelineContext(request)
    except (TypeError, ValueError, OSError) as error:
        raise PipelineRequestError("pipeline context could not be initialized") from error

    errors: list[PipelineIssue] = []
    warnings: list[PipelineIssue] = []
    fatal_failure = False
    for definition in STAGE_DEFINITIONS:
        stage = definition.stage
        if fatal_failure:
            context.record_stage(StageResult(
                stage=stage, status=StageStatus.SKIPPED,
                reason="A fatal repository scan prerequisite failed.",
            ))
            continue
        missing = [name for name in definition.requires if getattr(context, name, None) is None]
        if missing:
            context.record_stage(StageResult(
                stage=stage, status=StageStatus.SKIPPED,
                reason=f"Required pipeline data is unavailable: {', '.join(missing)}.",
            ))
            continue

        context.record_stage(StageResult(stage=stage, status=StageStatus.RUNNING))
        try:
            outcome = definition.handler(context)
            if not isinstance(outcome, StageOutcome):
                raise TypeError("stage handler did not return StageOutcome")
            output = _json_value(outcome.output)
            result = StageResult(
                stage=stage, status=StageStatus.COMPLETED, output=output,
                metadata=dict(sorted(outcome.metadata.items())),
            )
            context.record_stage(result)
            warnings.extend(PipelineIssue(stage=stage, code=code, message=_safe_message(message))
                            for code, message in outcome.warnings)
        except StageSkipped as skipped:
            context.record_stage(StageResult(
                stage=stage, status=StageStatus.SKIPPED,
                reason=_safe_message(str(skipped)) or "Stage was not applicable.",
            ))
        except Exception as error:
            stage_error = StageError(code=type(error).__name__, message=_safe_message(str(error)) or "Stage failed.")
            context.record_stage(StageResult(stage=stage, status=StageStatus.FAILED, error=stage_error))
            errors.append(PipelineIssue(stage=stage, code=stage_error.code, message=stage_error.message))
            if definition.fatal:
                fatal_failure = True

    stage_results = context.stage_results
    completed = sum(result.status is StageStatus.COMPLETED for result in stage_results)
    failed = sum(result.status is StageStatus.FAILED for result in stage_results)
    skipped = sum(result.status is StageStatus.SKIPPED for result in stage_results)
    status = (PipelineStatus.FAILED if fatal_failure else
              PipelineStatus.COMPLETED_WITH_ERRORS if failed else PipelineStatus.COMPLETED)
    return PipelineReport(
        repository=context.repository,
        repository_root=str(context.repository_root),
        status=status,
        stages=stage_results,
        summary=PipelineSummary(total_stages=len(stage_results), completed=completed,
                                failed=failed, skipped=skipped),
        errors=sorted(errors, key=lambda item: (item.stage.value, item.code, item.message)),
        warnings=sorted(warnings, key=lambda item: (item.stage.value, item.code, item.message)),
    )


def _json_value(value: Any) -> JsonValue:
    """Convert only known Pydantic/JSON values; reject internal runtime objects."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("stage output mapping keys must be strings")
        return {key: _json_value(item) for key, item in sorted(value.items())}
    raise TypeError(f"stage output contains non-serializable value: {type(value).__name__}")


def _safe_message(message: str) -> str:
    """Keep a bounded single-line diagnostic without exposing exception tracebacks."""
    value = re.sub(r"[\r\n\x00-\x1f]+", " ", message).strip()
    return value[:500]
