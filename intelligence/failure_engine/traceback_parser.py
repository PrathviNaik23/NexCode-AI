"""Best-effort, non-executing parser for common Python traceback text."""
from __future__ import annotations

import re

from .models import FailureConfidence, TracebackFrame, TracebackInfo

_FRAME = re.compile(r'^\s*File ["\'](.+?)["\'], line (\d+)(?:, in (.*))?\s*$')
_EXCEPTION = re.compile(r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?::(?:\s(.*))?)?$")
_SENSITIVE_NAME = re.compile(r"(?i)(password|passwd|secret|token|api[_-]?key|credential|private[_-]?key)\s*[:=]")
_SENSITIVE_VALUE = re.compile(r"(?i)(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
_QUOTED_TEXT = re.compile(r"(?s)(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')")


def parse_traceback(raw_traceback: str) -> TracebackInfo:
    """Parse frames and the final exception line without interpreting source."""
    if not isinstance(raw_traceback, str):
        raise TypeError("raw_traceback must be a string")
    lines = raw_traceback.splitlines()
    frames: list[TracebackFrame] = []
    for index, line in enumerate(lines):
        match = _FRAME.match(line)
        if not match:
            continue
        path, number, function = match.groups()
        code = None
        if index + 1 < len(lines):
            candidate = lines[index + 1]
            if candidate.startswith("    ") and not candidate.lstrip().startswith(("File ", "^") ):
                code = _safe_source_line(candidate.strip())
        frames.append(TracebackFrame(
            file_path=path, line_number=int(number), function_name=function or None,
            code_line=code,
        ))
    exception_type = None
    exception_message = None
    for line in reversed(lines):
        if line[:1].isspace():
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith(("During handling of the above", "The above exception was")):
            continue
        match = _EXCEPTION.match(stripped)
        if match and (frames or "Traceback (most recent call last):" in raw_traceback or stripped.endswith(("Error", "Exception"))):
            exception_type, exception_message = match.groups()
        break
    has_header = "Traceback (most recent call last):" in raw_traceback
    if frames and exception_type and (has_header or any("SyntaxError" in line for line in lines)):
        confidence = FailureConfidence.HIGH
    elif frames:
        confidence = FailureConfidence.MEDIUM
    else:
        confidence = FailureConfidence.LOW
    return TracebackInfo(
        exception_type=exception_type, exception_message=exception_message,
        frames=frames, raw_traceback=raw_traceback, parser_confidence=confidence,
    )


def _safe_source_line(line: str) -> str:
    """Avoid copying common credential assignments or literal values to frames."""
    if _SENSITIVE_NAME.search(line) or _SENSITIVE_VALUE.search(line):
        return "[source line redacted]"
    return _QUOTED_TEXT.sub("'<redacted>'", line)[:240]
