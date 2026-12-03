"""Conservative best-effort parsers for common pytest and unittest text output."""
from __future__ import annotations

import re

from intelligence.test_engine.models import TestFramework
from .models import ExecutionStatus, ParsedTestOutput, TestCaseExecutionResult, TestRunSummary

_PYTEST_LINE = re.compile(r"^(\S+\.py::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?:\s|$)")
_UNIT_LINE = re.compile(r"^(.+?)\s+\.\.\.\s+(ok|FAIL|ERROR|skipped(?:\s+.+)?)\s*$", re.I)


def parse_test_output(framework: TestFramework, stdout: str, stderr: str = "") -> ParsedTestOutput:
    """Extract only individual results explicitly named in common text formats."""
    if not isinstance(framework, TestFramework) or not isinstance(stdout, str) or not isinstance(stderr, str):
        raise TypeError("framework, stdout, and stderr must use their declared types")
    rows: list[TestCaseExecutionResult] = []
    collection = bool(re.search(r"(ERROR collecting|ImportError while importing|unittest.loader._FailedTest)", stdout + "\n" + stderr, re.I))
    if framework is TestFramework.PYTEST:
        for line in stdout.splitlines():
            match = _PYTEST_LINE.match(line.strip())
            if not match:
                continue
            name, mark = match.groups()
            status = {"PASSED": ExecutionStatus.PASSED, "FAILED": ExecutionStatus.FAILED,
                      "ERROR": ExecutionStatus.ERROR, "SKIPPED": ExecutionStatus.SKIPPED,
                      "XFAIL": ExecutionStatus.SKIPPED, "XPASS": ExecutionStatus.FAILED}[mark]
            rows.append(TestCaseExecutionResult(test_id=name, status=status, expected=mark == "XFAIL",
                                                unexpected_pass=mark == "XPASS"))
    elif framework is TestFramework.UNITTEST:
        for line in stdout.splitlines():
            match = _UNIT_LINE.match(line.strip())
            if not match:
                continue
            name, mark = match.groups()
            lower = mark.lower()
            status = ExecutionStatus.PASSED if lower == "ok" else ExecutionStatus.SKIPPED if lower.startswith("skipped") else ExecutionStatus.ERROR if lower == "error" else ExecutionStatus.FAILED
            rows.append(TestCaseExecutionResult(test_id=name, status=status))
    rows = _unique_rows(rows)
    counts = {key: 0 for key in ("passed", "failed", "errors", "skipped", "cancelled", "not_run")}
    for row in rows:
        key = "errors" if row.status is ExecutionStatus.ERROR else row.status.value
        if key in counts:
            counts[key] += 1
    if framework is TestFramework.PYTEST:
        aggregate = _pytest_counts(stdout + "\n" + stderr)
        if aggregate is not None:
            counts.update(aggregate)
    elif framework is TestFramework.UNITTEST:
        aggregate = _unittest_counts(stdout + "\n" + stderr)
        if aggregate is not None:
            counts.update(aggregate)
    total = sum(counts.values()) if not rows else len(rows)
    return ParsedTestOutput(framework=framework, test_results=rows, collection_error=collection,
                            reliable=bool(rows) or collection or total > 0,
                            summary=TestRunSummary(total=total, **counts))


def _unique_rows(rows: list[TestCaseExecutionResult]) -> list[TestCaseExecutionResult]:
    by_id = {row.test_id: row for row in rows}
    return [by_id[key] for key in sorted(by_id)]


def _pytest_counts(output: str) -> dict[str, int] | None:
    matches = re.findall(r"(?<![\w])(?:(\d+)\s+)?(passed|failed|error|errors|skipped|xfailed|xpassed|deselected)(?=[,\s]|$)", output)
    if not matches:
        return None
    counts = {key: 0 for key in ("passed", "failed", "errors", "skipped", "cancelled", "not_run")}
    for amount, label in matches:
        key = {"error": "errors", "errors": "errors", "xfailed": "skipped", "xpassed": "failed", "deselected": "not_run"}.get(label, label)
        counts[key] += int(amount or 1)
    return counts


def _unittest_counts(output: str) -> dict[str, int] | None:
    ran = re.search(r"Ran\s+(\d+)\s+tests?", output)
    if not ran:
        return None
    total = int(ran.group(1))
    footer = output[ran.end():]
    fields = {name: int(value) for name, value in re.findall(r"(failures|errors|skipped|expected failures|unexpected successes)=(\d+)", footer)}
    failures = fields.get("failures", 0) + fields.get("unexpected successes", 0)
    errors = fields.get("errors", 0)
    skipped = fields.get("skipped", 0) + fields.get("expected failures", 0)
    return {"passed": max(0, total - failures - errors - skipped), "failed": failures,
            "errors": errors, "skipped": skipped, "cancelled": 0, "not_run": 0}
