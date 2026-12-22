"""Structured pytest reporting for the NexCode AI Docker sandbox."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


class NexCodePytestReporter:
    """Collect individual pytest outcomes and write a bounded JSON report."""

    VERSION = 1
    MAX_REPORT_BYTES = 1_000_000

    def __init__(self, report_path: str) -> None:
        self.report_path = Path(report_path)
        self.results: dict[str, dict[str, Any]] = {}
        self.collection_error = False
        self.internal_error = False
        self.deselected_count = 0

    def pytest_runtest_logreport(self, report: Any) -> None:
        node_id = str(report.nodeid)

        if not node_id or "\x00" in node_id:
            self.internal_error = True
            return

        entry = self.results.setdefault(
            node_id,
            {
                "test_id": node_id,
                "status": "not_run",
                "duration_seconds": 0.0,
                "expected": False,
                "unexpected_pass": False,
                "failure_message": None,
            },
        )

        entry["duration_seconds"] += max(
            0.0, float(getattr(report, "duration", 0.0))
        )

        if report.failed:
            entry["status"] = (
                "error" if report.when in {"setup", "teardown"} else "failed"
            )
            entry["failure_message"] = str(
                getattr(report, "longrepr", "")
            )[:8000]

        elif report.skipped:
            was_xfail = hasattr(report, "wasxfail")
            entry["status"] = "skipped"
            entry["expected"] = was_xfail

        elif report.passed and report.when == "call":
            if hasattr(report, "wasxfail"):
                entry["status"] = "failed"
                entry["unexpected_pass"] = True
                entry["failure_message"] = "Unexpected pass (XPASS)"
            else:
                entry["status"] = "passed"

    def pytest_collectreport(self, report: Any) -> None:
        if report.failed:
            self.collection_error = True

    def pytest_deselected(self, items: list[Any]) -> None:
        self.deselected_count += len(items)

    def pytest_internalerror(self, excrepr: Any, excinfo: Any) -> None:
        self.internal_error = True

    def pytest_sessionfinish(self, session: Any, exitstatus: int) -> None:
        rows = [
            self.results[key]
            for key in sorted(self.results)
        ]

        report = {
            "version": self.VERSION,
            "tests": rows,
            "collection_error": self.collection_error,
            "internal_error": self.internal_error,
            "deselected_count": self.deselected_count,
            "exit_status": int(exitstatus),
        }

        encoded = json.dumps(
            report,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")

        if len(encoded) > self.MAX_REPORT_BYTES:
            return

        self.report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fd, temporary_path = tempfile.mkstemp(
            prefix=".nexcode-report-",
            dir=str(self.report_path.parent),
        )

        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())

            os.replace(temporary_path, self.report_path)

        finally:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def pytest_reporter_from_environment() -> NexCodePytestReporter:
    """Create the reporter using the configured container report path."""

    report_path = os.environ.get("NEXCODE_PYTEST_REPORT")

    if not report_path:
        raise RuntimeError("NEXCODE_PYTEST_REPORT is not configured")

    path = Path(report_path)

    if not path.is_absolute() or path.parent != Path("/tmp"):
        raise RuntimeError("pytest report must be located directly in /tmp")

    return NexCodePytestReporter(str(path))

def parse_pytest_report(data: bytes) -> ParsedTestOutput | None:
    """Validate and convert a structured pytest report."""

    # These dependencies are host-side only. Keeping them local lets the
    # minimal sandbox image import NexCodePytestReporter without installing
    # NexCode's execution engine or Pydantic into the container.
    from pydantic import BaseModel, ConfigDict, Field, ValidationError

    from intelligence.execution_engine.models import (
        ExecutionStatus,
        ParsedTestOutput,
        TestCaseExecutionResult,
        TestRunSummary,
    )
    from intelligence.test_engine.models import TestFramework

    class ReportTest(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)

        test_id: str = Field(min_length=1, max_length=2000)
        status: str
        duration_seconds: float = Field(ge=0, le=3600)
        expected: bool
        unexpected_pass: bool
        failure_message: str | None = Field(default=None, max_length=8000)

    class ReportPayload(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)

        version: int
        tests: list[ReportTest] = Field(max_length=10000)
        collection_error: bool
        internal_error: bool
        deselected_count: int = Field(ge=0)
        exit_status: int

    def reject_duplicate_keys(pairs):
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")

            result[key] = value

        return result

    if not isinstance(data, bytes) or not data:
        return None

    if len(data) > 1_000_000:
        return None

    try:
        raw = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )

        payload = ReportPayload.model_validate(raw)

    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        ValidationError,
        TypeError,
    ):
        return None

    if payload.version != NexCodePytestReporter.VERSION:
        return None

    if payload.internal_error:
        return None

    seen = set()
    results = []

    for row in payload.tests:
        if row.test_id in seen:
            return None

        seen.add(row.test_id)

        try:
            status = ExecutionStatus(row.status)
        except ValueError:
            return None

        if status not in {
            ExecutionStatus.PASSED,
            ExecutionStatus.FAILED,
            ExecutionStatus.ERROR,
            ExecutionStatus.SKIPPED,
            ExecutionStatus.NOT_RUN,
        }:
            return None

        results.append(
            TestCaseExecutionResult(
                test_id=row.test_id,
                status=status,
                duration_seconds=row.duration_seconds,
                failure_message=row.failure_message,
                expected=row.expected,
                unexpected_pass=row.unexpected_pass,
            )
        )

    counts = {
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "cancelled": 0,
        "not_run": 0,
    }

    for result in results:
        key = (
            "errors"
            if result.status is ExecutionStatus.ERROR
            else result.status.value
        )
        counts[key] += 1

    summary = TestRunSummary(
        total=len(results),
        **counts,
    )

    return ParsedTestOutput(
        framework=TestFramework.PYTEST,
        test_results=results,
        collection_error=payload.collection_error,
        reliable=bool(results) or payload.collection_error,
        summary=summary,
    )
