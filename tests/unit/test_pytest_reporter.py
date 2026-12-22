import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from sandbox.pytest_reporter import NexCodePytestReporter


def test_runtime_reporter_import_does_not_require_host_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; sys.path.insert(0, 'sandbox'); import pytest_reporter",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def make_report(
    nodeid,
    *,
    outcome="passed",
    when="call",
    duration=0.01,
    wasxfail=None,
    longrepr="",
):
    report = SimpleNamespace(
        nodeid=nodeid,
        outcome=outcome,
        when=when,
        duration=duration,
        longrepr=longrepr,
    )

    if wasxfail is not None:
        report.wasxfail = wasxfail

    report.passed = outcome == "passed"
    report.failed = outcome == "failed"
    report.skipped = outcome == "skipped"

    return report


def test_reporter_records_passed_test(tmp_path):
    path = tmp_path / "report.json"
    reporter = NexCodePytestReporter(str(path))

    reporter.pytest_runtest_logreport(
        make_report("tests/test_sample.py::test_ok")
    )

    reporter.pytest_sessionfinish(None, 0)

    data = json.loads(path.read_text())

    assert data["version"] == 1
    assert data["tests"][0]["test_id"] == "tests/test_sample.py::test_ok"
    assert data["tests"][0]["status"] == "passed"


def test_reporter_records_failed_test(tmp_path):
    path = tmp_path / "report.json"
    reporter = NexCodePytestReporter(str(path))

    reporter.pytest_runtest_logreport(
        make_report(
            "tests/test_sample.py::test_bad",
            outcome="failed",
            longrepr="AssertionError",
        )
    )

    reporter.pytest_sessionfinish(None, 1)

    data = json.loads(path.read_text())

    assert data["tests"][0]["status"] == "failed"
    assert "AssertionError" in data["tests"][0]["failure_message"]


def test_reporter_records_expected_failure(tmp_path):
    path = tmp_path / "report.json"
    reporter = NexCodePytestReporter(str(path))

    reporter.pytest_runtest_logreport(
        make_report(
            "tests/test_sample.py::test_xfail",
            outcome="skipped",
            wasxfail="expected failure",
        )
    )

    reporter.pytest_sessionfinish(None, 0)

    row = json.loads(path.read_text())["tests"][0]

    assert row["status"] == "skipped"
    assert row["expected"] is True


def test_reporter_records_unexpected_pass(tmp_path):
    path = tmp_path / "report.json"
    reporter = NexCodePytestReporter(str(path))

    reporter.pytest_runtest_logreport(
        make_report(
            "tests/test_sample.py::test_xpass",
            outcome="passed",
            wasxfail="unexpected pass",
        )
    )

    reporter.pytest_sessionfinish(None, 1)

    row = json.loads(path.read_text())["tests"][0]

    assert row["status"] == "failed"
    assert row["unexpected_pass"] is True


def test_reporter_records_collection_error(tmp_path):
    path = tmp_path / "report.json"
    reporter = NexCodePytestReporter(str(path))

    reporter.pytest_collectreport(
        SimpleNamespace(failed=True)
    )

    reporter.pytest_sessionfinish(None, 2)

    data = json.loads(path.read_text())

    assert data["collection_error"] is True


def test_reporter_sorts_test_ids(tmp_path):
    path = tmp_path / "report.json"
    reporter = NexCodePytestReporter(str(path))

    reporter.pytest_runtest_logreport(
        make_report("tests/test_b.py::test_b")
    )
    reporter.pytest_runtest_logreport(
        make_report("tests/test_a.py::test_a")
    )

    reporter.pytest_sessionfinish(None, 0)

    rows = json.loads(path.read_text())["tests"]

    assert [row["test_id"] for row in rows] == [
        "tests/test_a.py::test_a",
        "tests/test_b.py::test_b",
    ]

import json

from sandbox.pytest_reporter import parse_pytest_report


def make_payload():
    return {
        "version": 1,
        "tests": [
            {
                "test_id": "tests/test_sample.py::test_ok",
                "status": "passed",
                "duration_seconds": 0.02,
                "expected": False,
                "unexpected_pass": False,
                "failure_message": None,
            }
        ],
        "collection_error": False,
        "internal_error": False,
        "deselected_count": 0,
        "exit_status": 0,
    }


def test_parse_valid_structured_report():
    result = parse_pytest_report(
        json.dumps(make_payload()).encode()
    )

    assert result is not None
    assert result.summary.passed == 1
    assert result.test_results[0].test_id == (
        "tests/test_sample.py::test_ok"
    )


def test_parse_rejects_duplicate_test_ids():
    payload = make_payload()
    payload["tests"].append(payload["tests"][0].copy())

    result = parse_pytest_report(json.dumps(payload).encode())

    assert result is None


def test_parse_rejects_duplicate_json_keys():
    raw = (
        b'{"version":1,"version":1,"tests":[],'
        b'"collection_error":false,"internal_error":false,'
        b'"deselected_count":0,"exit_status":0}'
    )

    assert parse_pytest_report(raw) is None


def test_parse_rejects_unsupported_version():
    payload = make_payload()
    payload["version"] = 99

    assert parse_pytest_report(json.dumps(payload).encode()) is None


def test_parse_rejects_unknown_status():
    payload = make_payload()
    payload["tests"][0]["status"] = "unknown"

    assert parse_pytest_report(json.dumps(payload).encode()) is None


def test_parse_rejects_internal_error():
    payload = make_payload()
    payload["internal_error"] = True

    assert parse_pytest_report(json.dumps(payload).encode()) is None


def test_parse_rejects_oversized_report():
    assert parse_pytest_report(b"x" * 1_000_001) is None
