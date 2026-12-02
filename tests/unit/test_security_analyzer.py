import ast

import pytest

from intelligence.security_engine import (
    SecurityAnalysis,
    SecurityAnalysisError,
    analyze_module,
    analyze_source,
    analyze_sources,
)


def test_valid_empty_and_ast_module_analysis():
    assert analyze_source("", "empty.py") == []
    assert analyze_source("value = 1\n", "plain.py") == []
    assert analyze_module(ast.parse("exec(code)\n"), "code.py")[0].rule_id == "SEC002"


def test_syntax_errors_and_invalid_paths_are_reported():
    with pytest.raises(SecurityAnalysisError, match="line 1"):
        analyze_source("def broken(:\n", "broken.py")
    with pytest.raises(SecurityAnalysisError, match="relative"):
        analyze_source("exec(code)\n", "../outside.py")
    with pytest.raises(SecurityAnalysisError, match="source"):
        analyze_source(None, "a.py")


def test_multiple_findings_have_exact_source_locations_and_remediation():
    source = "import pickle as p\nexec(code)\np.loads(data)\n"
    findings = analyze_source(source, "src/app.py")
    assert [(item.rule_id, item.line_number, item.column_offset) for item in findings] == [
        ("SEC002", 2, 0), ("SEC005", 3, 0)
    ]
    assert all(item.evidence and item.remediation for item in findings)


def test_realistic_insecure_module_reports_multiple_categories_without_execution():
    source = """import subprocess
import hashlib
from pickle import loads
password = "real-looking-value"
subprocess.run("echo " + password, shell=True)
digest = hashlib.md5(password.encode())
data = loads(blob)
"""
    findings = analyze_source(source, "pkg/insecure.py")
    assert {item.category.value for item in findings} == {
        "secret_exposure", "command_injection", "cryptography", "deserialization"
    }
    assert "real-looking-value" not in " ".join(item.evidence or "" for item in findings)


def test_realistic_secure_patterns_have_no_false_positives_for_covered_rules():
    source = """import subprocess
import yaml
import hashlib
import tempfile
import requests
import logging
from secrets import token_urlsafe
subprocess.run(["echo", user_value], shell=False)
data = yaml.safe_load(stream)
digest = hashlib.sha256(payload).hexdigest()
password = ""
token = token_urlsafe()
cursor.execute("SELECT * FROM users WHERE id=?", (user_id,))
path = tempfile.NamedTemporaryFile()
requests.get("http://localhost:8080/health")
logging.info("user id=%s", user_id)
"""
    assert analyze_source(source, "pkg/secure.py") == []


def test_repeatability_repository_summary_and_no_source_execution():
    source = "raise RuntimeError('must remain static')\nimport pickle\npickle.load(stream)\n"
    first = analyze_source(source, "a.py")
    second = analyze_source(source, "a.py")
    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]
    analysis = analyze_sources("/repo", {"z.py": "exec(code)\n", "a.py": source})
    assert isinstance(analysis, SecurityAnalysis)
    assert analysis.total_findings == 2
    assert [item.relative_file_path for item in analysis.findings] == ["a.py", "z.py"]
