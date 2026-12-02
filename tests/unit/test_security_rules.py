import pytest

from intelligence.ast_engine.parser import parse_source
from intelligence.security_engine.rules import (
    AssertSecurityCheckRule,
    DangerousEvalRule,
    DangerousExecRule,
    DangerousTelnetRule,
    HardcodedSecretRule,
    HttpWithoutTlsRule,
    InsecurePickleRule,
    InsecureRandomRule,
    PathTraversalPatternRule,
    SqlStringInterpolationRule,
    UnsafeFormatStringRule,
    UnsafeSubprocessShellRule,
    UnsafeTempFileRule,
    UnsafeYamlLoadRule,
    WeakHashRule,
)


def run(rule, source):
    return rule.analyze(parse_source(source), "secure_test.py")


def test_eval_exec_and_aliases_with_careful_builtin_resolution():
    evals = run(DangerousEvalRule(), "import builtins as b\nb.eval(data)\neval(text)\n")
    assert len(evals) == 2 and all(item.rule_id == "SEC001" for item in evals)
    assert "depending on that input" in evals[0].message
    assert run(DangerousEvalRule(), "eval = helper\neval(data)\n") == []
    execs = run(DangerousExecRule(), "from builtins import exec as run_code\nrun_code(code)\n")
    assert len(execs) == 1 and execs[0].severity.value == "critical"


def test_subprocess_shell_true_direct_and_imported_forms_only():
    source = """
import subprocess as sp
from subprocess import run
sp.run(command, shell=True)
run(command, shell=True)
subprocess.run(command, shell=False)
"""
    result = run(UnsafeSubprocessShellRule(), source)
    assert [item.line_number for item in result] == [4, 5]
    assert all(item.evidence == "shell=True" for item in result)


def test_yaml_unsafe_load_safe_loaders_and_aliases():
    source = """
import yaml as y
from yaml import load_all
y.load(data)
y.load(data, Loader=y.UnsafeLoader)
y.load(data, Loader=y.SafeLoader)
y.safe_load(data)
load_all(data)
"""
    result = run(UnsafeYamlLoadRule(), source)
    assert [item.line_number for item in result] == [4, 5, 8]
    assert result[0].confidence.value == "high"
    assert result[1].confidence.value == "high"


def test_yaml_unknown_loader_uses_lower_confidence_and_careful_message():
    result = run(UnsafeYamlLoadRule(), "import yaml\nyaml.load(data, Loader=CustomLoader)\n")
    assert len(result) == 1
    assert result[0].confidence.value == "low"
    assert "cannot be established" in result[0].message


def test_pickle_and_dill_deserialization_import_forms():
    source = "import pickle as p\nfrom dill import loads\np.load(file)\nloads(data)\n"
    result = run(InsecurePickleRule(), source)
    assert [item.line_number for item in result] == [3, 4]
    assert all("can lead to arbitrary code execution" in item.message for item in result)


def test_weak_hash_md5_sha1_aliases_and_secure_hash_not_flagged():
    source = "import hashlib as h\nfrom hashlib import sha1\nh.md5(data)\nsha1(data)\nh.sha256(data)\n"
    result = run(WeakHashRule(), source)
    assert [item.line_number for item in result] == [3, 4]
    assert all(item.severity.value == "medium" for item in result)


def test_hardcoded_secret_assignments_redact_evidence_and_skip_placeholders():
    source = """
password = "actual-password-value"
api_key: str = "key-value"
passwd = ""
secret = None
token = "changeme"
private_key = "<PRIVATE_KEY>"
description = "password in ordinary prose"
"""
    result = run(HardcodedSecretRule(), source)
    assert [(item.symbol_name, item.line_number) for item in result] == [("password", 2), ("api_key", 3)]
    assert all("actual-password-value" not in (item.evidence or "") for item in result)
    assert all("Potential hardcoded secret" in item.message for item in result)


def test_sql_interpolation_is_detected_but_parameterized_and_constant_queries_are_safe():
    source = """
cursor.execute(f"SELECT * FROM users WHERE id={user_id}")
connection.execute("SELECT * FROM users WHERE id=?", (user_id,))
cursor.executemany("INSERT INTO t VALUES (?, ?)", rows)
cursor.execute("SELECT * FROM users WHERE id=%s" % user_id)
cur.execute("SELECT * FROM t WHERE x={}".format(value))
"""
    result = run(SqlStringInterpolationRule(), source)
    assert [item.line_number for item in result] == [2, 5, 6]
    assert all(item.category.value == "sql_injection" for item in result)


def test_subprocess_no_shell_and_unrecognized_execute_receiver_are_not_flagged():
    source = """
import subprocess
subprocess.run(command, shell=False)
thing.execute(f"SELECT {value}")
"""
    assert run(UnsafeSubprocessShellRule(), source) == []
    assert run(SqlStringInterpolationRule(), source) == []


def test_tempfile_mktemp_direct_and_from_import():
    result = run(UnsafeTempFileRule(), "import tempfile as tf\nfrom tempfile import mktemp\ntf.mktemp()\nmktemp()\n")
    assert [item.line_number for item in result] == [3, 4]
    assert all("race conditions" in item.message for item in result)


def test_path_traversal_requires_direct_request_like_value_in_open_path():
    source = """
open(f"/srv/files/{user_input}")
open(base_path + request_path)
open(f"/srv/files/{constant_name}")
path.open(f"/srv/files/{user_input}")
"""
    result = run(PathTraversalPatternRule(), source)
    assert [item.line_number for item in result] == [2, 3]
    assert all("Potential path traversal risk" in item.message for item in result)
    assert result[0].confidence.value == "low"


def test_insecure_random_only_for_sensitive_assignment_names_and_aliases():
    source = """
import random as r
from random import randint
token = r.choice(alphabet)
verification_code = randint(1000, 9999)
roll = r.randint(1, 6)
"""
    result = run(InsecureRandomRule(), source)
    assert [(item.symbol_name, item.line_number) for item in result] == [
        ("token", 4), ("verification_code", 5)
    ]


def test_security_assert_only_when_expression_signals_authentication_or_authorization():
    source = "assert user.is_authenticated\nassert permission == 'admin'\nassert x > 0\n"
    result = run(AssertSecurityCheckRule(), source)
    assert [item.line_number for item in result] == [1, 2]
    assert all("disabled with optimization" in item.message for item in result)


def test_http_security_sensitive_calls_and_loopback_suppression():
    source = """
import requests as r
from requests import get
r.get("http://example.com/data")
get(url="http://localhost:8080/health")
r.post("https://secure.example/path")
"""
    result = run(HttpWithoutTlsRule(), source)
    assert len(result) == 1 and result[0].line_number == 4
    assert "not every HTTP" not in result[0].message


def test_telnet_and_alias_detection():
    result = run(DangerousTelnetRule(), "import telnetlib as tn\ntn.Telnet(host)\n")
    assert len(result) == 1 and result[0].rule_id == "SEC014"


def test_logging_expression_warning_and_parameterized_logging():
    source = """
import logging as log
from logging import warning
log.info(user_input)
warning("user=%s", user_input)
log.error(f"failed: {error}")
"""
    result = run(UnsafeFormatStringRule(), source)
    assert [item.line_number for item in result] == [4, 6]
