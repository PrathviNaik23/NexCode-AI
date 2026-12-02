import pytest
import ast

from intelligence.bug_engine import BugAnalysisError, BugAnalysis, analyze_module, analyze_source, analyze_sources


def test_valid_source_empty_source_and_module_entrypoints():
    assert analyze_source("x = 1\n", "src/x.py") == []
    assert analyze_source("", "src/empty.py") == []
    assert analyze_module(ast.parse("x == None\n"), "src/x.py")[0].rule_id == "PY009"


def test_syntax_errors_and_invalid_file_paths_are_clear():
    with pytest.raises(BugAnalysisError, match="line 1"):
        analyze_source("def broken(:\n", "src/broken.py")
    with pytest.raises(BugAnalysisError, match="relative"):
        analyze_source("pass\n", "../outside.py")
    with pytest.raises(BugAnalysisError, match="source"):
        analyze_source(None, "src/a.py")


def test_multiple_rules_in_one_file_have_precise_locations():
    source = """import os
def run(items=[]):
    try:
        return items == None
    except:
        pass
raise RuntimeError()
print('unreachable')
assert True
"""
    result = analyze_source(source, "src/app.py")
    assert [(item.rule_id, item.line_number) for item in result] == [
        ("PY003", 1), ("PY002", 2), ("PY009", 4), ("PY001", 5),
        ("PY008", 5), ("PY007", 8), ("PY007", 9), ("PY010", 9),
    ]
    assert all(item.relative_file_path == "src/app.py" for item in result)
    assert all(item.column_offset >= 0 for item in result)


def test_nested_functions_classes_decorators_annotations_and_comprehensions():
    source = """
from functools import wraps
from typing import Optional
@wraps
def outer(value: Optional[int] = None):
    def inner(items=[]):
        return [item for item in items]
    class Nested:
        def method(self):
            return inner()
    return inner
"""
    findings = analyze_source(source, "nested.py")
    assert [(item.rule_id, item.symbol_name) for item in findings] == [("PY002", "inner")]


def test_realistic_file_analysis_is_repeatable_and_does_not_execute_source():
    source = """import pathlib
def load(name=None, cache={}):
    try:
        return pathlib.Path(name) == None
    except:
        pass
    raise RuntimeError('not executed')
    print('unreachable')
assert load
"""
    first = analyze_source(source, "pkg/loader.py")
    second = analyze_source(source, "pkg/loader.py")
    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]
    assert {item.rule_id for item in first} == {"PY002", "PY007", "PY009", "PY001", "PY008", "PY010"}


def test_analyze_sources_returns_sorted_repository_summary():
    analysis = analyze_sources(
        "/repo",
        {"z.py": "assert True\n", "a.py": "x == None\n"},
    )
    assert isinstance(analysis, BugAnalysis)
    assert [item.relative_file_path for item in analysis.findings] == ["a.py", "z.py"]
    assert analysis.total_findings == 2


def test_analyze_sources_rejects_non_path_mapping_keys():
    with pytest.raises(BugAnalysisError, match="keys"):
        analyze_sources("/repo", {1: "pass"})
