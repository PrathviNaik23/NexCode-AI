import ast

import pytest

from intelligence.bug_engine.rules import (
    AssertInProductionRule,
    BareExceptRule,
    ComparisonToNoneRule,
    DuplicateClassDefinitionRule,
    DuplicateFunctionDefinitionRule,
    EmptyExceptRule,
    MutableDefaultArgumentRule,
    ShadowedBuiltinRule,
    UnreachableCodeRule,
    UnusedImportRule,
)
from intelligence.ast_engine.parser import parse_source


def findings(rule, source):
    return rule.analyze(parse_source(source), "rules.py")


def test_bare_and_empty_except_rules_are_distinct():
    bare = findings(BareExceptRule(), "try:\n    run()\nexcept:\n    handle()\n")
    empty = findings(EmptyExceptRule(), "try:\n    run()\nexcept ValueError:\n    pass\n")
    assert len(bare) == len(empty) == 1
    assert bare[0].rule_id == "PY001" and bare[0].line_number == 3
    assert empty[0].rule_id == "PY008" and empty[0].line_number == 3


@pytest.mark.parametrize("default", ["[]", "{}", "set()"])
def test_mutable_default_rule_detects_list_dict_and_set(default):
    result = findings(MutableDefaultArgumentRule(), f"def f(value={default}):\n    return value\n")
    assert len(result) == 1
    assert result[0].rule_id == "PY002"


def test_mutable_defaults_detect_constructor_forms_but_not_immutable_values():
    result = findings(MutableDefaultArgumentRule(), """
def f(a=list(), b=dict(), c=tuple(), d=None, e=4, f='x', g=(1, 'x')):
    pass
""")
    assert [item.message.split("'")[1] for item in result] == ["a", "b"]


def test_mutable_default_tuple_is_flagged_only_when_it_contains_mutability():
    result = findings(MutableDefaultArgumentRule(), "def f(a=([],), b=(1, 2)):\n    pass\n")
    assert len(result) == 1 and "'a'" in result[0].message


def test_unused_imports_aliases_and_from_imports():
    result = findings(UnusedImportRule(), """
import os
import numpy as np
import package.submodule
from pathlib import Path
from x import used as alias
print(np, package, alias)
""")
    assert [(item.symbol_name, item.line_number) for item in result] == [
        ("os", 2), ("Path", 5)
    ]


def test_imports_used_in_decorators_annotations_defaults_comprehensions_and_nested_functions():
    result = findings(UnusedImportRule(), """
from typing import Callable
from functools import wraps
from pathlib import Path

@wraps
def f(value: Path = Path()):
    def nested() -> Callable:
        return Callable
    return [Path for _ in range(1)]
""")
    assert result == []


def test_duplicate_function_rules_are_scope_aware():
    source = """
def same(): pass
def same(): pass
def outer():
    def same(): pass
    def same(): pass
class One:
    def method(): pass
class Two:
    def method(): pass
"""
    result = findings(DuplicateFunctionDefinitionRule(), source)
    assert len(result) == 2
    assert [item.line_number for item in result] == [3, 6]


def test_duplicate_class_definitions_are_scope_aware():
    source = "class A: pass\nclass A: pass\ndef f():\n    class A: pass\n    class A: pass\n"
    result = findings(DuplicateClassDefinitionRule(), source)
    assert len(result) == 2
    assert [item.line_number for item in result] == [2, 5]


def test_shadowed_builtin_definitions_and_parameters_are_reported():
    source = """
list = []
def f(len):
    local = 1
    int = 2
    return len(local) + int
"""
    result = findings(ShadowedBuiltinRule(), source)
    assert [(item.symbol_name, item.line_number) for item in result] == [
        ("list", 2), ("len", 3), ("int", 5)
    ]


def test_shadow_rule_ignores_ordinary_names_and_class_method_names():
    source = """
value = 1
class Example:
    def id(self):
        return self
"""
    assert findings(ShadowedBuiltinRule(), source) == []


def test_unreachable_code_only_follows_direct_terminators_in_a_block():
    source = """
def f(flag):
    if flag:
        return 1
        print('unreachable')
    print('reachable')
    raise RuntimeError()
    print('also unreachable')
"""
    result = findings(UnreachableCodeRule(), source)
    assert [item.line_number for item in result] == [5, 8]
    assert result[0].evidence == "print('unreachable')"


def test_empty_except_detects_pass_but_keeps_real_handling():
    source = """
try:
    work()
except ValueError:
    pass
try:
    work()
except TypeError as error:
    log(error)
"""
    result = findings(EmptyExceptRule(), source)
    assert len(result) == 1 and result[0].line_number == 4


def test_comparison_to_none_handles_both_orders_and_keeps_identity():
    source = "a == None\nNone != b\na is None\na is not None\n"
    result = findings(ComparisonToNoneRule(), source)
    assert [item.line_number for item in result] == [1, 2]


def test_assert_rule_is_info_with_medium_confidence():
    result = findings(AssertInProductionRule(), "assert value, 'required'\n")
    assert len(result) == 1
    assert result[0].severity.value == "info"
    assert result[0].confidence.value == "medium"
    assert "disabled with optimization" in result[0].message


def test_rules_do_not_mutate_or_execute_ast_source():
    module = ast.parse("raise RuntimeError('must not run')\n")
    before = ast.dump(module)
    for rule in (BareExceptRule(), MutableDefaultArgumentRule(), UnusedImportRule()):
        rule.analyze(module, "safe.py")
    assert ast.dump(module) == before
