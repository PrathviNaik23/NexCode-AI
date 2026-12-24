from __future__ import annotations

from intelligence.changed_code_engine import (
    ChangedSymbolKind,
    FileChangeStatus,
    PatchCompleteness,
    analyze_file_symbols,
    parse_file_patch,
)


SAMPLE_SOURCE = """import os
CONFIG_FLAG = True

@decorator
def top_func(x):
    async def inner_async():
        return x + 1
    return inner_async

class Service:
    def method(self, value):
        def nested_in_method():
            return value * 2
        return nested_in_method()

    async def async_method(self):
        return 42
"""


def test_identifies_functions_classes_methods_nested_functions_and_top_level_statements():
    # Changed lines in SAMPLE_SOURCE:
    # line 2: CONFIG_FLAG = True (top-level statement)
    # line 4: @decorator (decorator of top_func)
    # line 7: return x + 1 (inside top_func.inner_async and top_func)
    # line 13: return value * 2 (inside Service, Service.method, Service.method.nested_in_method)
    # line 17: return 42 (inside Service, Service.async_method)
    patch = (
        "@@ -1,3 +1,5 @@\n"
        " import os\n"
        "+CONFIG_FLAG = True\n"
        " \n"
        "+@decorator\n"
        " def top_func(x):\n"
        "@@ -4,3 +6,3 @@ def top_func(x):\n"
        "     async def inner_async():\n"
        "-        return x\n"
        "+        return x + 1\n"
        "     return inner_async\n"
        "@@ -7,9 +9,9 @@ class Service:\n"
        " \n"
        " class Service:\n"
        "     def method(self, value):\n"
        "         def nested_in_method():\n"
        "-            return value\n"
        "+            return value * 2\n"
        "         return nested_in_method()\n"
        " \n"
        "     async def async_method(self):\n"
        "-        return 0\n"
        "+        return 42\n"
    )
    diff = parse_file_patch(
        file_path="app/service.py",
        patch=patch,
        status=FileChangeStatus.MODIFIED,
    )
    assert diff.patch_completeness is PatchCompleteness.COMPLETE
    assert diff.diagnostics == []
    assert diff.added_lines == [2, 4, 7, 13, 17]
    assert diff.deleted_lines == [5, 11, 15]
    assert diff.deletion_anchors == [7, 13, 17]

    result = analyze_file_symbols(diff, head_source=SAMPLE_SOURCE)
    assert result.analyzed is True
    assert result.source_side == "head"
    assert result.module_info is not None

    by_qname = {sym.qualified_name: sym for sym in result.changed_symbols}
    assert "<module>:L2" in by_qname
    assert by_qname["<module>:L2"].kind is ChangedSymbolKind.TOP_LEVEL_STATEMENT
    assert by_qname["<module>:L2"].name == "CONFIG_FLAG"
    assert by_qname["<module>:L2"].changed_lines == [2]

    assert by_qname["top_func"].kind is ChangedSymbolKind.FUNCTION
    assert by_qname["top_func"].changed_lines == [4, 7]
    assert by_qname["top_func.inner_async"].kind is ChangedSymbolKind.ASYNC_NESTED_FUNCTION
    assert by_qname["top_func.inner_async"].parent_name == "top_func"
    assert by_qname["top_func.inner_async"].changed_lines == [7]

    assert by_qname["Service"].kind is ChangedSymbolKind.CLASS
    assert by_qname["Service"].changed_lines == [13, 17]
    assert by_qname["Service.method"].kind is ChangedSymbolKind.METHOD
    assert by_qname["Service.method"].changed_lines == [13]
    assert by_qname["Service.method.nested_in_method"].kind is ChangedSymbolKind.NESTED_FUNCTION
    assert by_qname["Service.method.nested_in_method"].changed_lines == [13]
    assert by_qname["Service.async_method"].kind is ChangedSymbolKind.ASYNC_METHOD
    assert by_qname["Service.async_method"].changed_lines == [17]


def test_pure_deletion_inside_function_still_identifies_enclosing_function():
    source = (
        "def compute(a, b):\n"
        "    total = a + b\n"
        "    return total\n"
    )
    patch = (
        "@@ -1,4 +1,3 @@ def compute(a, b):\n"
        " def compute(a, b):\n"
        "     total = a + b\n"
        "-    debug = total\n"
        "     return total\n"
    )
    diff = parse_file_patch(
        file_path="app/calc.py",
        patch=patch,
        status=FileChangeStatus.MODIFIED,
    )
    assert diff.added_lines == []
    assert diff.deleted_lines == [3]
    result = analyze_file_symbols(diff, head_source=source)
    assert result.analyzed is True
    assert [sym.qualified_name for sym in result.changed_symbols] == ["compute"]


def test_deleted_file_uses_base_source_and_never_fabricates_when_missing():
    base_source = (
        "def old_helper():\n"
        "    return 'bye'\n"
    )
    patch = (
        "@@ -1,2 +0,0 @@\n"
        "-def old_helper():\n"
        "-    return 'bye'\n"
    )
    diff = parse_file_patch(
        file_path="app/legacy.py",
        patch=patch,
        status=FileChangeStatus.DELETED,
    )

    with_base = analyze_file_symbols(diff, base_source=base_source)
    assert with_base.analyzed is True
    assert with_base.source_side == "base"
    assert [sym.qualified_name for sym in with_base.changed_symbols] == ["old_helper"]

    without_base = analyze_file_symbols(diff, base_source=None)
    assert without_base.analyzed is False
    assert without_base.source_side == "none"
    assert without_base.changed_symbols == []
    assert without_base.warnings


def test_syntax_error_and_incomplete_patches_fail_honestly():
    diff = parse_file_patch(
        file_path="app/broken.py",
        patch="@@ -1 +1 @@\n-def x():\n+def x(:\n",
        status=FileChangeStatus.MODIFIED,
    )
    broken = analyze_file_symbols(diff, head_source="def x(:\n    pass\n")
    assert broken.analyzed is False
    assert broken.syntax_error is not None
    assert broken.changed_symbols == []

    missing_patch = parse_file_patch(
        file_path="app/missing.py",
        patch=None,
        status=FileChangeStatus.MODIFIED,
    )
    assert missing_patch.patch_completeness is PatchCompleteness.MISSING
    res_missing = analyze_file_symbols(missing_patch, head_source="def f():\n    return 1\n")
    assert res_missing.analyzed is False
    assert res_missing.changed_symbols == []

    truncated_patch = parse_file_patch(
        file_path="app/partial.py",
        patch="@@ -1,3 +1,4 @@\n def ok():\n+    return 1\n",
        status=FileChangeStatus.MODIFIED,
    )
    res_trunc = analyze_file_symbols(truncated_patch, head_source="def ok():\n    return 1\n")
    assert res_trunc.analyzed is True
    assert [s.qualified_name for s in res_trunc.changed_symbols] == ["ok"]
    assert any("truncated" in w for w in res_trunc.warnings)
