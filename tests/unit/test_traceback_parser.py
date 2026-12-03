from intelligence.failure_engine import FailureConfidence, parse_traceback


def test_standard_nested_assertion_and_windows_paths():
    raw = '''Traceback (most recent call last):
  File "C:\\repo\\tests\\test_x.py", line 9, in test_x
    service.run()
  File "C:\\repo\\app\\service.py", line 20, in run
    raise ValueError("bad")
ValueError: bad
'''
    parsed = parse_traceback(raw)
    assert len(parsed.frames) == 2
    assert parsed.frames[0].file_path == r"C:\repo\tests\test_x.py"
    assert parsed.frames[1].line_number == 20
    assert parsed.frames[1].code_line == "raise ValueError('<redacted>')"
    assert parsed.exception_type == "ValueError" and parsed.exception_message == "bad"
    assert parsed.parser_confidence is FailureConfidence.HIGH


def test_exception_families_chaining_syntax_and_partial_output():
    for exception in ("AssertionError", "TypeError: wrong", "KeyError: 'x'",
                      "IndexError: out", "ImportError: missing",
                      "ModuleNotFoundError: No module named 'pkg'"):
        parsed = parse_traceback(f"Traceback (most recent call last):\n  File '/repo/a.py', line 2, in f\n{exception}\n")
        assert parsed.exception_type is not None
    chained = parse_traceback("Traceback (most recent call last):\n  File '/a.py', line 1, in a\nValueError: first\n\nDuring handling of the above exception, another exception occurred:\n\nTraceback (most recent call last):\n  File '/b.py', line 2, in b\nTypeError: second\n")
    assert [f.file_path for f in chained.frames] == ["/a.py", "/b.py"]
    assert chained.exception_type == "TypeError"
    syntax = parse_traceback('  File "/repo/a.py", line 5\n    bad syntax\nSyntaxError: invalid syntax\n')
    assert syntax.frames[0].line_number == 5 and syntax.exception_type == "SyntaxError"
    malformed = parse_traceback("not a Python traceback\n")
    assert not malformed.frames and malformed.parser_confidence is FailureConfidence.LOW


def test_missing_source_line_is_not_invented():
    parsed = parse_traceback('Traceback (most recent call last):\n  File "/repo/a.py", line 8, in f\nValueError: x\n')
    assert parsed.frames[0].code_line is None

def test_source_literals_are_redacted_from_frame_context():
    parsed = parse_traceback('Traceback (most recent call last):\n  File "/repo/a.py", line 1, in f\n    password = "secret-value"\nValueError: bad\n')
    assert parsed.frames[0].code_line == "[source line redacted]"
    assert "secret-value" not in parsed.frames[0].code_line
