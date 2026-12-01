"""Parse Python source into the standard-library abstract syntax tree."""

from __future__ import annotations

import ast


class SourceParseError(ValueError):
    """A syntax failure raised while parsing source text.

    Location attributes follow :class:`SyntaxError`: line numbers are one-based,
    while column offsets are the offsets reported by Python's parser.
    """

    def __init__(self, error: SyntaxError, file_path: str | None = None) -> None:
        self.file_path = file_path
        self.message = error.msg
        self.line_number = error.lineno
        self.column_offset = error.offset
        self.end_line_number = error.end_lineno
        self.end_column_offset = error.end_offset
        self.source_line = error.text.rstrip("\r\n") if error.text is not None else None

        location = ""
        if self.line_number is not None:
            location = f" at line {self.line_number}"
            if self.column_offset is not None:
                location += f", column {self.column_offset}"
        path_context = f" in {file_path}" if file_path is not None else ""
        super().__init__(f"Unable to parse Python source{path_context}{location}: {self.message}")


def parse_source(source: str, file_path: str | None = None) -> ast.Module:
    """Parse Python source as a module and return its standard-library AST.

    Empty source is valid and returns an empty :class:`ast.Module`. Syntax
    failures are re-raised as :class:`SourceParseError` with their location
    metadata preserved. The source is not retained after parsing.

    Args:
        source: Python source text to parse.
        file_path: Optional filename used for diagnostics and AST metadata.

    Raises:
        TypeError: If ``source`` or ``file_path`` has an invalid type.
        SourceParseError: If Python reports a syntax error in ``source``.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if file_path is not None and not isinstance(file_path, str):
        raise TypeError("file_path must be a string or None")

    filename = file_path if file_path is not None else "<unknown>"
    try:
        return ast.parse(source, filename=filename, mode="exec", type_comments=True)
    except SyntaxError as error:
        raise SourceParseError(error, file_path=file_path) from error
