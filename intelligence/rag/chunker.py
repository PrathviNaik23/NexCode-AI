
"""Repository-aware code chunking for RAG."""

from __future__ import annotations

import ast
import hashlib

from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    RepositoryDocument,
)


def chunk_document(
    document: RepositoryDocument,
    *,
    max_lines: int = 80,
) -> list[CodeChunk]:
    """Split a repository document into deterministic source-aware chunks."""
    if max_lines <= 0:
        raise ValueError("max_lines must be greater than zero.")

    if not document.content:
        return []

    if document.metadata.language == DocumentLanguage.PYTHON:
        return _chunk_python(document, max_lines)

    return _chunk_lines(
        document,
        max_lines=max_lines,
        chunk_type=ChunkType.BLOCK,
    )


def _chunk_python(
    document: RepositoryDocument,
    max_lines: int,
) -> list[CodeChunk]:
    """Prefer top-level Python classes and functions as chunk boundaries."""
    try:
        tree = ast.parse(document.content)
    except SyntaxError:
        return _chunk_lines(
            document,
            max_lines=max_lines,
            chunk_type=ChunkType.BLOCK,
        )

    lines = document.content.splitlines()
    declarations: list[tuple[int, int, str, ChunkType]] = []

    for node in tree.body:
        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            continue

        start_line = node.lineno

        if node.decorator_list:
            start_line = min(
                decorator.lineno for decorator in node.decorator_list
            )

        end_line = node.end_lineno or node.lineno

        chunk_type = (
            ChunkType.CLASS
            if isinstance(node, ast.ClassDef)
            else ChunkType.FUNCTION
        )

        declarations.append(
            (start_line, end_line, node.name, chunk_type)
        )

    declarations.sort(key=lambda item: (item[0], item[1], item[2]))

    chunks: list[CodeChunk] = []
    cursor = 1

    for start_line, end_line, symbol_name, chunk_type in declarations:
        if start_line < cursor:
            continue

        if cursor < start_line:
            chunks.extend(
                _make_line_chunks(
                    document,
                    lines,
                    start_line=cursor,
                    end_line=start_line - 1,
                    max_lines=max_lines,
                    chunk_type=ChunkType.MODULE,
                )
            )

        chunks.extend(
            _make_line_chunks(
                document,
                lines,
                start_line=start_line,
                end_line=end_line,
                max_lines=max_lines,
                chunk_type=chunk_type,
                symbol_name=symbol_name,
            )
        )

        cursor = end_line + 1

    if cursor <= len(lines):
        chunks.extend(
            _make_line_chunks(
                document,
                lines,
                start_line=cursor,
                end_line=len(lines),
                max_lines=max_lines,
                chunk_type=ChunkType.MODULE,
            )
        )

    return chunks


def _chunk_lines(
    document: RepositoryDocument,
    *,
    max_lines: int,
    chunk_type: ChunkType,
) -> list[CodeChunk]:
    """Split a document into deterministic fixed-size line ranges."""
    lines = document.content.splitlines()

    return _make_line_chunks(
        document,
        lines,
        start_line=1,
        end_line=len(lines),
        max_lines=max_lines,
        chunk_type=chunk_type,
    )


def _make_line_chunks(
    document: RepositoryDocument,
    lines: list[str],
    *,
    start_line: int,
    end_line: int,
    max_lines: int,
    chunk_type: ChunkType,
    symbol_name: str | None = None,
) -> list[CodeChunk]:
    """Create bounded chunks while retaining exact source line ranges."""
    chunks: list[CodeChunk] = []

    current_start = start_line

    while current_start <= end_line:
        current_end = min(
            current_start + max_lines - 1,
            end_line,
        )

        content = "\n".join(
            lines[current_start - 1:current_end]
        )

        if content.strip():
            identity = "\0".join(
                [
                    document.document_id,
                    str(current_start),
                    str(current_end),
                    chunk_type.value,
                    symbol_name or "",
                    content,
                ]
            )

            chunk_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()

            chunks.append(
                CodeChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    file_path=document.metadata.file_path,
                    language=document.metadata.language,
                    chunk_type=chunk_type,
                    symbol_name=symbol_name,
                    content=content,
                    start_line=current_start,
                    end_line=current_end,
                )
            )

        current_start = current_end + 1

    return chunks
