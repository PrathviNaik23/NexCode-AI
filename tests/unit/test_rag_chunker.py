
import hashlib
from pathlib import Path

import pytest

from intelligence.rag.chunker import chunk_document
from intelligence.rag.ingestion import ingest_repository
from intelligence.rag.models import ChunkType


def create_python_document(tmp_path: Path, content: str):
    source = tmp_path / "main.py"
    source.write_text(content, encoding="utf-8")
    return ingest_repository(tmp_path)[0]


def test_python_chunker_preserves_function_boundaries(tmp_path: Path):
    content = (
        "import os\n\n"
        "def first():\n"
        "    return 1\n\n"
        "def second():\n"
        "    return 2\n"
    )

    document = create_python_document(tmp_path, content)
    chunks = chunk_document(document)

    functions = [
        chunk for chunk in chunks
        if chunk.chunk_type == ChunkType.FUNCTION
    ]

    assert [chunk.symbol_name for chunk in functions] == [
        "first",
        "second",
    ]


def test_python_chunker_detects_classes(tmp_path: Path):
    content = (
        "class Example:\n"
        "    def run(self):\n"
        "        return True\n"
    )

    document = create_python_document(tmp_path, content)
    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.CLASS
    assert chunks[0].symbol_name == "Example"


def test_python_chunker_includes_decorators(tmp_path: Path):
    content = (
        "@staticmethod\n"
        "def calculate():\n"
        "    return 42\n"
    )

    document = create_python_document(tmp_path, content)
    chunks = chunk_document(document)

    assert chunks[0].start_line == 1
    assert "@staticmethod" in chunks[0].content


def test_python_chunker_preserves_module_level_code(tmp_path: Path):
    content = (
        "import os\n\n"
        "def run():\n"
        "    pass\n\n"
        "VALUE = 100\n"
    )

    document = create_python_document(tmp_path, content)
    chunks = chunk_document(document)

    module_chunks = [
        chunk for chunk in chunks
        if chunk.chunk_type == ChunkType.MODULE
    ]

    assert any("import os" in chunk.content for chunk in module_chunks)
    assert any("VALUE = 100" in chunk.content for chunk in module_chunks)


def test_python_chunker_uses_fallback_for_invalid_syntax(tmp_path: Path):
    content = "def broken(\n    return 10\n"

    document = create_python_document(tmp_path, content)
    chunks = chunk_document(document)

    assert chunks
    assert all(chunk.chunk_type == ChunkType.BLOCK for chunk in chunks)


def test_chunker_splits_large_functions(tmp_path: Path):
    content = "def large_function():\n" + "".join(
        f"    value_{index} = {index}\n"
        for index in range(20)
    )

    document = create_python_document(tmp_path, content)
    chunks = chunk_document(document, max_lines=5)

    function_chunks = [
        chunk for chunk in chunks
        if chunk.chunk_type == ChunkType.FUNCTION
    ]

    assert len(function_chunks) > 1
    assert all(
        chunk.end_line - chunk.start_line + 1 <= 5
        for chunk in function_chunks
    )


def test_non_python_files_use_line_chunking(tmp_path: Path):
    source = tmp_path / "app.js"
    source.write_text(
        "function hello() {\n"
        "  console.log('hello');\n"
        "}\n"
        "function bye() {\n"
        "  console.log('bye');\n"
        "}\n",
        encoding="utf-8",
    )

    document = ingest_repository(tmp_path)[0]
    chunks = chunk_document(document, max_lines=2)

    assert len(chunks) == 3
    assert all(chunk.chunk_type == ChunkType.BLOCK for chunk in chunks)


def test_chunk_ids_are_deterministic(tmp_path: Path):
    document = create_python_document(
        tmp_path,
        "def hello():\n    return True\n",
    )

    first = chunk_document(document)
    second = chunk_document(document)

    assert [chunk.chunk_id for chunk in first] == [
        chunk.chunk_id for chunk in second
    ]


def test_chunker_rejects_invalid_max_lines(tmp_path: Path):
    document = create_python_document(
        tmp_path,
        "print('hello')\n",
    )

    with pytest.raises(ValueError):
        chunk_document(document, max_lines=0)
