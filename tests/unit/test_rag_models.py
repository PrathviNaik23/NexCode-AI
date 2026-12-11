
import hashlib

import pytest
from pydantic import ValidationError

from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    DocumentMetadata,
    EmbeddingVector,
    RepositoryDocument,
)


def make_metadata(content: str = "def hello():\n    return 'world'\n"):
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    return DocumentMetadata(
        file_path="src/main.py",
        language=DocumentLanguage.PYTHON,
        file_name="main.py",
        extension=".py",
        size_bytes=len(content.encode("utf-8")),
        content_hash=content_hash,
    )


def make_document():
    content = "def hello():\n    return 'world'\n"
    metadata = make_metadata(content)

    document_id = hashlib.sha256(
        (metadata.file_path + "\0" + metadata.content_hash).encode("utf-8")
    ).hexdigest()

    return RepositoryDocument(
        document_id=document_id,
        content=content,
        metadata=metadata,
    )


def test_document_metadata_accepts_valid_repository_relative_path():
    metadata = make_metadata()

    assert metadata.file_path == "src/main.py"
    assert metadata.language == DocumentLanguage.PYTHON


@pytest.mark.parametrize(
    "file_path",
    [
        "/etc/passwd",
        "../outside.py",
        "src/../../outside.py",
    ],
)
def test_document_metadata_rejects_unsafe_paths(file_path):
    with pytest.raises(ValidationError):
        DocumentMetadata(
            file_path=file_path,
            language=DocumentLanguage.PYTHON,
            file_name="main.py",
            extension=".py",
            size_bytes=10,
            content_hash="a" * 64,
        )


def test_repository_document_accepts_matching_content_hash():
    document = make_document()

    assert document.content.startswith("def hello")
    assert len(document.document_id) == 64


def test_repository_document_rejects_incorrect_document_id():
    with pytest.raises(ValidationError):
        RepositoryDocument(
            document_id="invalid",
            content="print('hello')",
            metadata=make_metadata("print('hello')"),
        )


def test_code_chunk_accepts_valid_source_location():
    chunk = CodeChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        file_path="src/main.py",
        language=DocumentLanguage.PYTHON,
        chunk_type=ChunkType.FUNCTION,
        symbol_name="hello",
        content="def hello():\n    return 'world'",
        start_line=1,
        end_line=2,
    )

    assert chunk.symbol_name == "hello"
    assert chunk.start_line == 1
    assert chunk.end_line == 2


def test_code_chunk_rejects_invalid_line_range():
    with pytest.raises(ValidationError):
        CodeChunk(
            chunk_id="chunk-001",
            document_id="document-001",
            file_path="src/main.py",
            language=DocumentLanguage.PYTHON,
            chunk_type=ChunkType.FUNCTION,
            content="pass",
            start_line=10,
            end_line=5,
        )


def test_embedding_vector_validates_dimensions():
    vector = EmbeddingVector(
        chunk_id="chunk-001",
        model_name="test-model",
        dimensions=3,
        values=(0.1, 0.2, 0.3),
    )

    assert vector.dimensions == len(vector.values)


def test_embedding_vector_rejects_mismatched_dimensions():
    with pytest.raises(ValidationError):
        EmbeddingVector(
            chunk_id="chunk-001",
            model_name="test-model",
            dimensions=3,
            values=(0.1, 0.2),
        )
