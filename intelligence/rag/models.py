
"""Strict data models for repository-aware RAG."""

from __future__ import annotations

import hashlib
from enum import Enum
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RAGModel(BaseModel):
    """Base model enforcing strict, deterministic data validation."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )


class DocumentLanguage(str, Enum):
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    GO = "go"
    RUST = "rust"
    C = "c"
    CPP = "cpp"
    CSHARP = "csharp"
    PHP = "php"
    RUBY = "ruby"
    HTML = "html"
    CSS = "css"
    JSON = "json"
    YAML = "yaml"
    MARKDOWN = "markdown"
    SQL = "sql"
    UNKNOWN = "unknown"


class ChunkType(str, Enum):
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    BLOCK = "block"


class DocumentMetadata(RAGModel):
    """Metadata describing an ingested repository document."""

    file_path: str = Field(min_length=1)
    language: DocumentLanguage
    file_name: str = Field(min_length=1)
    extension: str
    size_bytes: int = Field(ge=0)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, value: str) -> str:
        normalized = value.replace("\\", "/")

        path = PurePosixPath(normalized)

        if path.is_absolute() or ".." in path.parts:
            raise ValueError("File path must be repository-relative.")

        if normalized in {"", "."}:
            raise ValueError("File path cannot be empty.")

        return normalized


class RepositoryDocument(RAGModel):
    """An ingested source document."""

    document_id: str = Field(min_length=1)
    content: str
    metadata: DocumentMetadata

    @model_validator(mode="after")
    def validate_document_id(self) -> RepositoryDocument:
        expected = hashlib.sha256(
            (
                self.metadata.file_path
                + "\0"
                + self.metadata.content_hash
            ).encode("utf-8")
        ).hexdigest()

        if self.document_id != expected:
            raise ValueError("Document ID does not match document content.")

        return self


class CodeChunk(RAGModel):
    """A retrievable source-code chunk with location metadata."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    language: DocumentLanguage
    chunk_type: ChunkType
    symbol_name: str | None = None
    content: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_chunk(self) -> CodeChunk:
        if self.end_line < self.start_line:
            raise ValueError("end_line cannot precede start_line.")

        if not self.content.strip():
            raise ValueError("Chunk content cannot be empty.")

        return self


class EmbeddingVector(RAGModel):
    """A normalized representation of an embedding result."""

    chunk_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    dimensions: int = Field(gt=0)
    values: tuple[float, ...]
    @model_validator(mode="after")
    def validate_dimensions(self) -> EmbeddingVector:
        if len(self.values) != self.dimensions:
            raise ValueError("Embedding dimensions do not match vector length.")

        return self


class RetrievalResult(RAGModel):
    """A retrieved chunk and its relevance score."""

    chunk: CodeChunk
    score: float
    rank: int = Field(ge=1)
