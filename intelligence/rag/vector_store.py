
"""Deterministic in-memory vector storage for repository chunks."""

from __future__ import annotations

import math

from intelligence.rag.models import (
    CodeChunk,
    EmbeddingVector,
    RetrievalResult,
)


class VectorStoreError(ValueError):
    """Raised when vector-store operations are invalid."""


class InMemoryVectorStore:
    """Store code chunks and compatible embeddings in memory."""

    def __init__(self) -> None:
        self._chunks: dict[str, CodeChunk] = {}
        self._vectors: dict[str, EmbeddingVector] = {}
        self._dimensions: int | None = None
        self._model_name: str | None = None

    @property
    def count(self) -> int:
        return len(self._chunks)

    @property
    def dimensions(self) -> int | None:
        return self._dimensions

    @property
    def model_name(self) -> str | None:
        return self._model_name

    def upsert(
        self,
        chunk: CodeChunk,
        embedding: EmbeddingVector,
    ) -> None:
        """Insert or replace a chunk and its embedding."""
        if chunk.chunk_id != embedding.chunk_id:
            raise VectorStoreError(
                "Chunk ID and embedding ID must match."
            )

        if self._dimensions is not None:
            if embedding.dimensions != self._dimensions:
                raise VectorStoreError(
                    "Embedding dimensions must be consistent."
                )

            if embedding.model_name != self._model_name:
                raise VectorStoreError(
                    "Embedding models must be consistent."
                )

        if any(
            not math.isfinite(value)
            for value in embedding.values
        ):
            raise VectorStoreError(
                "Embedding values must be finite."
            )

        magnitude = math.sqrt(
            sum(value * value for value in embedding.values)
        )

        if magnitude == 0:
            raise VectorStoreError(
                "Zero-vector embeddings cannot be stored."
            )

        self._chunks[chunk.chunk_id] = chunk
        self._vectors[chunk.chunk_id] = embedding

        if self._dimensions is None:
            self._dimensions = embedding.dimensions
            self._model_name = embedding.model_name

    def get(self, chunk_id: str) -> CodeChunk | None:
        """Return a stored chunk, if present."""
        return self._chunks.get(chunk_id)

    def delete(self, chunk_id: str) -> bool:
        """Delete a chunk and its vector."""
        if chunk_id not in self._chunks:
            return False

        del self._chunks[chunk_id]
        del self._vectors[chunk_id]

        if not self._chunks:
            self._dimensions = None
            self._model_name = None

        return True

    def clear(self) -> None:
        """Remove all chunks and vectors."""
        self._chunks.clear()
        self._vectors.clear()
        self._dimensions = None
        self._model_name = None

    def search(
        self,
        query: EmbeddingVector,
        *,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Return chunks ranked by cosine similarity."""
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if not self._chunks:
            return []

        if query.dimensions != self._dimensions:
            raise VectorStoreError(
                "Query embedding dimensions do not match the store."
            )

        if query.model_name != self._model_name:
            raise VectorStoreError(
                "Query embedding model does not match the store."
            )

        if any(
            not math.isfinite(value)
            for value in query.values
        ):
            raise VectorStoreError(
                "Query embedding values must be finite."
            )

        query_norm = math.sqrt(
            sum(value * value for value in query.values)
        )

        if query_norm == 0:
            raise VectorStoreError(
                "Zero-vector queries cannot be searched."
            )

        results: list[tuple[str, float]] = []

        for chunk_id, stored_embedding in self._vectors.items():
            stored_norm = math.sqrt(
                sum(value * value for value in stored_embedding.values)
            )

            dot_product = sum(
                left * right
                for left, right in zip(
                    query.values,
                    stored_embedding.values,
                )
            )

            score = dot_product / (query_norm * stored_norm)

            # Protect against tiny floating-point boundary errors.
            score = max(-1.0, min(1.0, score))

            results.append((chunk_id, score))

        results.sort(key=lambda item: (-item[1], item[0]))

        return [
            RetrievalResult(
                chunk=self._chunks[chunk_id],
                score=score,
                rank=rank,
            )
            for rank, (chunk_id, score) in enumerate(
                results[:top_k],
                start=1,
            )
        ]
