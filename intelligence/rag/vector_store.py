
"""Deterministic in-memory vector storage for repository chunks."""

from __future__ import annotations

import math

import numpy as np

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

        # Cached NumPy search data.
        self._matrix: np.ndarray | None = None
        self._norms: np.ndarray | None = None
        self._matrix_chunk_ids: tuple[str, ...] = ()

    @property
    def count(self) -> int:
        return len(self._chunks)

    @property
    def dimensions(self) -> int | None:
        return self._dimensions

    @property
    def model_name(self) -> str | None:
        return self._model_name

    def all_chunks(self) -> tuple[CodeChunk, ...]:
        """Return an immutable snapshot of all indexed chunks."""
        return tuple(self._chunks.values())

    def _invalidate_search_cache(self) -> None:
        """Invalidate cached matrix and norms after store mutation."""
        self._matrix = None
        self._norms = None
        self._matrix_chunk_ids = ()

    def _build_search_cache(self) -> None:
        """Build and cache the vector matrix and its norms."""
        chunk_ids = tuple(self._vectors.keys())

        if not chunk_ids:
            self._invalidate_search_cache()
            return

        matrix = np.asarray(
            [
                self._vectors[chunk_id].values
                for chunk_id in chunk_ids
            ],
            dtype=np.float64,
        )

        if not np.isfinite(matrix).all():
            raise VectorStoreError(
                "Stored embedding values must be finite."
            )

        norms = np.linalg.norm(matrix, axis=1)

        if (
            not np.isfinite(norms).all()
            or np.any(norms == 0)
        ):
            raise VectorStoreError(
                "Stored embeddings must have finite, non-zero magnitudes."
            )

        self._matrix = matrix
        self._norms = norms
        self._matrix_chunk_ids = chunk_ids

    def _ensure_search_cache(self) -> None:
        """Build search data only when missing or stale."""
        if (
            self._matrix is None
            or self._norms is None
            or self._matrix_chunk_ids != tuple(self._vectors.keys())
        ):
            self._build_search_cache()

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

        if not math.isfinite(magnitude) or magnitude == 0:
            raise VectorStoreError(
                "Embedding must have a finite, non-zero magnitude."
            )

        self._chunks[chunk.chunk_id] = chunk
        self._vectors[chunk.chunk_id] = embedding

        if self._dimensions is None:
            self._dimensions = embedding.dimensions
            self._model_name = embedding.model_name

        self._invalidate_search_cache()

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

        self._invalidate_search_cache()
        return True

    def clear(self) -> None:
        """Remove all chunks and vectors."""
        self._chunks.clear()
        self._vectors.clear()
        self._dimensions = None
        self._model_name = None
        self._invalidate_search_cache()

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

        query_array = np.asarray(
            query.values,
            dtype=np.float64,
        )

        if not np.isfinite(query_array).all():
            raise VectorStoreError(
                "Query embedding values must be finite."
            )

        query_norm = float(np.linalg.norm(query_array))

        if not math.isfinite(query_norm) or query_norm == 0:
            raise VectorStoreError(
                "Zero-vector or invalid-magnitude queries cannot be searched."
            )

        self._ensure_search_cache()

        assert self._matrix is not None
        assert self._norms is not None

        similarities = (
            self._matrix @ query_array
        ) / (
            self._norms * query_norm
        )

        similarities = np.clip(
            similarities,
            -1.0,
            1.0,
        )

        candidate_count = min(top_k, len(self._matrix_chunk_ids))

        if candidate_count < len(self._matrix_chunk_ids):
            candidate_indices = np.argpartition(
                -similarities,
                candidate_count - 1,
            )[:candidate_count]
        else:
            candidate_indices = np.arange(
                len(self._matrix_chunk_ids)
            )

        ranked_indices = sorted(
            candidate_indices.tolist(),
            key=lambda index: (
                -float(similarities[index]),
                self._matrix_chunk_ids[index],
            ),
        )

        return [
            RetrievalResult(
                chunk=self._chunks[self._matrix_chunk_ids[index]],
                score=float(similarities[index]),
                rank=rank,
            )
            for rank, index in enumerate(
                ranked_indices,
                start=1,
            )
        ]
