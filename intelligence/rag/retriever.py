
"""Repository-aware semantic retrieval engine."""

from __future__ import annotations

from intelligence.rag.embeddings import EmbeddingProvider
from intelligence.rag.models import (
    DocumentLanguage,
    EmbeddingVector,
    RetrievalResult,
)
from intelligence.rag.vector_store import InMemoryVectorStore


class Retriever:
    """Retrieve relevant repository chunks using semantic embeddings."""

    def __init__(
        self,
        vector_store: InMemoryVectorStore,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

    @staticmethod
    def _normalize_file_path(
        file_path: str | None,
    ) -> str | None:
        if file_path is None:
            return None

        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("file_path must be a non-empty string.")

        normalized = file_path.replace("\\", "/")

        if (
            normalized.startswith("/")
            or ".." in normalized.split("/")
            or normalized == "."
        ):
            raise ValueError(
                "file_path must be repository-relative."
            )

        return normalized

    def retrieve(
        self,
        query_embedding: EmbeddingVector,
        *,
        top_k: int = 5,
        language: DocumentLanguage | None = None,
        file_path: str | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve chunks using a precomputed query embedding."""
        self._validate_top_k(top_k)
        normalized_path = self._normalize_file_path(file_path)

        # Retrieve all candidates before filtering so filters do not
        # accidentally reduce the number of eligible results.
        candidates = self.vector_store.search(
            query_embedding,
            top_k=self.vector_store.count or top_k,
        )

        filtered = [
            result
            for result in candidates
            if (language is None or result.chunk.language == language)
            and (
                normalized_path is None
                or result.chunk.file_path == normalized_path
            )
        ]

        return [
            result.model_copy(update={"rank": rank})
            for rank, result in enumerate(
                filtered[:top_k],
                start=1,
            )
        ]

    def retrieve_text(
        self,
        query: str,
        *,
        top_k: int = 5,
        language: DocumentLanguage | None = None,
        file_path: str | None = None,
    ) -> list[RetrievalResult]:
        """Embed a natural-language query and retrieve relevant code."""
        self._validate_top_k(top_k)

        if self.embedding_provider is None:
            raise RuntimeError(
                "Text retrieval requires an embedding provider."
            )

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            self.vector_store.model_name is not None
            and self.embedding_provider.model_name
            != self.vector_store.model_name
        ):
            raise ValueError(
                "Query embedding provider does not match "
                "the vector store model."
            )

        query_embedding = self.embedding_provider.embed(
            query,
            chunk_id="__retrieval_query__",
        )

        return self.retrieve(
            query_embedding,
            top_k=top_k,
            language=language,
            file_path=file_path,
        )
