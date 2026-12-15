
"""Repository-aware semantic and hybrid retrieval engine."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping

from intelligence.rag.embeddings import EmbeddingProvider
from intelligence.rag.models import (
    DocumentLanguage,
    EmbeddingVector,
    RetrievalResult,
)
from intelligence.rag.vector_store import InMemoryVectorStore
from py_rust_stemmers import SnowballStemmer


_TOKEN_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+"
)

_RRF_CONSTANT = 60
_BM25_K1 = 1.5
_BM25_B = 0.75
_ENGLISH_STEMMER = SnowballStemmer("english")

_DEFAULT_SOURCE_WEIGHTS = {
    "implementation": 1.0,
    "test": 0.90,
    "diagnostic": 0.80,
}

_SOURCE_CATEGORIES = frozenset(_DEFAULT_SOURCE_WEIGHTS)


class Retriever:
    """Retrieve relevant repository chunks using semantic and lexical search."""

    def __init__(
        self,
        vector_store: InMemoryVectorStore,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    @staticmethod
    def _source_category(file_path: str) -> str:
        """Classify repository files for optional source-aware ranking."""
        parts = file_path.replace("\\", "/").lower().split("/")
        filename = parts[-1]

        if (
            any(part in {"tests", "test"} for part in parts[:-1])
            or filename.startswith("test_")
            or filename.endswith("_test.py")
        ):
            return "test"

        if (
            filename.startswith("debug_")
            or (
                len(parts) >= 2
                and parts[0] == "scripts"
                and parts[1] in {"debug", "experiments"}
            )
        ):
            return "diagnostic"

        return "implementation"

    @staticmethod
    def _validate_weight(value: float, name: str) -> None:
        """Require a finite, non-negative numeric ranking weight."""
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be a finite non-negative number."
            )

    @classmethod
    def _validate_source_weights(
        cls,
        source_weights: Mapping[str, float] | None,
    ) -> dict[str, float]:
        """Validate optional per-source ranking multipliers."""
        if source_weights is None:
            return dict(_DEFAULT_SOURCE_WEIGHTS)

        if not isinstance(source_weights, Mapping):
            raise ValueError("source_weights must be a mapping.")

        if set(source_weights) != _SOURCE_CATEGORIES:
            raise ValueError(
                "source_weights must define exactly "
                "implementation, test, and diagnostic."
            )

        normalized: dict[str, float] = {}

        for category, weight in source_weights.items():
            cls._validate_weight(
                weight,
                f"source_weights[{category!r}]",
            )
            normalized[category] = float(weight)

        if not any(normalized.values()):
            raise ValueError(
                "At least one source weight must be greater than zero."
            )

        return normalized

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
            raise ValueError(
                "file_path must be a non-empty string."
            )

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

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tokenize code identifiers and add normalized lexical forms."""
        if not isinstance(text, str):
            return []

        tokens: list[str] = []
        seen: set[str] = set()

        def add_token(
            token: str,
            *,
            stem: bool = False,
        ) -> None:
            normalized = token.lower()

            if normalized and normalized not in seen:
                tokens.append(normalized)
                seen.add(normalized)

            if stem and normalized:
                stemmed = _ENGLISH_STEMMER.stem_word(
                    normalized
                )

                if stemmed and stemmed not in seen:
                    tokens.append(stemmed)
                    seen.add(stemmed)

        for match in _TOKEN_PATTERN.findall(text):
            # Preserve the original identifier.
            add_token(match)

            # Split snake_case, camelCase and PascalCase.
            parts = re.sub(
                r"([a-z0-9])([A-Z])",
                r"\1 \2",
                match,
            )

            parts = re.sub(
                r"([A-Z])([A-Z][a-z])",
                r"\1 \2",
                parts,
            )

            components = re.split(r"[_\W]+", parts)

            for component in components:
                if component:
                    add_token(component, stem=True)

        return tokens

    @staticmethod
    def _bm25_scores(
        query_tokens: list[str],
        chunks: tuple,
    ) -> dict[str, float]:
        """Calculate BM25-style lexical scores for all chunks."""
        if not query_tokens or not chunks:
            return {}

        tokenized_documents: dict[str, list[str]] = {}

        for chunk in chunks:
            searchable_text = " ".join(
                (
                    chunk.file_path,
                    chunk.symbol_name or "",
                    chunk.content,
                )
            )

            tokenized_documents[chunk.chunk_id] = (
                Retriever._tokenize(searchable_text)
            )

        document_count = len(tokenized_documents)

        if document_count == 0:
            return {}

        document_lengths = {
            chunk_id: len(tokens)
            for chunk_id, tokens in tokenized_documents.items()
        }

        average_length = (
            sum(document_lengths.values()) / document_count
        )

        if average_length == 0:
            return {
                chunk_id: 0.0
                for chunk_id in tokenized_documents
            }

        document_frequencies: Counter[str] = Counter()

        for tokens in tokenized_documents.values():
            document_frequencies.update(set(tokens))

        query_frequency = Counter(query_tokens)
        scores: dict[str, float] = {}

        for chunk_id, tokens in tokenized_documents.items():
            term_frequencies = Counter(tokens)
            document_length = document_lengths[chunk_id]
            score = 0.0

            for term, query_count in query_frequency.items():
                frequency = term_frequencies.get(term, 0)

                if frequency == 0:
                    continue

                document_frequency = document_frequencies[term]

                inverse_document_frequency = math.log(
                    1.0
                    + (
                        document_count
                        - document_frequency
                        + 0.5
                    )
                    / (
                        document_frequency + 0.5
                    )
                )

                length_normalization = (
                    _BM25_K1
                    * (
                        1.0
                        - _BM25_B
                        + _BM25_B
                        * document_length
                        / average_length
                    )
                )

                term_score = (
                    inverse_document_frequency
                    * frequency
                    * (_BM25_K1 + 1.0)
                    / (frequency + length_normalization)
                )

                score += query_count * term_score

            scores[chunk_id] = score

        return scores

    @staticmethod
    def _rank_lexical_results(
        chunks: tuple,
        scores: dict[str, float],
    ) -> list[str]:
        """Return deterministic lexical ranking."""
        return [
            chunk.chunk_id
            for chunk in sorted(
                chunks,
                key=lambda chunk: (
                    -scores.get(chunk.chunk_id, 0.0),
                    chunk.chunk_id,
                ),
            )
            if scores.get(chunk.chunk_id, 0.0) > 0.0
        ]

    @staticmethod
    def _rank_symbol_results(
        query_tokens: list[str],
        chunks: tuple,
        *,
        semantic_ranks: dict[str, int] | None = None,
        lexical_ranks: dict[str, int] | None = None,
    ) -> list[str]:
        """Rank chunks by symbol overlap, then semantic and lexical rank."""
        if not query_tokens or not chunks:
            return []

        semantic_ranks = semantic_ranks or {}
        lexical_ranks = lexical_ranks or {}

        query_token_set = set(query_tokens)
        matches = []

        for chunk in chunks:
            if not chunk.symbol_name:
                continue

            symbol_tokens = set(
                Retriever._tokenize(chunk.symbol_name)
            )

            overlap = len(
                query_token_set.intersection(symbol_tokens)
            )

            if overlap > 0:
                matches.append((
                    overlap,
                    semantic_ranks.get(chunk.chunk_id, 10**18),
                    lexical_ranks.get(chunk.chunk_id, 10**18),
                    chunk.chunk_id,
                ))

        matches.sort(
            key=lambda item: (
                -item[0],
                item[1],
                item[2],
                item[3],
            )
        )

        return [
            chunk_id
            for _, _, _, chunk_id in matches
        ]

    def _apply_filters(
        self,
        results: list[RetrievalResult],
        *,
        language: DocumentLanguage | None,
        normalized_path: str | None,
        top_k: int,
    ) -> list[RetrievalResult]:
        filtered = [
            result
            for result in results
            if (
                language is None
                or result.chunk.language == language
            )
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

        candidates = self.vector_store.search(
            query_embedding,
            top_k=self.vector_store.count or top_k,
        )

        return self._apply_filters(
            candidates,
            language=language,
            normalized_path=normalized_path,
            top_k=top_k,
        )

    def retrieve_text(
        self,
        query: str,
        *,
        top_k: int = 5,
        language: DocumentLanguage | None = None,
        file_path: str | None = None,
    ) -> list[RetrievalResult]:
        """Embed a natural-language query and perform semantic retrieval."""
        query_embedding = self._embed_query(query, top_k)

        return self.retrieve(
            query_embedding,
            top_k=top_k,
            language=language,
            file_path=file_path,
        )

    def retrieve_hybrid_text(
        self,
        query: str,
        *,
        top_k: int = 5,
        language: DocumentLanguage | None = None,
        file_path: str | None = None,
        rrf_constant: int = _RRF_CONSTANT,
        source_aware: bool = False,
        semantic_weight: float = 1.0,
        lexical_weight: float = 1.0,
        symbol_weight: float = 0.0,
        source_weights: Mapping[str, float] | None = None,
    ) -> list[RetrievalResult]:
        """Combine semantic, lexical, and optional symbol rankings with RRF.

        Symbol ranking is disabled by default. Source multipliers are
        applied only when source_aware is enabled.
        """
        self._validate_top_k(top_k)

        if (
            isinstance(rrf_constant, bool)
            or not isinstance(rrf_constant, int)
            or rrf_constant <= 0
        ):
            raise ValueError(
                "rrf_constant must be a positive integer."
            )

        if not isinstance(source_aware, bool):
            raise ValueError(
                "source_aware must be a boolean."
            )

        self._validate_weight(
            semantic_weight,
            "semantic_weight",
        )
        self._validate_weight(
            lexical_weight,
            "lexical_weight",
        )
        self._validate_weight(
            symbol_weight,
            "symbol_weight",
        )

        if (
            semantic_weight == 0
            and lexical_weight == 0
            and symbol_weight == 0
        ):
            raise ValueError(
                "At least one ranking weight must be greater than zero."
            )

        normalized_source_weights = (
            self._validate_source_weights(source_weights)
        )

        normalized_path = self._normalize_file_path(file_path)
        query_embedding = self._embed_query(query, top_k)

        semantic_results = self.vector_store.search(
            query_embedding,
            top_k=self.vector_store.count or top_k,
        )

        all_chunks = self.vector_store.all_chunks()

        eligible_chunks = tuple(
            chunk
            for chunk in all_chunks
            if (
                language is None
                or chunk.language == language
            )
            and (
                normalized_path is None
                or chunk.file_path == normalized_path
            )
        )

        eligible_ids = {
            chunk.chunk_id
            for chunk in eligible_chunks
        }

        semantic_ids = [
            result.chunk.chunk_id
            for result in semantic_results
            if result.chunk.chunk_id in eligible_ids
        ]

        query_tokens = self._tokenize(query)

        lexical_scores = self._bm25_scores(
            query_tokens,
            eligible_chunks,
        )

        lexical_ids = self._rank_lexical_results(
            eligible_chunks,
            lexical_scores,
        )

        fused_scores: dict[str, float] = {}

        # Semantic RRF contribution.
        for rank, chunk_id in enumerate(
            semantic_ids,
            start=1,
        ):
            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + float(semantic_weight)
                / (rrf_constant + rank)
            )

        # Lexical BM25 RRF contribution.
        for rank, chunk_id in enumerate(
            lexical_ids,
            start=1,
        ):
            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + float(lexical_weight)
                / (rrf_constant + rank)
            )

        # Optional symbol-name RRF contribution.
        if symbol_weight > 0:
            semantic_ranks = {
                chunk_id: rank
                for rank, chunk_id in enumerate(
                    semantic_ids,
                    start=1,
                )
            }

            lexical_ranks = {
                chunk_id: rank
                for rank, chunk_id in enumerate(
                    lexical_ids,
                    start=1,
                )
            }

            symbol_ids = self._rank_symbol_results(
                query_tokens,
                eligible_chunks,
                semantic_ranks=semantic_ranks,
                lexical_ranks=lexical_ranks,
            )

            for rank, chunk_id in enumerate(
                symbol_ids,
                start=1,
            ):
                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0.0)
                    + float(symbol_weight)
                    / (rrf_constant + rank)
                )

        chunk_lookup = {
            chunk.chunk_id: chunk
            for chunk in eligible_chunks
        }

        final_scores: dict[str, float] = {}

        for chunk_id, score in fused_scores.items():
            if source_aware:
                category = self._source_category(
                    chunk_lookup[chunk_id].file_path
                )

                score *= normalized_source_weights[category]

            final_scores[chunk_id] = score

        ranked_ids = sorted(
            final_scores,
            key=lambda chunk_id: (
                -final_scores[chunk_id],
                chunk_id,
            ),
        )[:top_k]

        return [
            RetrievalResult(
                chunk=chunk_lookup[chunk_id],
                score=final_scores[chunk_id],
                rank=rank,
            )
            for rank, chunk_id in enumerate(
                ranked_ids,
                start=1,
            )
        ]

    def _embed_query(
        self,
        query: str,
        top_k: int,
    ) -> EmbeddingVector:
        """Validate and embed a natural-language query."""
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

        return self.embedding_provider.embed(
            query,
            chunk_id="__retrieval_query__",
        )
