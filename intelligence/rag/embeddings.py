
"""Embedding providers for repository-aware RAG."""

from __future__ import annotations

import math
from threading import Lock
from typing import Protocol, Sequence, runtime_checkable

from intelligence.rag.models import EmbeddingVector


DEFAULT_MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"
DEFAULT_DIMENSIONS = 768


class EmbeddingProviderError(RuntimeError):
    """Raised when an embedding provider cannot generate valid embeddings."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Contract that embedding providers must implement."""

    @property
    def model_name(self) -> str:
        """Return the provider's embedding model identifier."""
        ...

    def embed(
        self,
        text: str,
        *,
        chunk_id: str,
    ) -> EmbeddingVector:
        """Generate an embedding for one text chunk."""
        ...


class FastEmbedProvider:
    """Generate normalized code embeddings using FastEmbed."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        batch_size: int = 32,
        expected_dimensions: int | None = DEFAULT_DIMENSIONS,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be an integer.")

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if expected_dimensions is not None:
            if (
                isinstance(expected_dimensions, bool)
                or not isinstance(expected_dimensions, int)
                or expected_dimensions < 1
            ):
                raise ValueError(
                    "expected_dimensions must be a positive integer or None."
                )

        self._model_name = model_name.strip()
        self._batch_size = batch_size
        self._expected_dimensions = expected_dimensions

        # The model is loaded only when the first embedding is requested.
        self._model = None
        self._model_lock = Lock()

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""
        return self._model_name

    def _get_model(self):
        """Load FastEmbed lazily and reuse the loaded model."""
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self._model is not None:
                return self._model

            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self._model_name
                )

            except Exception as exc:
                raise EmbeddingProviderError(
                    f"Could not load embedding model "
                    f"'{self._model_name}': {exc}"
                ) from exc

        return self._model

    @staticmethod
    def _validate_text(text: str, index: int) -> None:
        if not isinstance(text, str):
            raise ValueError(
                f"Text at index {index} must be a string."
            )

        if not text.strip():
            raise ValueError(
                f"Text at index {index} cannot be empty."
            )

    @staticmethod
    def _validate_chunk_id(chunk_id: str, index: int) -> None:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"Chunk ID at index {index} must be a non-empty string."
            )

    def _normalize_vector(self, raw_vector) -> tuple[float, ...]:
        """Convert a model output into a finite unit-length vector."""
        try:
            if hasattr(raw_vector, "tolist"):
                raw_vector = raw_vector.tolist()

            values = tuple(float(value) for value in raw_vector)

        except (TypeError, ValueError, OverflowError) as exc:
            raise EmbeddingProviderError(
                "The embedding model returned an invalid vector."
            ) from exc

        if not values:
            raise EmbeddingProviderError(
                "The embedding model returned an empty vector."
            )

        if not all(math.isfinite(value) for value in values):
            raise EmbeddingProviderError(
                "The embedding model returned non-finite values."
            )

        if (
            self._expected_dimensions is not None
            and len(values) != self._expected_dimensions
        ):
            raise EmbeddingProviderError(
                f"Expected {self._expected_dimensions} dimensions, "
                f"but received {len(values)}."
            )

        magnitude = math.sqrt(sum(value * value for value in values))

        if magnitude == 0:
            raise EmbeddingProviderError(
                "The embedding model returned a zero vector."
            )

        return tuple(value / magnitude for value in values)

    def embed(
        self,
        text: str,
        *,
        chunk_id: str,
    ) -> EmbeddingVector:
        """Generate an embedding for one text chunk."""
        results = self.embed_many(
            [text],
            chunk_ids=[chunk_id],
        )
        return results[0]

    def embed_many(
        self,
        texts: Sequence[str],
        *,
        chunk_ids: Sequence[str],
    ) -> tuple[EmbeddingVector, ...]:
        """Generate embeddings for multiple texts in batches."""
        if isinstance(texts, (str, bytes)):
            raise ValueError("texts must be a sequence of strings.")

        if isinstance(chunk_ids, (str, bytes)):
            raise ValueError("chunk_ids must be a sequence of strings.")

        texts = tuple(texts)
        chunk_ids = tuple(chunk_ids)

        if not texts:
            if chunk_ids:
                raise ValueError(
                    "chunk_ids must be empty when texts is empty."
                )
            return ()

        if len(texts) != len(chunk_ids):
            raise ValueError(
                "texts and chunk_ids must have the same length."
            )

        for index, (text, chunk_id) in enumerate(
            zip(texts, chunk_ids)
        ):
            self._validate_text(text, index)
            self._validate_chunk_id(chunk_id, index)

        model = self._get_model()

        try:
            raw_vectors = model.embed(
                list(texts),
                batch_size=self._batch_size,
            )

            results = []

            for index, raw_vector in enumerate(raw_vectors):
                if index >= len(texts):
                    raise EmbeddingProviderError(
                        "The model returned more vectors than requested."
                    )

                values = self._normalize_vector(raw_vector)

                results.append(
                    EmbeddingVector(
                        chunk_id=chunk_ids[index],
                        model_name=self._model_name,
                        dimensions=len(values),
                        values=values,
                    )
                )

        except EmbeddingProviderError:
            raise

        except Exception as exc:
            raise EmbeddingProviderError(
                f"Embedding generation failed: {exc}"
            ) from exc

        if len(results) != len(texts):
            raise EmbeddingProviderError(
                f"Expected {len(texts)} embeddings, "
                f"but received {len(results)}."
            )

        return tuple(results)
