
"""Tests for FastEmbed embedding provider."""

import math
from unittest.mock import MagicMock, patch

import pytest

from intelligence.rag.embeddings import (
    DEFAULT_DIMENSIONS,
    DEFAULT_MODEL_NAME,
    EmbeddingProviderError,
    FastEmbedProvider,
)


@pytest.fixture
def mock_fastembed():
    mock_model = MagicMock()

    with patch(
        "fastembed.TextEmbedding",
        return_value=mock_model,
        create=True,
    ) as mock_class:
        yield mock_class, mock_model


def test_provider_initializes_without_loading_model():
    provider = FastEmbedProvider()

    assert provider.model_name == DEFAULT_MODEL_NAME
    assert provider._model is None


def test_provider_rejects_invalid_batch_size():
    with pytest.raises(ValueError):
        FastEmbedProvider(batch_size=0)


def test_provider_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        FastEmbedProvider(expected_dimensions=0)


def test_embed_returns_normalized_vector(mock_fastembed):
    mock_class, mock_model = mock_fastembed

    mock_model.embed.return_value = iter(
        [[3.0, 4.0] + [0.0] * (DEFAULT_DIMENSIONS - 2)]
    )

    provider = FastEmbedProvider()

    result = provider.embed(
        "def calculate_total(): return 100",
        chunk_id="chunk-001",
    )

    mock_class.assert_called_once_with(
        model_name=DEFAULT_MODEL_NAME
    )

    assert result.chunk_id == "chunk-001"
    assert result.model_name == DEFAULT_MODEL_NAME
    assert result.dimensions == DEFAULT_DIMENSIONS

    magnitude = math.sqrt(sum(value**2 for value in result.values))
    assert magnitude == pytest.approx(1.0)


def test_embed_many_preserves_chunk_ids(mock_fastembed):
    _, mock_model = mock_fastembed

    mock_model.embed.return_value = iter(
        [
            [1.0] + [0.0] * (DEFAULT_DIMENSIONS - 1),
            [0.0, 1.0] + [0.0] * (DEFAULT_DIMENSIONS - 2),
        ]
    )

    provider = FastEmbedProvider()

    results = provider.embed_many(
        ["def first(): pass", "def second(): pass"],
        chunk_ids=["chunk-001", "chunk-002"],
    )

    assert len(results) == 2
    assert results[0].chunk_id == "chunk-001"
    assert results[1].chunk_id == "chunk-002"


def test_embed_many_rejects_mismatched_lengths():
    provider = FastEmbedProvider()

    with pytest.raises(ValueError):
        provider.embed_many(
            ["first", "second"],
            chunk_ids=["chunk-001"],
        )


def test_embed_rejects_empty_text():
    provider = FastEmbedProvider()

    with pytest.raises(ValueError):
        provider.embed("   ", chunk_id="chunk-001")


def test_embed_rejects_empty_chunk_id():
    provider = FastEmbedProvider()

    with pytest.raises(ValueError):
        provider.embed("some code", chunk_id=" ")


def test_embed_rejects_wrong_vector_dimensions(mock_fastembed):
    _, mock_model = mock_fastembed

    mock_model.embed.return_value = iter([[1.0, 2.0, 3.0]])

    provider = FastEmbedProvider()

    with pytest.raises(EmbeddingProviderError):
        provider.embed("some code", chunk_id="chunk-001")


def test_embed_rejects_zero_vector(mock_fastembed):
    _, mock_model = mock_fastembed

    mock_model.embed.return_value = iter(
        [[0.0] * DEFAULT_DIMENSIONS]
    )

    provider = FastEmbedProvider()

    with pytest.raises(EmbeddingProviderError):
        provider.embed("some code", chunk_id="chunk-001")


def test_embed_rejects_non_finite_values(mock_fastembed):
    _, mock_model = mock_fastembed

    vector = [1.0] * DEFAULT_DIMENSIONS
    vector[0] = float("nan")

    mock_model.embed.return_value = iter([vector])

    provider = FastEmbedProvider()

    with pytest.raises(EmbeddingProviderError):
        provider.embed("some code", chunk_id="chunk-001")


def test_empty_batch_returns_empty_tuple():
    provider = FastEmbedProvider()

    assert provider.embed_many([], chunk_ids=[]) == ()


def test_model_loading_failure_is_wrapped():
    provider = FastEmbedProvider()

    with patch(
        "fastembed.TextEmbedding",
        side_effect=RuntimeError("model unavailable"),
    ):
        with pytest.raises(EmbeddingProviderError):
            provider.embed("some code", chunk_id="chunk-001")
