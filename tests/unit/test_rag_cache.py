
from pathlib import Path

import pytest

from intelligence.rag.cache import (
    EmbeddingCacheError,
    SQLiteEmbeddingCache,
)
from intelligence.rag.models import EmbeddingVector


MODEL = "test-embedding-model"


def make_embedding(
    chunk_id: str,
    values: tuple[float, ...] = (0.6, 0.8),
    model_name: str = MODEL,
) -> EmbeddingVector:
    return EmbeddingVector(
        chunk_id=chunk_id,
        model_name=model_name,
        dimensions=len(values),
        values=values,
    )


@pytest.fixture
def cache(tmp_path: Path) -> SQLiteEmbeddingCache:
    return SQLiteEmbeddingCache(
        tmp_path / "embeddings.sqlite3"
    )


def test_cache_starts_empty(cache):
    assert cache.count == 0


def test_cache_stores_and_retrieves_embedding(cache):
    text = "def calculate_total(price, tax): return price + tax"
    embedding = make_embedding("chunk-1")

    cache.set_many([text], [embedding])

    results = cache.get_many(
        [text],
        chunk_ids=["chunk-1"],
        model_name=MODEL,
    )

    assert len(results) == 1
    assert results[0] is not None
    assert results[0].chunk_id == "chunk-1"
    assert results[0].values == pytest.approx(
        embedding.values,
        abs=1e-6,
    )
    assert results[0].model_name == MODEL


def test_cache_returns_none_for_missing_embedding(cache):
    results = cache.get_many(
        ["def missing(): pass"],
        chunk_ids=["missing-1"],
        model_name=MODEL,
    )

    assert results == (None,)


def test_cache_detects_changed_content(cache):
    original = "def calculate(): return 10"
    modified = "def calculate(): return 100"

    cache.set_many(
        [original],
        [make_embedding("chunk-1")],
    )

    results = cache.get_many(
        [modified],
        chunk_ids=["chunk-1"],
        model_name=MODEL,
    )

    assert results == (None,)


def test_cache_isolates_embedding_models(cache):
    text = "def calculate(): return 10"

    cache.set_many(
        [text],
        [make_embedding("chunk-1", model_name=MODEL)],
    )

    results = cache.get_many(
        [text],
        chunk_ids=["chunk-1"],
        model_name="different-model",
    )

    assert results == (None,)


def test_cache_supports_different_chunk_ids_for_same_content(cache):
    text = "def calculate(): return 10"

    cache.set_many(
        [text],
        [make_embedding("original-chunk")],
    )

    results = cache.get_many(
        [text],
        chunk_ids=["new-chunk"],
        model_name=MODEL,
    )

    assert results[0] is not None
    assert results[0].chunk_id == "new-chunk"


def test_cache_persists_after_reopening_database(tmp_path):
    database = tmp_path / "persistent.sqlite3"

    first_cache = SQLiteEmbeddingCache(database)

    text = "def calculate(): return 10"
    embedding = make_embedding("chunk-1")

    first_cache.set_many([text], [embedding])

    second_cache = SQLiteEmbeddingCache(database)

    results = second_cache.get_many(
        [text],
        chunk_ids=["chunk-1"],
        model_name=MODEL,
    )

    assert results[0] is not None
    assert results[0].values == pytest.approx(
        embedding.values,
        abs=1e-6,
    )


def test_cache_supports_batch_operations(cache):
    texts = [
        "def first(): return 1",
        "def second(): return 2",
        "def third(): return 3",
    ]

    embeddings = [
        make_embedding("chunk-1"),
        make_embedding("chunk-2", (1.0, 0.0)),
        make_embedding("chunk-3", (0.0, 1.0)),
    ]

    cache.set_many(texts, embeddings)

    results = cache.get_many(
        texts,
        chunk_ids=["chunk-1", "chunk-2", "chunk-3"],
        model_name=MODEL,
    )

    assert len(results) == 3
    assert all(result is not None for result in results)


def test_cache_clear_removes_all_entries(cache):
    cache.set_many(
        ["def calculate(): return 10"],
        [make_embedding("chunk-1")],
    )

    assert cache.count == 1

    cache.clear()

    assert cache.count == 0


def test_cache_rejects_mismatched_batch_lengths(cache):
    with pytest.raises(ValueError):
        cache.set_many(
            ["first", "second"],
            [make_embedding("chunk-1")],
        )


def test_cache_rejects_invalid_embedding_dimensions(tmp_path):
    cache = SQLiteEmbeddingCache(
        tmp_path / "invalid.sqlite3"
    )

    invalid = EmbeddingVector.model_construct(
        chunk_id="invalid",
        model_name=MODEL,
        dimensions=3,
        values=(0.6, 0.8),
    )

    with pytest.raises(ValueError):
        cache.set_many(
            ["def calculate(): pass"],
            [invalid],
        )


def test_cache_rejects_empty_text(cache):
    with pytest.raises(ValueError):
        cache.get_many(
            [""],
            chunk_ids=["chunk-1"],
            model_name=MODEL,
        )


def test_memory_cache_persists_between_operations():
    memory_cache = SQLiteEmbeddingCache(":memory:")

    try:
        text = "def calculate(): return 42"
        embedding = make_embedding("memory-chunk")

        memory_cache.set_many([text], [embedding])

        results = memory_cache.get_many(
            [text],
            chunk_ids=["memory-chunk"],
            model_name=MODEL,
        )

        assert results[0] is not None
        assert results[0].values == pytest.approx(
            embedding.values,
            abs=1e-6,
        )
        assert memory_cache.count == 1
    finally:
        memory_cache.close()


def test_cache_supports_large_batches(cache):
    total = 1200

    texts = [
        f"def function_{index}(): return {index}"
        for index in range(total)
    ]

    embeddings = [
        make_embedding(
            f"chunk-{index}",
            (0.6, 0.8),
        )
        for index in range(total)
    ]

    chunk_ids = [
        f"chunk-{index}"
        for index in range(total)
    ]

    cache.set_many(texts, embeddings)

    results = cache.get_many(
        texts,
        chunk_ids=chunk_ids,
        model_name=MODEL,
    )

    assert len(results) == total
    assert all(result is not None for result in results)
    assert cache.count == total


@pytest.mark.parametrize(
    "chunk_id",
    ["", " ", None, 123],
)
def test_cache_rejects_invalid_chunk_ids(cache, chunk_id):
    with pytest.raises(ValueError):
        cache.get_many(
            ["def calculate(): return 1"],
            chunk_ids=[chunk_id],
            model_name=MODEL,
        )


def test_cache_rejects_zero_vector(cache):
    invalid = make_embedding(
        "zero-chunk",
        (0.0, 0.0),
    )

    with pytest.raises(ValueError):
        cache.set_many(
            ["def calculate(): return 1"],
            [invalid],
        )

    assert cache.count == 0


def test_cache_rejects_float32_overflow(cache):
    invalid = make_embedding(
        "overflow-chunk",
        (1e100, 1.0),
    )

    with pytest.raises(ValueError):
        cache.set_many(
            ["def calculate(): return 1"],
            [invalid],
        )

    assert cache.count == 0
