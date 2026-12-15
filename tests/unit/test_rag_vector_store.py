
import pytest
import numpy as np

from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    EmbeddingVector,
)
from intelligence.rag.vector_store import (
    InMemoryVectorStore,
    VectorStoreError,
)


def make_chunk(chunk_id: str) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        document_id="document-001",
        file_path="src/main.py",
        language=DocumentLanguage.PYTHON,
        chunk_type=ChunkType.FUNCTION,
        symbol_name="calculate",
        content="def calculate():\n    return 42",
        start_line=1,
        end_line=2,
    )


def make_embedding(
    chunk_id: str,
    values: tuple[float, ...],
) -> EmbeddingVector:
    return EmbeddingVector(
        chunk_id=chunk_id,
        model_name="test-model",
        dimensions=len(values),
        values=values,
    )


def test_upsert_and_get_chunk():
    store = InMemoryVectorStore()
    chunk = make_chunk("chunk-001")
    embedding = make_embedding("chunk-001", (1.0, 0.0))

    store.upsert(chunk, embedding)

    assert store.count == 1
    assert store.get("chunk-001") == chunk


def test_upsert_rejects_mismatched_chunk_id():
    store = InMemoryVectorStore()

    with pytest.raises(VectorStoreError):
        store.upsert(
            make_chunk("chunk-001"),
            make_embedding("chunk-002", (1.0, 0.0)),
        )


def test_upsert_rejects_inconsistent_dimensions():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    with pytest.raises(VectorStoreError):
        store.upsert(
            make_chunk("chunk-002"),
            make_embedding("chunk-002", (1.0, 0.0, 0.0)),
        )


def test_search_ranks_by_cosine_similarity():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-a"),
        make_embedding("chunk-a", (1.0, 0.0)),
    )
    store.upsert(
        make_chunk("chunk-b"),
        make_embedding("chunk-b", (0.0, 1.0)),
    )
    store.upsert(
        make_chunk("chunk-c"),
        make_embedding("chunk-c", (0.8, 0.2)),
    )

    results = store.search(
        make_embedding("query", (1.0, 0.0)),
        top_k=3,
    )

    assert [result.chunk.chunk_id for result in results] == [
        "chunk-a",
        "chunk-c",
        "chunk-b",
    ]
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(1.0)


def test_search_returns_empty_for_empty_store():
    store = InMemoryVectorStore()

    results = store.search(
        make_embedding("query", (1.0, 0.0))
    )

    assert results == []


def test_search_rejects_dimension_mismatch():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    with pytest.raises(VectorStoreError):
        store.search(
            make_embedding("query", (1.0, 0.0, 0.0))
        )


def test_search_rejects_zero_query_vector():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    with pytest.raises(VectorStoreError):
        store.search(
            make_embedding("query", (0.0, 0.0))
        )


def test_delete_removes_chunk_and_vector():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    assert store.delete("chunk-001") is True
    assert store.count == 0
    assert store.get("chunk-001") is None
    assert store.delete("chunk-001") is False


def test_clear_removes_all_entries():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    store.clear()

    assert store.count == 0


def test_search_rejects_invalid_top_k():
    store = InMemoryVectorStore()

    with pytest.raises(ValueError):
        store.search(
            make_embedding("query", (1.0, 0.0)),
            top_k=0,
        )


def test_search_reuses_cached_matrix(monkeypatch):
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )
    store.upsert(
        make_chunk("chunk-002"),
        make_embedding("chunk-002", (0.0, 1.0)),
    )

    original_asarray = np.asarray
    matrix_conversions = 0

    def tracking_asarray(*args, **kwargs):
        nonlocal matrix_conversions

        result = original_asarray(*args, **kwargs)

        if (
            isinstance(args[0], list)
            and args[0]
            and isinstance(args[0][0], (tuple, list))
        ):
            matrix_conversions += 1

        return result

    monkeypatch.setattr(np, "asarray", tracking_asarray)

    query = make_embedding("query", (1.0, 0.0))

    store.search(query)
    first_count = matrix_conversions

    store.search(query)

    assert matrix_conversions == first_count


def test_upsert_invalidates_cached_matrix():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    query = make_embedding("query", (1.0, 0.0))

    first_results = store.search(query)

    store.upsert(
        make_chunk("chunk-002"),
        make_embedding("chunk-002", (0.0, 1.0)),
    )

    second_results = store.search(query)

    assert len(first_results) == 1
    assert len(second_results) == 2


def test_delete_invalidates_cached_matrix():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )
    store.upsert(
        make_chunk("chunk-002"),
        make_embedding("chunk-002", (0.0, 1.0)),
    )

    query = make_embedding("query", (1.0, 0.0))

    store.search(query)
    store.delete("chunk-001")

    results = store.search(
        make_embedding("query", (0.0, 1.0))
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "chunk-002"


def test_clear_invalidates_cached_matrix():
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("chunk-001"),
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    query = make_embedding("query", (1.0, 0.0))

    store.search(query)
    store.clear()

    assert store.count == 0
    assert store.search(query) == []


def test_all_chunks_returns_every_indexed_chunk():
    store = InMemoryVectorStore()

    first = make_chunk("chunk-001")
    second = make_chunk("chunk-002")

    store.upsert(
        first,
        make_embedding("chunk-001", (1.0, 0.0)),
    )
    store.upsert(
        second,
        make_embedding("chunk-002", (0.0, 1.0)),
    )

    chunks = store.all_chunks()

    assert chunks == (first, second)
    assert len(chunks) == 2


def test_all_chunks_returns_snapshot_after_mutation():
    store = InMemoryVectorStore()

    first = make_chunk("chunk-001")

    store.upsert(
        first,
        make_embedding("chunk-001", (1.0, 0.0)),
    )

    snapshot = store.all_chunks()

    store.delete("chunk-001")

    assert snapshot == (first,)
    assert store.all_chunks() == ()


def test_all_chunks_returns_empty_tuple_for_empty_store():
    store = InMemoryVectorStore()

    assert store.all_chunks() == ()
