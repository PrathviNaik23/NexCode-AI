
import pytest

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
