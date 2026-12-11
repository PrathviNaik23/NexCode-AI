
from pathlib import Path

from intelligence.rag import (
    EmbeddingVector,
    InMemoryVectorStore,
    Retriever,
    chunk_document,
    ingest_repository,
)


class FakeEmbeddingProvider:
    """Deterministic embedding provider for testing."""

    @property
    def model_name(self) -> str:
        return "fake-test-model"

    def embed(
        self,
        text: str,
        *,
        chunk_id: str,
    ) -> EmbeddingVector:
        normalized = text.lower()

        # Simple deterministic test features, not semantic embeddings.
        values = (
            float("calculate" in normalized),
            float("database" in normalized),
            float("authentication" in normalized),
        )

        if not any(values):
            values = (1.0, 0.0, 0.0)

        return EmbeddingVector(
            chunk_id=chunk_id,
            model_name=self.model_name,
            dimensions=len(values),
            values=values,
        )


def test_repository_rag_end_to_end(tmp_path: Path) -> None:
    source = tmp_path / "main.py"
    source.write_text(
        "def calculate_total():\n"
        "    return 100\n\n"
        "def connect_database():\n"
        "    return True\n",
        encoding="utf-8",
    )

    documents = ingest_repository(tmp_path)

    assert len(documents) == 1

    chunks = chunk_document(documents[0])

    assert len(chunks) == 2

    provider = FakeEmbeddingProvider()
    store = InMemoryVectorStore()

    for chunk in chunks:
        embedding = provider.embed(
            chunk.content,
            chunk_id=chunk.chunk_id,
        )
        store.upsert(chunk, embedding)

    retriever = Retriever(store)

    query_embedding = provider.embed(
        "I need to calculate a value",
        chunk_id="query",
    )

    results = retriever.retrieve(
        query_embedding,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk.symbol_name == "calculate_total"
    assert results[0].rank == 1


def test_rag_pipeline_returns_empty_for_empty_repository(
    tmp_path: Path,
) -> None:
    documents = ingest_repository(tmp_path)

    assert documents == []

    store = InMemoryVectorStore()
    assert store.count == 0


def test_rag_pipeline_preserves_source_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "service.py"
    source.write_text(
        "def authenticate():\n"
        "    return True\n",
        encoding="utf-8",
    )

    document = ingest_repository(tmp_path)[0]
    chunks = chunk_document(document)

    chunk = chunks[0]

    assert chunk.file_path == "service.py"
    assert chunk.start_line == 1
    assert chunk.end_line == 2
    assert chunk.document_id == document.document_id
