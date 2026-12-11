
import pytest

from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    EmbeddingVector,
)
from intelligence.rag.retriever import Retriever
from intelligence.rag.vector_store import InMemoryVectorStore
from unittest.mock import Mock

from intelligence.rag.embeddings import EmbeddingProviderError

def make_chunk(
    chunk_id: str,
    *,
    file_path: str = "src/main.py",
    language: DocumentLanguage = DocumentLanguage.PYTHON,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        file_path=file_path,
        language=language,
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


@pytest.fixture
def populated_retriever() -> Retriever:
    store = InMemoryVectorStore()

    store.upsert(
        make_chunk("python-main"),
        make_embedding("python-main", (1.0, 0.0)),
    )
    store.upsert(
        make_chunk(
            "python-utils",
            file_path="src/utils.py",
        ),
        make_embedding("python-utils", (0.9, 0.1)),
    )
    store.upsert(
        make_chunk(
            "javascript-app",
            file_path="src/app.js",
            language=DocumentLanguage.JAVASCRIPT,
        ),
        make_embedding("javascript-app", (0.0, 1.0)),
    )

    return Retriever(store)


def test_retriever_returns_ranked_results(
    populated_retriever: Retriever,
) -> None:
    results = populated_retriever.retrieve(
        make_embedding("query", (1.0, 0.0)),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "python-main"
    assert results[0].rank == 1
    assert results[1].rank == 2


def test_retriever_filters_by_language(
    populated_retriever: Retriever,
) -> None:
    results = populated_retriever.retrieve(
        make_embedding("query", (1.0, 0.0)),
        language=DocumentLanguage.JAVASCRIPT,
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "javascript-app"


def test_retriever_filters_by_file_path(
    populated_retriever: Retriever,
) -> None:
    results = populated_retriever.retrieve(
        make_embedding("query", (1.0, 0.0)),
        file_path="src/utils.py",
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "python-utils"


def test_retriever_applies_language_and_path_filters(
    populated_retriever: Retriever,
) -> None:
    results = populated_retriever.retrieve(
        make_embedding("query", (1.0, 0.0)),
        language=DocumentLanguage.PYTHON,
        file_path="src/main.py",
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "python-main"


def test_retriever_returns_empty_for_unmatched_filter(
    populated_retriever: Retriever,
) -> None:
    results = populated_retriever.retrieve(
        make_embedding("query", (1.0, 0.0)),
        file_path="src/missing.py",
    )

    assert results == []


def test_retriever_rejects_invalid_top_k(
    populated_retriever: Retriever,
) -> None:
    with pytest.raises(ValueError):
        populated_retriever.retrieve(
            make_embedding("query", (1.0, 0.0)),
            top_k=0,
        )


@pytest.mark.parametrize(
    "file_path",
    [
        "/etc/passwd",
        "../outside.py",
        "src/../../outside.py",
    ],
)
def test_retriever_rejects_unsafe_file_paths(
    populated_retriever: Retriever,
    file_path: str,
) -> None:
    with pytest.raises(ValueError):
        populated_retriever.retrieve(
            make_embedding("query", (1.0, 0.0)),
            file_path=file_path,
        )


def test_retrieve_text_generates_query_embedding(
    populated_retriever: Retriever,
) -> None:
    provider = Mock()

    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    retriever = Retriever(
        populated_retriever.vector_store,
        embedding_provider=provider,
    )

    results = retriever.retrieve_text(
        "Find calculation functions",
        top_k=2,
    )

    provider.embed.assert_called_once_with(
        "Find calculation functions",
        chunk_id="__retrieval_query__",
    )

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "python-main"


def test_retrieve_text_applies_filters(
    populated_retriever: Retriever,
) -> None:
    provider = Mock()

    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    retriever = Retriever(
        populated_retriever.vector_store,
        embedding_provider=provider,
    )

    results = retriever.retrieve_text(
        "Find JavaScript functions",
        language=DocumentLanguage.JAVASCRIPT,
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "javascript-app"


def test_retrieve_text_rejects_missing_provider(
    populated_retriever: Retriever,
) -> None:
    with pytest.raises(RuntimeError):
        populated_retriever.retrieve_text("Find a function")


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_retrieve_text_rejects_empty_query(
    populated_retriever: Retriever,
    query: str,
) -> None:
    provider = Mock()
    provider.model_name = "test-model"

    retriever = Retriever(
        populated_retriever.vector_store,
        embedding_provider=provider,
    )

    with pytest.raises(ValueError):
        retriever.retrieve_text(query)


def test_retrieve_text_rejects_incompatible_model(
    populated_retriever: Retriever,
) -> None:
    provider = Mock()
    provider.model_name = "different-model"

    retriever = Retriever(
        populated_retriever.vector_store,
        embedding_provider=provider,
    )

    with pytest.raises(ValueError):
        retriever.retrieve_text("Find a function")

    provider.embed.assert_not_called()
