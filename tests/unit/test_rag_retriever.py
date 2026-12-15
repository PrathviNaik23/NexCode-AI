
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


def test_tokenize_splits_code_identifiers():
    tokens = Retriever._tokenize(
        "getUserProfile user_profile HTTPResponse"
    )

    assert "getuserprofile" in tokens
    assert "get" in tokens
    assert "user" in tokens
    assert "profile" in tokens
    assert "http" in tokens
    assert "response" in tokens


def test_bm25_scores_exact_identifier_match():
    chunks = (
        make_chunk("chunk-a"),
        make_chunk("chunk-b"),
    )

    chunks = (
        chunks[0].model_copy(
            update={
                "symbol_name": "calculate_revenue",
                "content": "def calculate_revenue(): return 100",
            }
        ),
        chunks[1].model_copy(
            update={
                "symbol_name": "load_database",
                "content": "def load_database(): return None",
            }
        ),
    )

    scores = Retriever._bm25_scores(
        ["calculate", "revenue"],
        chunks,
    )

    assert scores["chunk-a"] > scores["chunk-b"]


def test_bm25_returns_zero_for_unmatched_query():
    chunks = (make_chunk("chunk-a"),)

    scores = Retriever._bm25_scores(
        ["unrelatedterm"],
        chunks,
    )

    assert scores["chunk-a"] == 0.0


def test_hybrid_retrieval_returns_ranked_results():
    store = InMemoryVectorStore()

    exact_match = make_chunk("exact-match").model_copy(
        update={
            "symbol_name": "calculate_revenue",
            "content": "def calculate_revenue(): return 100",
        }
    )

    semantic_match = make_chunk("semantic-match").model_copy(
        update={
            "symbol_name": "process_data",
            "content": "def process_data(): return 42",
        }
    )

    store.upsert(
        exact_match,
        make_embedding("exact-match", (0.9, 0.1)),
    )

    store.upsert(
        semantic_match,
        make_embedding("semantic-match", (1.0, 0.0)),
    )

    provider = Mock()
    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    retriever = Retriever(
        store,
        embedding_provider=provider,
    )

    results = retriever.retrieve_hybrid_text(
        "calculate revenue",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].score >= results[1].score


def test_hybrid_retrieval_respects_language_filter():
    store = InMemoryVectorStore()

    python_chunk = make_chunk("python-chunk")

    javascript_chunk = make_chunk(
        "javascript-chunk",
        file_path="src/app.js",
        language=DocumentLanguage.JAVASCRIPT,
    )

    store.upsert(
        python_chunk,
        make_embedding("python-chunk", (1.0, 0.0)),
    )

    store.upsert(
        javascript_chunk,
        make_embedding("javascript-chunk", (0.0, 1.0)),
    )

    provider = Mock()
    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    retriever = Retriever(store, provider)

    results = retriever.retrieve_hybrid_text(
        "JavaScript calculate",
        language=DocumentLanguage.JAVASCRIPT,
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "javascript-chunk"


def test_hybrid_retrieval_respects_file_path_filter():
    store = InMemoryVectorStore()

    first = make_chunk("first")

    second = make_chunk(
        "second",
        file_path="src/utils.py",
    )

    store.upsert(
        first,
        make_embedding("first", (1.0, 0.0)),
    )

    store.upsert(
        second,
        make_embedding("second", (0.9, 0.1)),
    )

    provider = Mock()
    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    retriever = Retriever(store, provider)

    results = retriever.retrieve_hybrid_text(
        "calculate",
        file_path="src/utils.py",
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "second"


def test_hybrid_retrieval_rejects_invalid_rrf_constant(
    populated_retriever: Retriever,
):
    provider = Mock()
    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    retriever = Retriever(
        populated_retriever.vector_store,
        provider,
    )

    with pytest.raises(ValueError):
        retriever.retrieve_hybrid_text(
            "calculate",
            rrf_constant=0,
        )


def test_hybrid_retrieval_rejects_missing_provider(
    populated_retriever: Retriever,
):
    with pytest.raises(RuntimeError):
        populated_retriever.retrieve_hybrid_text(
            "calculate"
        )

def test_tokenize_removes_duplicate_tokens():
    tokens = Retriever._tokenize("repository files")

    assert tokens.count("repository") == 1
    assert tokens.count("files") == 1


def test_tokenize_adds_english_stems():
    tokens = Retriever._tokenize(
        "ingested ingesting files validated validation"
    )

    assert "ingest" in tokens
    assert "file" in tokens
    assert "valid" in tokens


def test_tokenize_preserves_original_code_identifiers():
    tokens = Retriever._tokenize("ingest_repository")

    assert "ingest_repository" in tokens
    assert "ingest" in tokens
    assert "repository" in tokens

def test_bm25_matches_morphological_variants():
    target = make_chunk("target").model_copy(
        update={
            "symbol_name": "ingest_repository",
            "content": "def ingest_repository(): pass",
        }
    )

    unrelated = make_chunk("unrelated").model_copy(
        update={
            "symbol_name": "load_database",
            "content": "def load_database(): pass",
        }
    )

    query_tokens = Retriever._tokenize(
        "How are repository files safely ingested?"
    )

    scores = Retriever._bm25_scores(
        query_tokens,
        (target, unrelated),
    )

    assert scores["target"] > scores["unrelated"]

@pytest.mark.parametrize("rrf_constant", [10, 60])
def test_hybrid_retrieval_uses_both_ranking_contributions(
    rrf_constant: int,
) -> None:
    store = InMemoryVectorStore()

    lexical_match = make_chunk("lexical-match").model_copy(
        update={
            "symbol_name": "calculate_revenue",
            "content": "def calculate_revenue(): return 100",
        }
    )

    semantic_match = make_chunk("semantic-match").model_copy(
        update={
            "symbol_name": "process_data",
            "content": "def process_data(): return 42",
        }
    )

    store.upsert(
        lexical_match,
        make_embedding("lexical-match", (0.9, 0.1)),
    )
    store.upsert(
        semantic_match,
        make_embedding("semantic-match", (1.0, 0.0)),
    )

    provider = Mock()
    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    retriever = Retriever(store, provider)

    results = retriever.retrieve_hybrid_text(
        "calculate revenue",
        top_k=2,
        rrf_constant=rrf_constant,
    )

    scores = {
        result.chunk.chunk_id: result.score
        for result in results
    }

    expected_lexical_score = (
        1 / (rrf_constant + 2)
        + 1 / (rrf_constant + 1)
    )
    expected_semantic_score = 1 / (rrf_constant + 1)

    assert scores["lexical-match"] == pytest.approx(
        expected_lexical_score
    )
    assert scores["semantic-match"] == pytest.approx(
        expected_semantic_score
    )
    assert results[0].chunk.chunk_id == "lexical-match"


def test_hybrid_retrieval_breaks_equal_score_ties_by_chunk_id() -> None:
    chunks = (
        make_chunk("chunk-b"),
        make_chunk("chunk-a"),
    )

    scores = {
        "chunk-b": 1.0,
        "chunk-a": 1.0,
    }

    ranked = Retriever._rank_lexical_results(chunks, scores)

    assert ranked == ["chunk-a", "chunk-b"]


def test_hybrid_retrieval_breaks_equal_fused_scores_by_chunk_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryVectorStore()

    for chunk_id in ("chunk-b", "chunk-a"):
        store.upsert(
            make_chunk(chunk_id),
            make_embedding(chunk_id, (1.0, 0.0)),
        )

    provider = Mock()
    provider.model_name = "test-model"
    provider.embed.return_value = make_embedding(
        "query",
        (1.0, 0.0),
    )

    monkeypatch.setattr(
        Retriever,
        "_bm25_scores",
        staticmethod(
            lambda query_tokens, chunks: {
                "chunk-a": 1.0,
                "chunk-b": 2.0,
            }
        ),
    )

    retriever = Retriever(store, provider)

    results = retriever.retrieve_hybrid_text(
        "calculate",
        top_k=2,
    )

    assert results[0].score == pytest.approx(results[1].score)
    assert [result.chunk.chunk_id for result in results] == [
        "chunk-a",
        "chunk-b",
    ]

@pytest.mark.parametrize(
    ("file_path", "expected"),
    [
        ("intelligence/rag/retriever.py", "implementation"),
        ("tests/unit/test_rag_retriever.py", "test"),
        ("test_main.py", "test"),
        ("src/main_test.py", "test"),
        ("scripts/debug_q02_retrieval.py", "diagnostic"),
        ("scripts/experiments/repository_retrieval.py", "diagnostic"),
        ("scripts/deploy.py", "implementation"),
    ],
)
def test_source_category(file_path, expected):
    assert Retriever._source_category(file_path) == expected


def test_symbol_ranking_prioritizes_matching_function_name():
    target = make_chunk("target").model_copy(
        update={"symbol_name": "ingest_repository"}
    )
    unrelated = make_chunk("unrelated").model_copy(
        update={"symbol_name": "load_database"}
    )

    ranked = Retriever._rank_symbol_results(
        Retriever._tokenize(
            "How are repository files safely ingested?"
        ),
        (unrelated, target),
    )

    assert ranked == ["target"]


def test_symbol_ranking_ignores_chunks_without_matching_symbols():
    chunks = (
        make_chunk("no-symbol"),
        make_chunk("unrelated").model_copy(
            update={"symbol_name": "load_database"}
        ),
    )

    ranked = Retriever._rank_symbol_results(
        Retriever._tokenize("repository ingestion"),
        chunks,
    )

    assert ranked == []


def test_symbol_ranking_uses_semantic_rank_as_first_tiebreaker():
    first = make_chunk("first").model_copy(
        update={"symbol_name": "ingest_repository"}
    )
    second = make_chunk("second").model_copy(
        update={"symbol_name": "ingest_repository"}
    )

    ranked = Retriever._rank_symbol_results(
        Retriever._tokenize("repository ingestion"),
        (first, second),
        semantic_ranks={
            "first": 2,
            "second": 1,
        },
        lexical_ranks={
            "first": 1,
            "second": 2,
        },
    )

    assert ranked == ["second", "first"]


def test_symbol_ranking_uses_lexical_rank_when_semantic_ranks_tie():
    first = make_chunk("first").model_copy(
        update={"symbol_name": "ingest_repository"}
    )
    second = make_chunk("second").model_copy(
        update={"symbol_name": "ingest_repository"}
    )

    ranked = Retriever._rank_symbol_results(
        Retriever._tokenize("repository ingestion"),
        (first, second),
        semantic_ranks={
            "first": 1,
            "second": 1,
        },
        lexical_ranks={
            "first": 2,
            "second": 1,
        },
    )

    assert ranked == ["second", "first"]

def test_symbol_ranking_uses_chunk_id_as_final_tiebreaker():
    first = make_chunk("z_chunk").model_copy(
        update={"symbol_name": "ingest_repository"}
    )
    second = make_chunk("a_chunk").model_copy(
        update={"symbol_name": "ingest_repository"}
    )

    ranked = Retriever._rank_symbol_results(
        Retriever._tokenize("repository ingestion"),
        (first, second),
        semantic_ranks={
            "z_chunk": 1,
            "a_chunk": 1,
        },
        lexical_ranks={
            "z_chunk": 1,
            "a_chunk": 1,
        },
    )

    assert ranked == ["a_chunk", "z_chunk"]

def test_hybrid_retrieval_rejects_all_zero_weights(
    populated_retriever: Retriever,
):
    with pytest.raises(ValueError):
        populated_retriever.retrieve_hybrid_text(
            "repository ingestion",
            semantic_weight=0,
            lexical_weight=0,
            symbol_weight=0,
        )
