from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.benchmark import (
    _retrieve_results,
    build_vector_index,
    resolve_relevant_chunks,
    run_benchmark,
)
from evaluation.datasets.retrieval_ground_truth import (
    RelevanceTarget,
    RetrievalQuery,
)


def make_query(*targets):
    return RetrievalQuery(
        query_id="TEST01",
        query="Test retrieval query",
        relevant_targets=tuple(targets),
    )


def make_chunk(
    chunk_id,
    file_path,
    start_line,
    end_line,
    symbol_name=None,
):
    return SimpleNamespace(
        chunk_id=chunk_id,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        symbol_name=symbol_name,
    )


def test_resolves_matching_file():
    query = make_query(
        RelevanceTarget(file_path="src/main.py")
    )
    chunks = [
        make_chunk("chunk-1", "src/main.py", 1, 20),
        make_chunk("chunk-2", "src/utils.py", 1, 20),
    ]

    result = resolve_relevant_chunks(query, chunks)

    assert result == {"chunk-1"}


def test_resolves_matching_symbol():
    query = make_query(
        RelevanceTarget(
            file_path="src/main.py",
            symbol_name="calculate",
        )
    )
    chunks = [
        make_chunk(
            "chunk-1", "src/main.py", 1, 20, "calculate"
        ),
        make_chunk(
            "chunk-2", "src/main.py", 21, 40, "validate"
        ),
    ]

    result = resolve_relevant_chunks(query, chunks)

    assert result == {"chunk-1"}


def test_resolves_overlapping_line_ranges():
    query = make_query(
        RelevanceTarget(
            file_path="src/main.py",
            start_line=15,
            end_line=25,
        )
    )
    chunks = [
        make_chunk("chunk-1", "src/main.py", 1, 20),
        make_chunk("chunk-2", "src/main.py", 21, 40),
        make_chunk("chunk-3", "src/main.py", 41, 60),
    ]

    result = resolve_relevant_chunks(query, chunks)

    assert result == {"chunk-1", "chunk-2"}


def test_combines_multiple_relevance_targets():
    query = make_query(
        RelevanceTarget(file_path="src/main.py"),
        RelevanceTarget(file_path="src/utils.py"),
    )
    chunks = [
        make_chunk("chunk-1", "src/main.py", 1, 20),
        make_chunk("chunk-2", "src/utils.py", 1, 20),
    ]

    result = resolve_relevant_chunks(query, chunks)

    assert result == {"chunk-1", "chunk-2"}


def test_rejects_invalid_line_range():
    query = make_query(
        RelevanceTarget(
            file_path="src/main.py",
            start_line=30,
            end_line=10,
        )
    )
    chunks = [
        make_chunk("chunk-1", "src/main.py", 1, 40)
    ]

    with pytest.raises(ValueError, match="Invalid line range"):
        resolve_relevant_chunks(query, chunks)


def test_rejects_target_without_matching_chunks():
    query = make_query(
        RelevanceTarget(file_path="missing.py")
    )

    with pytest.raises(ValueError, match="No chunks found"):
        resolve_relevant_chunks(query, [])


def test_rejects_empty_relevance_targets():
    query = make_query()

    with pytest.raises(
        ValueError,
        match="No relevance judgments resolved",
    ):
        resolve_relevant_chunks(query, [])


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, True, False, 1.5, "2", None],
)
def test_build_vector_index_rejects_invalid_batch_size(
    tmp_path,
    batch_size,
):
    with pytest.raises(
        ValueError,
        match="batch_size must be a positive integer",
    ):
        build_vector_index(
            tmp_path,
            provider=None,
            batch_size=batch_size,
        )


@pytest.mark.parametrize(
    "retrieval_mode",
    ["semantic", "hybrid"],
)
def test_retrieve_results_uses_selected_mode(retrieval_mode):
    retriever = Mock()
    expected_results = [Mock()]

    retriever.retrieve_text.return_value = expected_results
    retriever.retrieve_hybrid_text.return_value = expected_results

    results = _retrieve_results(
        retriever,
        "test query",
        top_k=5,
        retrieval_mode=retrieval_mode,
    )

    assert results == expected_results

    if retrieval_mode == "semantic":
        retriever.retrieve_text.assert_called_once_with(
            "test query",
            top_k=5,
        )
        retriever.retrieve_hybrid_text.assert_not_called()
    else:
        retriever.retrieve_hybrid_text.assert_called_once_with(
            "test query",
            top_k=5,
            source_aware=False,
        )
        retriever.retrieve_text.assert_not_called()


def test_retrieve_results_enables_source_aware_hybrid():
    retriever = Mock()
    expected_results = [Mock()]
    retriever.retrieve_hybrid_text.return_value = expected_results

    results = _retrieve_results(
        retriever,
        "test query",
        top_k=5,
        retrieval_mode="hybrid",
        source_aware=True,
    )

    assert results == expected_results
    retriever.retrieve_hybrid_text.assert_called_once_with(
        "test query",
        top_k=5,
        source_aware=True,
    )
    retriever.retrieve_text.assert_not_called()


def test_retrieve_results_rejects_source_aware_semantic():
    retriever = Mock()

    with pytest.raises(ValueError, match="requires hybrid"):
        _retrieve_results(
            retriever,
            "test query",
            top_k=5,
            retrieval_mode="semantic",
            source_aware=True,
        )

    retriever.retrieve_text.assert_not_called()
    retriever.retrieve_hybrid_text.assert_not_called()


@pytest.mark.parametrize("source_aware", [1, "true", None])
def test_retrieve_results_rejects_invalid_source_aware(source_aware):
    retriever = Mock()

    with pytest.raises(ValueError, match="source_aware"):
        _retrieve_results(
            retriever,
            "test query",
            top_k=5,
            retrieval_mode="hybrid",
            source_aware=source_aware,
        )

    retriever.retrieve_hybrid_text.assert_not_called()


def test_retrieve_results_rejects_invalid_mode():
    retriever = Mock()

    with pytest.raises(ValueError, match="retrieval_mode"):
        _retrieve_results(
            retriever,
            "test query",
            top_k=5,
            retrieval_mode="invalid",
        )


def test_run_benchmark_rejects_invalid_mode(tmp_path):
    with pytest.raises(ValueError, match="retrieval_mode"):
        run_benchmark(
            tmp_path,
            retrieval_mode="invalid",
        )


def test_run_benchmark_rejects_source_aware_semantic(tmp_path):
    with pytest.raises(ValueError, match="requires hybrid"):
        run_benchmark(
            tmp_path,
            retrieval_mode="semantic",
            source_aware=True,
        )


def test_run_benchmark_rejects_invalid_source_aware(tmp_path):
    with pytest.raises(ValueError, match="source_aware"):
        run_benchmark(
            tmp_path,
            retrieval_mode="hybrid",
            source_aware="true",
        )

def test_retrieve_results_passes_symbol_weight():
    retriever = Mock()
    expected_results = [Mock()]
    retriever.retrieve_hybrid_text.return_value = expected_results

    results = _retrieve_results(
        retriever,
        "repository ingestion validation",
        top_k=5,
        retrieval_mode="hybrid",
        semantic_weight=4.0,
        lexical_weight=1.0,
        symbol_weight=1.0,
    )

    assert results == expected_results

    retriever.retrieve_hybrid_text.assert_called_once_with(
        "repository ingestion validation",
        top_k=5,
        source_aware=False,
        semantic_weight=4.0,
        lexical_weight=1.0,
        symbol_weight=1.0,
        source_weights={
            "implementation": 1.0,
            "test": 0.90,
            "diagnostic": 0.80,
        },
    )


def test_retrieve_results_allows_symbol_only_hybrid_weight():
    retriever = Mock()
    retriever.retrieve_hybrid_text.return_value = []

    _retrieve_results(
        retriever,
        "repository ingestion",
        top_k=5,
        retrieval_mode="hybrid",
        semantic_weight=0.0,
        lexical_weight=0.0,
        symbol_weight=1.0,
    )

    retriever.retrieve_hybrid_text.assert_called_once()


def test_retrieve_results_rejects_symbol_weight_in_semantic_mode():
    retriever = Mock()

    with pytest.raises(ValueError, match="symbol_weight requires hybrid"):
        _retrieve_results(
            retriever,
            "repository ingestion",
            top_k=5,
            retrieval_mode="semantic",
            symbol_weight=1.0,
        )

    retriever.retrieve_text.assert_not_called()
    retriever.retrieve_hybrid_text.assert_not_called()