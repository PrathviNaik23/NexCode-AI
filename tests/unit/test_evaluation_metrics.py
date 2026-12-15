
import pytest

from evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    RetrievalResult,
)


def make_result(chunk_id: str, rank: int) -> RetrievalResult:
    chunk = CodeChunk(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        file_path="src/main.py",
        language=DocumentLanguage.PYTHON,
        chunk_type=ChunkType.FUNCTION,
        symbol_name=chunk_id,
        content=f"def {chunk_id}():\n    pass",
        start_line=1,
        end_line=2,
    )

    return RetrievalResult(
        chunk=chunk,
        score=1.0 / rank,
        rank=rank,
    )


@pytest.fixture
def results() -> list[RetrievalResult]:
    return [
        make_result("chunk-a", 1),
        make_result("chunk-b", 2),
        make_result("chunk-c", 3),
        make_result("chunk-d", 4),
    ]


def test_precision_at_k(results):
    assert precision_at_k(
        results,
        {"chunk-a", "chunk-c"},
        3,
    ) == pytest.approx(2 / 3)


def test_recall_at_k(results):
    assert recall_at_k(
        results,
        {"chunk-a", "chunk-c", "chunk-d"},
        3,
    ) == pytest.approx(2 / 3)


def test_precision_at_k_counts_missing_positions(results):
    assert precision_at_k(
        results[:2],
        {"chunk-a", "chunk-b"},
        5,
    ) == pytest.approx(2 / 5)


def test_recall_at_k_returns_zero_when_no_relevant_result_is_retrieved(
    results,
):
    assert recall_at_k(
        results,
        {"missing-a", "missing-b"},
        3,
    ) == 0.0


def test_reciprocal_rank_uses_first_relevant_result(results):
    assert reciprocal_rank(
        results,
        {"chunk-b", "chunk-d"},
    ) == pytest.approx(1 / 2)


def test_reciprocal_rank_returns_zero_when_no_relevant_result_is_retrieved(
    results,
):
    assert reciprocal_rank(
        results,
        {"missing"},
    ) == 0.0


def test_mean_reciprocal_rank():
    query_results = [
        [make_result("a", 1), make_result("b", 2)],
        [make_result("c", 1), make_result("d", 2)],
        [make_result("e", 1), make_result("f", 2)],
    ]

    relevance = [
        {"b"},
        {"missing"},
        {"e"},
    ]

    assert mean_reciprocal_rank(
        query_results,
        relevance,
    ) == pytest.approx((0.5 + 0.0 + 1.0) / 3)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_metrics_reject_invalid_k(results, k):
    with pytest.raises(ValueError):
        precision_at_k(results, {"chunk-a"}, k)


def test_metrics_reject_empty_relevance_judgments(results):
    with pytest.raises(ValueError):
        precision_at_k(results, set(), 3)


def test_metrics_reject_duplicate_retrieved_chunks():
    duplicate_results = [
        make_result("chunk-a", 1),
        make_result("chunk-a", 2),
    ]

    with pytest.raises(ValueError):
        reciprocal_rank(duplicate_results, {"chunk-a"})


def test_mrr_rejects_mismatched_query_counts():
    with pytest.raises(ValueError):
        mean_reciprocal_rank(
            [[make_result("a", 1)]],
            [],
        )


def test_mrr_rejects_empty_query_collection():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([], [])
