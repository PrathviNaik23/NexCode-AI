
"""Evaluation metrics for repository-aware semantic retrieval."""

from __future__ import annotations

from collections.abc import Collection, Sequence

from intelligence.rag.models import RetrievalResult


def _validate_k(k: int) -> None:
    """Validate the requested ranking cutoff."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")


def _retrieved_ids(
    results: Sequence[RetrievalResult],
) -> list[str]:
    """Extract and validate retrieved chunk IDs."""
    if isinstance(results, (str, bytes)):
        raise TypeError("results must be a sequence of RetrievalResult objects.")

    ids: list[str] = []

    for result in results:
        if not isinstance(result, RetrievalResult):
            raise TypeError("Every result must be a RetrievalResult.")

        ids.append(result.chunk.chunk_id)

    if len(ids) != len(set(ids)):
        raise ValueError("Retrieved results contain duplicate chunk IDs.")

    return ids


def _relevant_ids(
    relevant_chunk_ids: Collection[str],
) -> set[str]:
    """Validate and normalize relevance judgments."""
    if isinstance(relevant_chunk_ids, (str, bytes)):
        raise TypeError("Relevant chunk IDs must be a collection of strings.")

    relevant: set[str] = set()

    for chunk_id in relevant_chunk_ids:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Relevant chunk IDs must be non-empty strings.")

        relevant.add(chunk_id)

    if not relevant:
        raise ValueError("At least one relevant chunk ID is required.")

    return relevant


def precision_at_k(
    results: Sequence[RetrievalResult],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Precision@K.

    The denominator is always K. If fewer than K results are returned,
    missing result positions count as non-relevant.
    """
    _validate_k(k)
    retrieved = _retrieved_ids(results)
    relevant = _relevant_ids(relevant_chunk_ids)

    top_k = retrieved[:k]
    relevant_count = sum(
        chunk_id in relevant for chunk_id in top_k
    )

    return relevant_count / k


def recall_at_k(
    results: Sequence[RetrievalResult],
    relevant_chunk_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Recall@K."""
    _validate_k(k)
    retrieved = _retrieved_ids(results)
    relevant = _relevant_ids(relevant_chunk_ids)

    top_k = retrieved[:k]
    relevant_count = sum(
        chunk_id in relevant for chunk_id in top_k
    )

    return relevant_count / len(relevant)


def reciprocal_rank(
    results: Sequence[RetrievalResult],
    relevant_chunk_ids: Collection[str],
) -> float:
    """Calculate reciprocal rank for one query.

    Returns zero when no relevant result is retrieved.
    """
    retrieved = _retrieved_ids(results)
    relevant = _relevant_ids(relevant_chunk_ids)

    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    results_by_query: Sequence[Sequence[RetrievalResult]],
    relevance_by_query: Sequence[Collection[str]],
) -> float:
    """Calculate Mean Reciprocal Rank across multiple queries."""
    if len(results_by_query) != len(relevance_by_query):
        raise ValueError(
            "Results and relevance judgments must have equal lengths."
        )

    if not results_by_query:
        raise ValueError("At least one query is required.")

    reciprocal_ranks = [
        reciprocal_rank(results, relevant_ids)
        for results, relevant_ids in zip(
            results_by_query,
            relevance_by_query,
            strict=True,
        )
    ]

    return sum(reciprocal_ranks) / len(reciprocal_ranks)
