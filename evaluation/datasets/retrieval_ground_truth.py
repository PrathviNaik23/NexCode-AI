
"""Manually reviewed relevance targets for NexCode AI retrieval evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RelevanceTarget:
    """A relevant repository source location."""

    file_path: str
    symbol_name: str | None = None
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True)
class RetrievalQuery:
    """A natural-language query with explicit relevance judgments."""

    query_id: str
    query: str
    relevant_targets: tuple[RelevanceTarget, ...]


RETRIEVAL_DATASET: tuple[RetrievalQuery, ...] = (
    RetrievalQuery(
        query_id="Q01",
        query="Where is repository analysis performed?",
        relevant_targets=(
            RelevanceTarget(
                file_path="backend/app/services/analysis_service.py",
                symbol_name="analyze_repository",
            ),
        ),
    ),
    RetrievalQuery(
        query_id="Q02",
        query=(
            "How does the function call graph identify unreachable "
            "functions and potential dead code?"
        ),
        relevant_targets=(
            RelevanceTarget(
                file_path="intelligence/code_graph/analyzer.py",
                start_line=160,
                end_line=244,
            ),
        ),
    ),
    RetrievalQuery(
        query_id="Q03",
        query="How are repository files safely ingested and validated?",
        relevant_targets=(
            RelevanceTarget(
                file_path="intelligence/rag/ingestion.py",
                symbol_name="ingest_repository",
            ),
        ),
    ),
    RetrievalQuery(
    query_id="Q04",
    query="How are source code embeddings generated using FastEmbed?",
    relevant_targets=(
        RelevanceTarget(
            file_path="intelligence/rag/embeddings.py",
            start_line=82,
            end_line=254,
            ),
        ),
    ),
    RetrievalQuery(
        query_id="Q05",
        query=(
            "How does the semantic retriever rank and filter "
            "relevant code chunks?"
        ),
        relevant_targets=(
            RelevanceTarget(
                file_path="intelligence/rag/retriever.py",
                start_line=15,
                end_line=134,
            ),
        ),
    ),
)
