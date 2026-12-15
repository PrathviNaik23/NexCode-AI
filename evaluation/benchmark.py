
"""Reproducible, cache-aware retrieval-quality benchmark for NexCode AI."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

from evaluation.datasets.retrieval_ground_truth import (
    RETRIEVAL_DATASET,
    RetrievalQuery,
)
from evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from intelligence.rag.cache import SQLiteEmbeddingCache
from intelligence.rag.chunker import chunk_document
from intelligence.rag.embeddings import FastEmbedProvider
from intelligence.rag.ingestion import ingest_repository
from intelligence.rag.models import EmbeddingVector, RetrievalResult
from intelligence.rag.retriever import Retriever
from intelligence.rag.vector_store import InMemoryVectorStore


@dataclass(frozen=True)
class QueryEvaluation:
    """Evaluation results for one benchmark query."""

    query_id: str
    query: str
    precision: float
    recall: float
    reciprocal_rank: float
    relevant_chunk_ids: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregate benchmark results."""

    total_queries: int
    precision_at_k: float
    recall_at_k: float
    mean_reciprocal_rank: float
    evaluations: tuple[QueryEvaluation, ...]


@dataclass(frozen=True)
class IndexingMetrics:
    """Embedding cache and indexing performance statistics."""

    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    embedding_seconds: float
    total_seconds: float
    cache_entries: int


def _validate_positive_integer(value: int, name: str) -> None:
    """Reject booleans and non-positive integers."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer.")


def _validate_weight(value: float, name: str) -> None:
    """Validate finite non-negative retrieval weights."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number.")


def _validate_retrieval_mode(retrieval_mode: str) -> None:
    """Validate the supported retrieval strategy."""

    if (
        not isinstance(retrieval_mode, str)
        or retrieval_mode not in ("semantic", "hybrid")
    ):
        raise ValueError(
            "retrieval_mode must be either 'semantic' or 'hybrid'."
        )


def _retrieve_results(
    retriever: Retriever,
    query: str,
    *,
    top_k: int,
    retrieval_mode: str,
    source_aware: bool = False,
    semantic_weight: float = 1.0,
    lexical_weight: float = 1.0,
    symbol_weight: float = 0.0,
    implementation_weight: float = 1.0,
    test_weight: float = 0.90,
    diagnostic_weight: float = 0.80,
) -> list[RetrievalResult]:
    """Retrieve results using the selected strategy."""

    _validate_retrieval_mode(retrieval_mode)

    if not isinstance(source_aware, bool):
        raise ValueError("source_aware must be a boolean.")

    if source_aware and retrieval_mode != "hybrid":
        raise ValueError(
            "source_aware ranking requires hybrid retrieval mode."
        )

    for name, value in (
        ("semantic_weight", semantic_weight),
        ("lexical_weight", lexical_weight),
        ("symbol_weight", symbol_weight),
        ("implementation_weight", implementation_weight),
        ("test_weight", test_weight),
        ("diagnostic_weight", diagnostic_weight),
    ):
        _validate_weight(value, name)

    if (
        semantic_weight == 0
        and lexical_weight == 0
        and symbol_weight == 0
    ):
        raise ValueError(
            "At least one retrieval weight must be greater than zero."
        )

    if symbol_weight > 0 and retrieval_mode != "hybrid":
        raise ValueError(
            "symbol_weight requires hybrid retrieval mode."
        )

    if retrieval_mode == "semantic":
        return retriever.retrieve_text(
            query,
            top_k=top_k,
        )

    if (
        semantic_weight == 1.0
        and lexical_weight == 1.0
        and symbol_weight == 0.0
        and implementation_weight == 1.0
        and test_weight == 0.90
        and diagnostic_weight == 0.80
    ):
        return retriever.retrieve_hybrid_text(
            query,
            top_k=top_k,
            source_aware=source_aware,
        )

    return retriever.retrieve_hybrid_text(
        query,
        top_k=top_k,
        source_aware=source_aware,
        semantic_weight=semantic_weight,
        lexical_weight=lexical_weight,
        symbol_weight=symbol_weight,
        source_weights={
            "implementation": implementation_weight,
            "test": test_weight,
            "diagnostic": diagnostic_weight,
        },
    )


def resolve_relevant_chunks(
    query: RetrievalQuery,
    chunks: list,
) -> set[str]:
    """Resolve manually defined source targets to actual chunk IDs."""

    relevant_ids: set[str] = set()

    for target in query.relevant_targets:
        if (
            target.start_line is not None
            and target.end_line is not None
            and target.start_line > target.end_line
        ):
            raise ValueError(
                f"Invalid line range for {query.query_id}."
            )

        matches = [
            chunk
            for chunk in chunks
            if chunk.file_path == target.file_path
            and (
                target.symbol_name is None
                or chunk.symbol_name == target.symbol_name
            )
            and (
                target.start_line is None
                or chunk.end_line >= target.start_line
            )
            and (
                target.end_line is None
                or chunk.start_line <= target.end_line
            )
        ]

        if not matches:
            raise ValueError(
                f"No chunks found for {query.query_id}: "
                f"{target.file_path}, "
                f"symbol={target.symbol_name!r}, "
                f"lines={target.start_line}-{target.end_line}"
            )

        relevant_ids.update(
            chunk.chunk_id for chunk in matches
        )

    if not relevant_ids:
        raise ValueError(
            f"No relevance judgments resolved for {query.query_id}."
        )

    return relevant_ids


def build_vector_index(
    repository_root: Path,
    provider: FastEmbedProvider,
    cache: SQLiteEmbeddingCache | None = None,
    *,
    batch_size: int = 32,
) -> tuple[
    list,
    list,
    InMemoryVectorStore,
    IndexingMetrics,
]:
    """Build an index using cached and newly generated embeddings."""

    _validate_positive_integer(batch_size, "batch_size")

    if cache is None:
        cache = SQLiteEmbeddingCache()

    start_time = time.perf_counter()
    embedding_seconds = 0.0
    cache_hits = 0
    cache_misses = 0

    documents = ingest_repository(repository_root)

    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document, max_lines=80)
    ]

    if not chunks:
        raise RuntimeError("No repository chunks were created.")

    store = InMemoryVectorStore()

    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset:offset + batch_size]

        batch_texts = [
            chunk.content for chunk in batch
        ]

        batch_ids = [
            chunk.chunk_id for chunk in batch
        ]

        cached_embeddings = cache.get_many(
            batch_texts,
            chunk_ids=batch_ids,
            model_name=provider.model_name,
        )

        resolved_embeddings: list[EmbeddingVector | None] = list(
            cached_embeddings
        )

        missing_indices = [
            index
            for index, embedding in enumerate(resolved_embeddings)
            if embedding is None
        ]

        cache_hits += len(batch) - len(missing_indices)
        cache_misses += len(missing_indices)

        if missing_indices:
            missing_texts = [
                batch[index].content
                for index in missing_indices
            ]

            missing_ids = [
                batch[index].chunk_id
                for index in missing_indices
            ]

            embedding_start = time.perf_counter()

            new_embeddings = provider.embed_many(
                missing_texts,
                chunk_ids=missing_ids,
            )

            embedding_seconds += (
                time.perf_counter() - embedding_start
            )

            cache.set_many(
                missing_texts,
                new_embeddings,
            )

            for index, embedding in zip(
                missing_indices,
                new_embeddings,
                strict=True,
            ):
                resolved_embeddings[index] = embedding

        for chunk, embedding in zip(
            batch,
            resolved_embeddings,
            strict=True,
        ):
            if embedding is None:
                raise RuntimeError(
                    f"Embedding was not resolved for {chunk.chunk_id}."
                )

            store.upsert(chunk, embedding)

        completed = min(
            offset + len(batch),
            len(chunks),
        )

        print(
            f"Indexed {completed}/{len(chunks)} chunks "
            f"| Cache hits: {cache_hits} "
            f"| Cache misses: {cache_misses}"
        )

    total_seconds = time.perf_counter() - start_time

    total_cache_lookups = cache_hits + cache_misses

    cache_hit_rate = (
        cache_hits / total_cache_lookups
        if total_cache_lookups
        else 0.0
    )

    metrics = IndexingMetrics(
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        cache_hit_rate=cache_hit_rate,
        embedding_seconds=embedding_seconds,
        total_seconds=total_seconds,
        cache_entries=cache.count,
    )

    return documents, chunks, store, metrics


def run_benchmark(
    repository_root: str | Path,
    *,
    top_k: int = 5,
    batch_size: int = 32,
    cache_db: str | Path | None = None,
    retrieval_mode: str = "semantic",
    source_aware: bool = False,
    semantic_weight: float = 1.0,
    lexical_weight: float = 1.0,
    symbol_weight: float = 0.0,
    implementation_weight: float = 1.0,
    test_weight: float = 0.90,
    diagnostic_weight: float = 0.80,
) -> BenchmarkReport:
    """Execute the retrieval benchmark against a real repository."""

    _validate_positive_integer(top_k, "top_k")
    _validate_positive_integer(batch_size, "batch_size")
    _validate_retrieval_mode(retrieval_mode)

    if not isinstance(source_aware, bool):
        raise ValueError("source_aware must be a boolean.")

    if source_aware and retrieval_mode != "hybrid":
        raise ValueError(
            "source_aware ranking requires hybrid retrieval mode."
        )

    for name, value in (
        ("semantic_weight", semantic_weight),
        ("lexical_weight", lexical_weight),
        ("symbol_weight", symbol_weight),
        ("implementation_weight", implementation_weight),
        ("test_weight", test_weight),
        ("diagnostic_weight", diagnostic_weight),
    ):
        _validate_weight(value, name)

    if (
        semantic_weight == 0
        and lexical_weight == 0
        and symbol_weight == 0
    ):
        raise ValueError(
            "At least one retrieval weight must be greater than zero."
        )

    if symbol_weight > 0 and retrieval_mode != "hybrid":
        raise ValueError(
            "symbol_weight requires hybrid retrieval mode."
        )

    root = Path(repository_root).expanduser().resolve(strict=True)

    if not root.is_dir():
        raise NotADirectoryError(
            "Repository root must be a directory."
        )

    provider = FastEmbedProvider()
    cache = SQLiteEmbeddingCache(cache_db)

    print(f"Repository: {root}")
    print(f"Embedding model: {provider.model_name}")
    print(f"Retrieval mode: {retrieval_mode}")
    print(f"Source-aware ranking: {source_aware}")
    print(f"Semantic RRF weight: {semantic_weight}")
    print(f"Lexical RRF weight: {lexical_weight}")
    print(f"Symbol RRF weight: {symbol_weight}")
    print(
        "Source weights: "
        f"implementation={implementation_weight}, "
        f"test={test_weight}, diagnostic={diagnostic_weight}"
    )
    print(f"Existing cache entries: {cache.count}")

    documents, chunks, store, indexing_metrics = build_vector_index(
        root,
        provider,
        cache,
        batch_size=batch_size,
    )

    print(f"\nDocuments: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Indexed vectors: {store.count}")

    print("\nINDEXING PERFORMANCE")
    print("-" * 70)
    print(f"Cache hits: {indexing_metrics.cache_hits}")
    print(f"Cache misses: {indexing_metrics.cache_misses}")
    print(f"Cache hit rate: {indexing_metrics.cache_hit_rate:.2%}")
    print(f"Embedding time: {indexing_metrics.embedding_seconds:.2f}s")
    print(f"Total indexing time: {indexing_metrics.total_seconds:.2f}s")
    print(f"Persistent cache entries: {indexing_metrics.cache_entries}")

    retriever = Retriever(
        vector_store=store,
        embedding_provider=provider,
    )

    evaluations: list[QueryEvaluation] = []
    results_by_query: list[list[RetrievalResult]] = []
    relevance_by_query: list[set[str]] = []

    for query in RETRIEVAL_DATASET:
        relevant_ids = resolve_relevant_chunks(
            query,
            chunks,
        )

        results = _retrieve_results(
            retriever,
            query.query,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            source_aware=source_aware,
            semantic_weight=semantic_weight,
            lexical_weight=lexical_weight,
            symbol_weight=symbol_weight,
            implementation_weight=implementation_weight,
            test_weight=test_weight,
            diagnostic_weight=diagnostic_weight,
        )

        retrieved_ids = {
            result.chunk.chunk_id for result in results
        }

        precision = precision_at_k(
            results,
            relevant_ids,
            top_k,
        )

        recall = recall_at_k(
            results,
            relevant_ids,
            top_k,
        )

        query_reciprocal_rank = reciprocal_rank(
            results,
            relevant_ids,
        )

        results_by_query.append(results)
        relevance_by_query.append(relevant_ids)

        evaluations.append(
            QueryEvaluation(
                query_id=query.query_id,
                query=query.query,
                precision=precision,
                recall=recall,
                reciprocal_rank=query_reciprocal_rank,
                relevant_chunk_ids=tuple(sorted(relevant_ids)),
                retrieved_chunk_ids=tuple(
                    result.chunk.chunk_id for result in results
                ),
            )
        )

        print(f"\n{query.query_id}: {query.query}")
        print(f"Relevant chunks: {len(relevant_ids)}")
        print(f"Retrieved chunks: {len(retrieved_ids)}")
        print(f"Precision@{top_k}: {precision:.4f}")
        print(f"Recall@{top_k}: {recall:.4f}")
        print(f"Reciprocal Rank: {query_reciprocal_rank:.4f}")

        for result in results:
            marker = (
                "RELEVANT"
                if result.chunk.chunk_id in relevant_ids
                else "UNJUDGED"
            )

            print(
                f"  Rank {result.rank} | "
                f"{result.score:.4f} | "
                f"{marker} | "
                f"{result.chunk.file_path}"
            )

    if not evaluations:
        raise RuntimeError(
            "The retrieval benchmark dataset contains no queries."
        )

    mrr = mean_reciprocal_rank(
        results_by_query,
        relevance_by_query,
    )

    final_evaluations = tuple(evaluations)

    report = BenchmarkReport(
        total_queries=len(final_evaluations),
        precision_at_k=sum(
            item.precision for item in final_evaluations
        ) / len(final_evaluations),
        recall_at_k=sum(
            item.recall for item in final_evaluations
        ) / len(final_evaluations),
        mean_reciprocal_rank=mrr,
        evaluations=final_evaluations,
    )

    print("\n" + "=" * 70)
    print("NEXCODE AI — RETRIEVAL EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Retrieval mode: {retrieval_mode}")
    print(f"Source-aware ranking: {source_aware}")
    print(f"Queries evaluated: {report.total_queries}")
    print(f"Mean Precision@{top_k}: {report.precision_at_k:.4f}")
    print(f"Mean Recall@{top_k}: {report.recall_at_k:.4f}")
    print(f"Mean Reciprocal Rank: {report.mean_reciprocal_rank:.4f}")
    print("=" * 70)
    print(
        "Results apply only to this dataset and these relevance judgments."
    )
    print(
        "UNJUDGED results are not automatically considered irrelevant."
    )

    from evaluation.reports import write_benchmark_reports

    json_path, csv_path = write_benchmark_reports(
        report,
        Path("evaluation/reports"),
        model_name=provider.model_name,
        repository=root,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        source_aware=source_aware,
        semantic_weight=semantic_weight,
        lexical_weight=lexical_weight,
        symbol_weight=symbol_weight,
        implementation_weight=implementation_weight,
        test_weight=test_weight,
        diagnostic_weight=diagnostic_weight,
    )

    print(f"\nJSON report: {json_path}")
    print(f"CSV report: {csv_path}")

    return report


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Evaluate NexCode AI repository retrieval quality."
    )

    parser.add_argument(
        "--repository",
        type=Path,
        default=Path.cwd(),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--cache-db",
        type=Path,
        default=None,
        help="Optional SQLite embedding cache database path.",
    )

    parser.add_argument(
        "--retrieval-mode",
        choices=("semantic", "hybrid"),
        default="semantic",
        help="Retrieval strategy to benchmark.",
    )

    parser.add_argument(
        "--source-aware",
        action="store_true",
        help="Enable source-aware ranking (requires hybrid retrieval).",
    )

    parser.add_argument("--semantic-weight", type=float, default=1.0)
    parser.add_argument("--lexical-weight", type=float, default=1.0)
    parser.add_argument("--symbol-weight", type=float, default=0.0)
    parser.add_argument("--implementation-weight", type=float, default=1.0)
    parser.add_argument("--test-weight", type=float, default=0.90)
    parser.add_argument("--diagnostic-weight", type=float, default=0.80)

    args = parser.parse_args()

    run_benchmark(
        args.repository,
        top_k=args.top_k,
        batch_size=args.batch_size,
        cache_db=args.cache_db,
        retrieval_mode=args.retrieval_mode,
        source_aware=args.source_aware,
        semantic_weight=args.semantic_weight,
        lexical_weight=args.lexical_weight,
        symbol_weight=args.symbol_weight,
        implementation_weight=args.implementation_weight,
        test_weight=args.test_weight,
        diagnostic_weight=args.diagnostic_weight,
    )


if __name__ == "__main__":
    main()
