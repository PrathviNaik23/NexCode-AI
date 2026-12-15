
"""Cache-aware semantic retrieval experiment for NexCode AI."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from intelligence.rag.cache import SQLiteEmbeddingCache
from intelligence.rag.chunker import chunk_document
from intelligence.rag.embeddings import FastEmbedProvider
from intelligence.rag.ingestion import ingest_repository
from intelligence.rag.retriever import Retriever
from intelligence.rag.vector_store import InMemoryVectorStore


DEFAULT_QUERIES = [
    "Where is repository analysis performed?",
    "How does the function call graph identify unreachable functions?",
    "Where are repository files safely ingested for RAG?",
    "How are code embeddings generated using the Jina model?",
    "How does semantic retrieval search for relevant code chunks?",
    "Where is the FastAPI analysis endpoint implemented?",
    "How are repository paths validated for security?",
    "Where are automated tests configured and executed?",
]


def build_index(
    repository_root: Path,
    provider: FastEmbedProvider,
    cache: SQLiteEmbeddingCache,
    *,
    max_lines: int = 80,
    batch_size: int = 32,
):
    """Build an index using cached and newly generated embeddings."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    start = time.perf_counter()

    documents = ingest_repository(repository_root)

    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document, max_lines=max_lines)
    ]

    if not chunks:
        raise RuntimeError(
            "No chunks were created. Check repository ingestion."
        )

    store = InMemoryVectorStore()

    cache_hits = 0
    cache_misses = 0
    embedding_time = 0.0

    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset:offset + batch_size]

        texts = [chunk.content for chunk in batch]
        chunk_ids = [chunk.chunk_id for chunk in batch]

        cached_embeddings = cache.get_many(
            texts,
            chunk_ids=chunk_ids,
            model_name=provider.model_name,
        )

        embeddings = list(cached_embeddings)

        missing_indices = [
            index
            for index, embedding in enumerate(embeddings)
            if embedding is None
        ]

        cache_hits += len(batch) - len(missing_indices)
        cache_misses += len(missing_indices)

        if missing_indices:
            missing_texts = [
                texts[index]
                for index in missing_indices
            ]

            missing_ids = [
                chunk_ids[index]
                for index in missing_indices
            ]

            embed_start = time.perf_counter()

            generated_embeddings = provider.embed_many(
                missing_texts,
                chunk_ids=missing_ids,
            )

            embedding_time += time.perf_counter() - embed_start

            cache.set_many(
                missing_texts,
                generated_embeddings,
            )

            for index, embedding in zip(
                missing_indices,
                generated_embeddings,
            ):
                embeddings[index] = embedding

        for chunk, embedding in zip(batch, embeddings):
            if embedding is None:
                raise RuntimeError(
                    f"Missing embedding for chunk {chunk.chunk_id}."
                )

            store.upsert(chunk, embedding)

        completed = min(offset + len(batch), len(chunks))

        print(
            f"Indexed {completed}/{len(chunks)} chunks | "
            f"Cache hits: {cache_hits} | "
            f"Cache misses: {cache_misses}"
        )

    elapsed = time.perf_counter() - start

    metrics = {
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "embedding_time": embedding_time,
        "total_time": elapsed,
    }

    return documents, chunks, store, metrics


def display_results(query: str, results) -> None:
    """Display ranked results and source locations."""
    print(f"\nQuery: {query}")
    print("-" * 90)

    if not results:
        print("No matching chunks found.")
        return

    for result in results:
        chunk = result.chunk
        symbol = chunk.symbol_name or "(no symbol)"

        print(
            f"\nRank: {result.rank} | "
            f"Cosine similarity: {result.score:.4f}"
        )

        print(f"File: {chunk.file_path}")
        print(f"Symbol: {symbol}")
        print(f"Lines: {chunk.start_line}-{chunk.end_line}")
        print(f"Type: {chunk.chunk_type.value}")
        print("Code preview:")

        preview = chunk.content[:500]
        print(preview)

        if len(chunk.content) > 500:
            print("... [truncated]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run cache-aware semantic retrieval on NexCode AI."
    )

    parser.add_argument(
        "--repository",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieval results.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of chunks processed per batch.",
    )

    parser.add_argument(
        "--cache-db",
        type=Path,
        default=None,
        help="Optional SQLite cache database path.",
    )

    parser.add_argument(
        "--skip-queries",
        action="store_true",
        help="Build the index without running retrieval queries.",
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero.")

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")

    repository_root = args.repository.expanduser().resolve()

    if not repository_root.is_dir():
        parser.error(
            f"Repository directory does not exist: {repository_root}"
        )

    print("=" * 90)
    print("NEXCODE AI — CACHE-AWARE SEMANTIC RETRIEVAL")
    print("=" * 90)
    print(f"Repository: {repository_root}")

    provider = FastEmbedProvider()

    cache = SQLiteEmbeddingCache(args.cache_db)

    print(f"Embedding model: {provider.model_name}")
    print(f"Existing cache entries: {cache.count}")

    documents, chunks, store, metrics = build_index(
        repository_root,
        provider,
        cache,
        batch_size=args.batch_size,
    )

    print("\nINDEXING SUMMARY")
    print("-" * 90)
    print(f"Documents ingested: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Vectors indexed: {store.count}")
    print(f"Embedding model: {store.model_name}")
    print(f"Vector dimensions: {store.dimensions}")
    print(f"Cache hits: {metrics['cache_hits']}")
    print(f"Cache misses: {metrics['cache_misses']}")
    print(f"Cache hit rate: {metrics['cache_hits'] / len(chunks):.2%}")
    print(f"New embedding time: {metrics['embedding_time']:.2f}s")
    print(f"Total indexing time: {metrics['total_time']:.2f}s")
    print(f"Persistent cache entries: {cache.count}")

    if args.skip_queries:
        return

    retriever = Retriever(
        vector_store=store,
        embedding_provider=provider,
    )

    query_times = []

    for query in DEFAULT_QUERIES:
        start = time.perf_counter()

        results = retriever.retrieve_text(
            query,
            top_k=args.top_k,
        )

        elapsed = time.perf_counter() - start
        query_times.append(elapsed)

        display_results(query, results)
        print(f"\nQuery time: {elapsed:.3f}s")

    print("\nEXPERIMENT SUMMARY")
    print("-" * 90)
    print(f"Total queries: {len(DEFAULT_QUERIES)}")
    print(
        f"Average query time: "
        f"{sum(query_times) / len(query_times):.3f}s"
    )
    print(f"Indexed chunks: {store.count}")
    print("Retrieval quality: Requires labeled evaluation.")


if __name__ == "__main__":
    main()
