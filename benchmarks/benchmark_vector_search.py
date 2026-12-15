
"""Benchmark in-memory vector search at different index sizes."""

from __future__ import annotations

import statistics
import time

import numpy as np

from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    EmbeddingVector,
)
from intelligence.rag.vector_store import InMemoryVectorStore


MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"
DIMENSIONS = 768
INDEX_SIZES = (1_000, 5_000, 10_000, 25_000)
TOP_K_VALUES = (5, 10)
WARMUP_RUNS = 5
MEASURED_RUNS = 30


def build_store(size: int, seed: int) -> InMemoryVectorStore:
    """Build a store containing reproducible normalized vectors."""
    rng = np.random.default_rng(seed)
    store = InMemoryVectorStore()

    vectors = rng.normal(size=(size, DIMENSIONS))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    for index in range(size):
        chunk_id = f"benchmark-chunk-{index:06d}"

        chunk = CodeChunk(
            chunk_id=chunk_id,
            document_id=f"benchmark-document-{index:06d}",
            file_path=f"src/module_{index % 100}.py",
            language=DocumentLanguage.PYTHON,
            chunk_type=ChunkType.FUNCTION,
            symbol_name=f"function_{index}",
            content=f"def function_{index}():\n    return {index}",
            start_line=1,
            end_line=2,
        )

        embedding = EmbeddingVector(
            chunk_id=chunk_id,
            model_name=MODEL_NAME,
            dimensions=DIMENSIONS,
            values=tuple(float(value) for value in vectors[index]),
        )

        store.upsert(chunk, embedding)

    return store


def benchmark_search(
    store: InMemoryVectorStore,
    query: EmbeddingVector,
    top_k: int,
) -> dict[str, float]:
    """Measure repeated search latency."""
    for _ in range(WARMUP_RUNS):
        store.search(query, top_k=top_k)

    durations = []

    for _ in range(MEASURED_RUNS):
        started = time.perf_counter()
        results = store.search(query, top_k=top_k)
        durations.append(time.perf_counter() - started)

        assert len(results) == min(top_k, store.count)

    return {
        "mean_ms": statistics.mean(durations) * 1000,
        "median_ms": statistics.median(durations) * 1000,
        "min_ms": min(durations) * 1000,
        "max_ms": max(durations) * 1000,
    }


def main() -> None:
    rng = np.random.default_rng(2026)
    query_values = rng.normal(size=DIMENSIONS)
    query_values /= np.linalg.norm(query_values)

    query = EmbeddingVector(
        chunk_id="benchmark-query",
        model_name=MODEL_NAME,
        dimensions=DIMENSIONS,
        values=tuple(float(value) for value in query_values),
    )

    print("\nNexCode AI — Vector Search Benchmark")
    print("=" * 75)
    print(f"Dimensions: {DIMENSIONS}")
    print(f"Warmup runs: {WARMUP_RUNS}")
    print(f"Measured runs: {MEASURED_RUNS}")
    print("=" * 75)

    for size in INDEX_SIZES:
        print(f"\nBuilding index with {size:,} vectors...")
        started = time.perf_counter()
        store = build_store(size, seed=2026)
        build_seconds = time.perf_counter() - started

        print(f"Index build time: {build_seconds:.2f}s")

        for top_k in TOP_K_VALUES:
            metrics = benchmark_search(store, query, top_k)

            print(
                f"Vectors={size:>7,} | "
                f"top_k={top_k:>2} | "
                f"mean={metrics['mean_ms']:.3f} ms | "
                f"median={metrics['median_ms']:.3f} ms | "
                f"min={metrics['min_ms']:.3f} ms | "
                f"max={metrics['max_ms']:.3f} ms"
            )

        del store

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
