
"""Persistent, model-aware SQLite cache for code embeddings."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Iterator, Sequence

from intelligence.rag.models import EmbeddingVector


class EmbeddingCacheError(RuntimeError):
    """Raised when embedding cache operations fail."""


class SQLiteEmbeddingCache:
    """Persist and reuse embeddings using model and content identity."""

    # Stay below SQLite's commonly configured 999 bind-parameter limit.
    _SQL_BATCH_SIZE = 500

    def __init__(
        self,
        database_path: str | Path | None = None,
    ) -> None:
        if database_path is None:
            database_path = (
                Path.home()
                / ".cache"
                / "nexcode-ai"
                / "embeddings.sqlite3"
            )

        self.database_path = Path(database_path).expanduser()
        self._is_memory = str(self.database_path) == ":memory:"
        self._lock = RLock()
        self._memory_connection: sqlite3.Connection | None = None

        if self._is_memory:
            # Keep one connection alive so the in-memory database survives
            # between cache operations.
            self._memory_connection = sqlite3.connect(
                ":memory:",
                timeout=30.0,
                check_same_thread=False,
            )
            self._memory_connection.execute(
                "PRAGMA busy_timeout = 30000"
            )
        else:
            self.database_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self._initialize_database()

    @staticmethod
    def _content_hash(text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Embedding text must be a non-empty string."
            )

        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _cache_key(
        model_name: str,
        content_hash: str,
    ) -> str:
        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):
            raise ValueError(
                "model_name must be a non-empty string."
            )

        identity = f"{model_name}\0{content_hash}"

        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Provide a transactional connection and close disk connections."""
        if self._is_memory:
            assert self._memory_connection is not None

            with self._memory_connection:
                yield self._memory_connection

            return

        connection = sqlite3.connect(
            str(self.database_path),
            timeout=30.0,
        )
        connection.execute("PRAGMA busy_timeout = 30000")

        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def close(self) -> None:
        """Close the persistent in-memory database connection."""
        with self._lock:
            if self._memory_connection is not None:
                self._memory_connection.close()
                self._memory_connection = None

    def _initialize_database(self) -> None:
        try:
            with self._lock, self._connect() as connection:
                if not self._is_memory:
                    connection.execute(
                        "PRAGMA journal_mode = WAL"
                    )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embedding_cache (
                        cache_key TEXT PRIMARY KEY,
                        model_name TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        dimensions INTEGER NOT NULL,
                        vector BLOB NOT NULL,
                        created_at TEXT NOT NULL
                            DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                    idx_embedding_cache_model
                    ON embedding_cache(model_name)
                    """
                )

        except sqlite3.Error as exc:
            raise EmbeddingCacheError(
                f"Could not initialize embedding cache: {exc}"
            ) from exc

    @staticmethod
    def _serialize_vector(
        values: Sequence[float],
    ) -> bytes:
        if not values:
            raise ValueError(
                "Embedding vector cannot be empty."
            )

        normalized_values = tuple(
            float(value) for value in values
        )

        if not all(
            math.isfinite(value)
            for value in normalized_values
        ):
            raise ValueError(
                "Embedding vector must contain finite values."
            )

        if not any(value != 0.0 for value in normalized_values):
            raise ValueError(
                "Embedding vector cannot be a zero vector."
            )

        try:
            blob = struct.pack(
                f"<{len(normalized_values)}f",
                *normalized_values,
            )
        except (OverflowError, struct.error) as exc:
            raise ValueError(
                "Embedding values cannot be represented as float32."
            ) from exc

        # Validate after float32 conversion as well.
        stored_values = struct.unpack(
            f"<{len(normalized_values)}f",
            blob,
        )

        if not all(
            math.isfinite(value)
            for value in stored_values
        ):
            raise ValueError(
                "Embedding values overflow float32 storage."
            )

        if not any(value != 0.0 for value in stored_values):
            raise ValueError(
                "Embedding becomes a zero vector in float32 storage."
            )

        return blob

    @staticmethod
    def _deserialize_vector(
        blob: bytes,
        dimensions: int,
    ) -> tuple[float, ...]:
        expected_size = dimensions * 4

        if dimensions <= 0 or len(blob) != expected_size:
            raise EmbeddingCacheError(
                "Cached embedding has an invalid binary representation."
            )

        values = struct.unpack(
            f"<{dimensions}f",
            blob,
        )

        if not all(
            math.isfinite(value)
            for value in values
        ):
            raise EmbeddingCacheError(
                "Cached embedding contains non-finite values."
            )

        if not any(value != 0.0 for value in values):
            raise EmbeddingCacheError(
                "Cached embedding contains a zero vector."
            )

        return tuple(float(value) for value in values)

    def get_many(
        self,
        texts: Sequence[str],
        *,
        chunk_ids: Sequence[str],
        model_name: str,
    ) -> tuple[EmbeddingVector | None, ...]:
        """Retrieve cached vectors in input order.

        A missing cache entry is represented by None.
        """
        if isinstance(texts, (str, bytes)):
            raise ValueError(
                "texts must be a sequence of strings."
            )

        if isinstance(chunk_ids, (str, bytes)):
            raise ValueError(
                "chunk_ids must be a sequence of strings."
            )

        texts = tuple(texts)
        chunk_ids = tuple(chunk_ids)

        if len(texts) != len(chunk_ids):
            raise ValueError(
                "texts and chunk_ids must have the same length."
            )

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                "model_name must be a non-empty string."
            )

        if any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in chunk_ids
        ):
            raise ValueError(
                "Every chunk_id must be a non-empty string."
            )

        if not texts:
            return ()

        hashes = tuple(
            self._content_hash(text)
            for text in texts
        )

        keys = tuple(
            self._cache_key(model_name, content_hash)
            for content_hash in hashes
        )

        cached: dict[str, tuple[int, bytes]] = {}

        try:
            with self._lock, self._connect() as connection:
                # Query in bounded batches to avoid SQLite's
                # maximum bind-parameter limit.
                for start in range(
                    0,
                    len(keys),
                    self._SQL_BATCH_SIZE,
                ):
                    batch = keys[
                        start:start + self._SQL_BATCH_SIZE
                    ]

                    placeholders = ",".join(
                        "?" for _ in batch
                    )

                    rows = connection.execute(
                        f"""
                        SELECT cache_key, dimensions, vector
                        FROM embedding_cache
                        WHERE cache_key IN ({placeholders})
                        """,
                        batch,
                    ).fetchall()

                    for key, dimensions, blob in rows:
                        cached[key] = (dimensions, blob)

        except sqlite3.Error as exc:
            raise EmbeddingCacheError(
                f"Could not read embedding cache: {exc}"
            ) from exc

        results: list[EmbeddingVector | None] = []

        for key, chunk_id in zip(keys, chunk_ids):
            entry = cached.get(key)

            if entry is None:
                results.append(None)
                continue

            dimensions, blob = entry
            values = self._deserialize_vector(
                blob,
                dimensions,
            )

            results.append(
                EmbeddingVector(
                    chunk_id=chunk_id,
                    model_name=model_name,
                    dimensions=dimensions,
                    values=values,
                )
            )

        return tuple(results)

    def set_many(
        self,
        texts: Sequence[str],
        embeddings: Sequence[EmbeddingVector],
    ) -> None:
        """Persist multiple text and embedding pairs atomically."""
        if isinstance(texts, (str, bytes)):
            raise ValueError(
                "texts must be a sequence of strings."
            )

        texts = tuple(texts)
        embeddings = tuple(embeddings)

        if len(texts) != len(embeddings):
            raise ValueError(
                "texts and embeddings must have the same length."
            )

        if not texts:
            return

        records = []

        for text, embedding in zip(texts, embeddings):
            content_hash = self._content_hash(text)

            if not isinstance(embedding, EmbeddingVector):
                raise ValueError(
                    "All embeddings must be EmbeddingVector objects."
                )

            if (
                not isinstance(embedding.chunk_id, str)
                or not embedding.chunk_id.strip()
            ):
                raise ValueError(
                    "Embedding chunk_id must be non-empty."
                )

            if embedding.dimensions != len(embedding.values):
                raise ValueError(
                    "Embedding dimensions are inconsistent."
                )

            blob = self._serialize_vector(
                embedding.values
            )

            records.append(
                (
                    self._cache_key(
                        embedding.model_name,
                        content_hash,
                    ),
                    embedding.model_name,
                    content_hash,
                    embedding.dimensions,
                    blob,
                )
            )

        try:
            with self._lock, self._connect() as connection:
                connection.executemany(
                    """
                    INSERT INTO embedding_cache (
                        cache_key,
                        model_name,
                        content_hash,
                        dimensions,
                        vector
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        dimensions = excluded.dimensions,
                        vector = excluded.vector
                    """,
                    records,
                )

        except sqlite3.Error as exc:
            raise EmbeddingCacheError(
                f"Could not write embedding cache: {exc}"
            ) from exc

    @property
    def count(self) -> int:
        """Return the total number of cached embeddings."""
        try:
            with self._lock, self._connect() as connection:
                row = connection.execute(
                    "SELECT COUNT(*) FROM embedding_cache"
                ).fetchone()

                return int(row[0])

        except sqlite3.Error as exc:
            raise EmbeddingCacheError(
                f"Could not count cached embeddings: {exc}"
            ) from exc

    def clear(self) -> None:
        """Delete all cached embeddings."""
        try:
            with self._lock, self._connect() as connection:
                connection.execute(
                    "DELETE FROM embedding_cache"
                )

        except sqlite3.Error as exc:
            raise EmbeddingCacheError(
                f"Could not clear embedding cache: {exc}"
            ) from exc
