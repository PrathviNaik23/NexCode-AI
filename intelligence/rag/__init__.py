"""Repository-aware Retrieval-Augmented Generation foundation."""

from intelligence.rag.chunker import chunk_document
from intelligence.rag.context_builder import (
    ContextBuildResult,
    ContextBuilder,
    ContextExclusion,
)
from intelligence.rag.embeddings import EmbeddingProvider
from intelligence.rag.ingestion import ingest_repository
from intelligence.rag.models import (
    ChunkType,
    CodeChunk,
    DocumentLanguage,
    DocumentMetadata,
    EmbeddingVector,
    RepositoryDocument,
    RetrievalResult,
)
from intelligence.rag.retriever import Retriever
from intelligence.rag.vector_store import (
    InMemoryVectorStore,
    VectorStoreError,
)

__all__ = [
    "ChunkType",
    "CodeChunk",
    "ContextBuildResult",
    "ContextBuilder",
    "ContextExclusion",
    "DocumentLanguage",
    "DocumentMetadata",
    "EmbeddingProvider",
    "EmbeddingVector",
    "InMemoryVectorStore",
    "RepositoryDocument",
    "RetrievalResult",
    "Retriever",
    "VectorStoreError",
    "chunk_document",
    "ingest_repository",
]
