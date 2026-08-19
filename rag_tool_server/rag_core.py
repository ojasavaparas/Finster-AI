"""
RAG Core Service
================

⚠️  THIS IS THE MAIN FILE YOU NEED TO IMPLEMENT

This module contains the core business logic for the RAG system:
- ingest(): Process and store documents
- query(): Retrieve relevant chunks and generate answers

The transport layers (HTTP, MCP) call these methods through the ToolRouter.


ARCHITECTURE
------------

    ┌──────────────────────────────────────────────────────────────┐
    │                     RAGService                               │
    │                                                              │
    │  ingest(tenant_id, document_id, text, metadata)              │
    │    → Chunk text                                              │
    │    → Embed each chunk                                        │
    │    → Store in InMemoryStore                                  │
    │                                                              │
    │  query(tenant_id, query, top_k, filters, debug)              │
    │    → Check rate limit                                        │
    │    → Check cache (or compute fresh)                          │
    │    → Embed query                                             │
    │    → Score chunks using cosine similarity                    │
    │    → Filter by tags                                          │
    │    → Sort and take top_k                                     │
    │    → Generate answer (with fallback)                         │
    │    → Return citations + answer                               │
    └──────────────────────────────────────────────────────────────┘


DEPENDENCIES (already wired up)
-------------------------------

- self.store: InMemoryStore
    .upsert_document(tenant_id, document_id, doc)
    .delete_chunks_for_document(tenant_id, document_id)
    .add_chunks(tenant_id, chunks)
    .get_chunks(tenant_id) -> List[StoredChunk]

- self.embedder: FakeEmbedder
    .embed(text) -> List[float]

- self.generator: FakeGenerator
    .generate(query, contexts) -> str
    ⚠️  Raises TimeoutError if context too large!

- self.cache: LRUCache
    .get(key) -> value or None
    .set(key, value)

- self.rate_limiter: FixedWindowRateLimiter
    .allow(tenant_id) -> RateLimitResult

- chunk_text(text, chunk_size, overlap) -> List[Chunk]
- cosine(vec_a, vec_b) -> float
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .api_types import Citation, IngestResponse, QueryDebug, QueryResponse, StatusResponse
from .cache import LRUCache
from .chunking import chunk_text
from .fake_ai import FakeEmbedder, FakeGenerator
from .ratelimit import FixedWindowRateLimiter
from .similarity import cosine
from .storage import InMemoryStore, StoredChunk


# =============================================================================
# EXCEPTIONS
# =============================================================================

class RAGError(Exception):
    """
    Custom exception for controlled error responses.
    
    Attributes:
        code: Error code string (e.g., "BAD_REQUEST", "RATE_LIMITED")
        message: Human-readable error message
    
    Usage:
        raise RAGError("BAD_REQUEST", "Missing required field: tenant_id")
        raise RAGError("RATE_LIMITED", "Too many requests, try again later")
    """
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# =============================================================================
# RAG SERVICE
# =============================================================================

@dataclass
class RAGService:
    """
    Core RAG service implementing ingest and query operations.
    
    This class is instantiated by the transport layers (HTTP, MCP) with
    all dependencies pre-configured. You just need to implement the
    ingest() and query() methods.
    """
    store: InMemoryStore
    embedder: FakeEmbedder
    generator: FakeGenerator
    cache: LRUCache[Tuple[Any, ...], Any]
    rate_limiter: FixedWindowRateLimiter

    chunk_size: int = 200
    overlap: int = 50

    # =========================================================================
    # INGEST - TODO: Implement this method
    # =========================================================================

    def ingest(
        self,
        tenant_id: str,
        document_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> IngestResponse:
        """
        Ingest a document into the tenant's index.
        
        This operation is IDEMPOTENT: re-ingesting the same document_id
        will REPLACE all existing chunks for that document.
        
        Args:
            tenant_id: The tenant identifier (for isolation)
            document_id: Unique document identifier within the tenant
            text: The document text to index
            metadata: Optional metadata dict, may include "tags" list
        
        Returns:
            IngestResponse with status="indexed" and chunks_indexed count
        
        Raises:
            RAGError("BAD_REQUEST", ...): If required fields are missing
        
        Hints:
            - Use chunk_text(text, self.chunk_size, self.overlap)
            - Use self.embedder.embed(chunk.text)
            - chunk_id format: f"{document_id}#{idx}"
            - See storage.py for StoredChunk structure
        """
        raise NotImplementedError("TODO: Implement ingest()")

    # =========================================================================
    # QUERY - TODO: Implement this method
    # =========================================================================

    def query(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        debug: bool = False
    ) -> QueryResponse:
        """
        Answer a question using retrieved document chunks.
        
        Args:
            tenant_id: The tenant identifier (for isolation)
            query: The user's question
            top_k: Number of top chunks to retrieve (default: 5)
            filters: Optional filters, e.g., {"tags_any": ["billing"]}
            debug: If True, include debug info in response
        
        Returns:
            QueryResponse with answer, citations, and optional debug info
        
        Raises:
            RAGError("BAD_REQUEST", ...): If required fields are missing
            RAGError("RATE_LIMITED", ...): If tenant exceeds rate limit
        
        Requirements:
            - TENANT ISOLATION: Only retrieve chunks for this tenant
            - TAG FILTERING: If filters["tags_any"] is set, only include
              chunks whose metadata["tags"] contains at least one match
            - CACHING: Cache retrieval results (use self.cache)
            - RATE LIMITING: Use self.rate_limiter.allow(tenant_id)
            - STABLE ORDERING: Sort by score DESC, then chunk_id ASC
            - SNIPPET LENGTH: Limit citation snippets to 160 characters
            - GENERATION FALLBACK: If generator raises TimeoutError,
              return a fallback answer using the top citation snippet
            - DEBUG INFO: When debug=True, populate QueryDebug
        
        Hints:
            - Cache key must be hashable (dicts are not!)
            - See api_types.py for Citation and QueryDebug structure
        """
        raise NotImplementedError("TODO: Implement query()")

    # =========================================================================
    # STATUS (Already Implemented)
    # =========================================================================

    def status(self, tenant_id: Optional[str] = None) -> StatusResponse:
        """Return document and chunk counts for a tenant."""
        c = self.store.counts(tenant_id)
        return StatusResponse(documents=c["documents"], chunks=c["chunks"])
