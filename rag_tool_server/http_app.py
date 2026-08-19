"""
HTTP Transport Layer for the RAG Tool Server
=============================================

This module provides the FastAPI-based HTTP interface for the RAG (Retrieval-Augmented
Generation) tool service. It exposes three endpoints that allow clients to interact
with the RAG system.

ARCHITECTURE OVERVIEW
---------------------

    ┌─────────────────────────────────────────────────────────────────┐
    │                        HTTP LAYER (this file)                   │
    │  Endpoints:                                                     │
    │    GET  /healthz         → Health check                         │
    │    POST /v1/tools/list   → List available tools                 │
    │    POST /v1/tools/call   → Execute a tool (ingest/query/status) │
    └──────────────────────────────┬──────────────────────────────────┘
                                   │
                                   ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                        ToolRouter                               │
    │  Routes tool calls to the appropriate RAGService method         │
    │  (see tool_router.py)                                           │
    └──────────────────────────────┬──────────────────────────────────┘
                                   │
                                   ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                        RAGService                               │
    │  Core business logic for ingest, query, and status              │
    │  (see rag_core.py - THIS IS WHERE YOU IMPLEMENT THE TODOs)      │
    └──────────────────────────────┬──────────────────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
    ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
    │   LRUCache      │  │  RateLimiter    │  │  InMemoryStore  │
    │   (cache.py)    │  │  (ratelimit.py) │  │  (storage.py)   │
    │   [TODO]        │  │  [TODO]         │  │  [PROVIDED]     │
    └─────────────────┘  └─────────────────┘  └─────────────────┘


AVAILABLE TOOLS
---------------

The server exposes three tools via the /v1/tools/call endpoint:

1. rag.ingest
   - Purpose: Ingest a document into the tenant's index
   - Behavior: Idempotent - re-ingesting the same document_id REPLACES all its chunks
   - Required args: tenant_id, document_id, text
   - Optional args: metadata (can include "tags" list for filtering)
   - Returns: {"status": "indexed", "chunks_indexed": <count>}

2. rag.query
   - Purpose: Answer a question using retrieved document chunks
   - Required args: tenant_id, query
   - Optional args: top_k (default 5), filters (e.g., {"tags_any": ["billing"]}), debug
   - Returns: {"answer": "...", "citations": [...], "debug": {"cache_hit": true/false}}
   - Note: Subject to rate limiting (10 queries per 60 seconds per tenant)

3. rag.status
   - Purpose: Get document and chunk counts for a tenant
   - Required args: tenant_id
   - Returns: {"documents": <count>, "chunks": <count>}


ERROR HANDLING
--------------

When a tool call fails, the response includes an "error" object instead of "content":

    {"error": {"code": "BAD_REQUEST", "message": "Missing required field: tenant_id"}}
    {"error": {"code": "RATE_LIMITED", "message": "Too many requests"}}

Error codes:
    - BAD_REQUEST   : Invalid or missing input parameters
    - RATE_LIMITED  : Tenant has exceeded 10 queries per 60 seconds
    - INTERNAL      : Unexpected server error


RUNNING THE SERVER
------------------

    uvicorn rag_tool_server.http_app:app --reload --port 8000

Then test with:

    # Health check
    curl http://localhost:8000/healthz

    # List available tools
    curl -X POST http://localhost:8000/v1/tools/list

    # Ingest a document
    curl -X POST http://localhost:8000/v1/tools/call \\
        -H "Content-Type: application/json" \\
        -d '{"name": "rag.ingest", "arguments": {
            "tenant_id": "t1",
            "document_id": "doc-1",
            "text": "Your document text here...",
            "metadata": {"tags": ["example"]}
        }}'

    # Query the index
    curl -X POST http://localhost:8000/v1/tools/call \\
        -H "Content-Type: application/json" \\
        -d '{"name": "rag.query", "arguments": {
            "tenant_id": "t1",
            "query": "What is in the document?",
            "top_k": 3,
            "debug": true
        }}'
"""

from __future__ import annotations

# =============================================================================
# IMPORTS
# =============================================================================

# FastAPI: Modern, high-performance web framework for building APIs
from fastapi import FastAPI

# Pydantic: Data validation using Python type annotations
from pydantic import BaseModel, Field

# Type hints for better code documentation
from typing import Any, Dict, Optional, Callable

# -----------------------------------------------------------------------------
# Internal modules - these are the components you'll be working with
# -----------------------------------------------------------------------------

# LRUCache: Caches query results to avoid redundant computation
# ⚠️  YOU NEED TO IMPLEMENT THIS in cache.py
from .cache import LRUCache

# FakeEmbedder & FakeGenerator: Deterministic AI stubs (no API keys needed!)
# - FakeEmbedder: Converts text → 64-dim vector using hash-based approach
# - FakeGenerator: Creates answers from context (throws TimeoutError if context > 1200 chars)
from .fake_ai import FakeEmbedder, FakeGenerator

# FixedWindowRateLimiter: Limits queries to 10 per 60 seconds per tenant
# ⚠️  YOU NEED TO IMPLEMENT THIS in ratelimit.py
from .ratelimit import FixedWindowRateLimiter

# RAGService: The core business logic for ingest and query operations
# RAGError: Custom exception for controlled error responses
# ⚠️  YOU NEED TO IMPLEMENT THE METHODS in rag_core.py
from .rag_core import RAGService, RAGError

# InMemoryStore: Simple dict-based storage for documents and chunks
# ✅ This is already implemented for you
from .storage import InMemoryStore

# ToolRouter: Maps tool names to RAGService methods
# ✅ This is already implemented for you
from .tool_router import ToolRouter


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class ToolsCallRequest(BaseModel):
    """
    Request body for the /v1/tools/call endpoint.

    This model validates incoming requests to ensure they have the required
    structure before being processed.

    Attributes:
        name: The name of the tool to call. Must be one of:
              - "rag.ingest"  : Ingest a document
              - "rag.query"   : Query the index
              - "rag.status"  : Get document/chunk counts

        arguments: A dictionary of arguments to pass to the tool.
                   The required arguments depend on which tool is being called.
                   See the module docstring above for details on each tool.

    Example request body:
        {
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "How do I get a refund?",
                "top_k": 5,
                "debug": true
            }
        }
    """
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# APPLICATION FACTORY
# =============================================================================

def create_app(now_fn: Optional[Callable[[], float]] = None) -> FastAPI:
    """
    Factory function that creates and configures the FastAPI application.

    This factory pattern allows us to:
    1. Create fresh instances for each test (isolation)
    2. Inject a custom clock function for deterministic testing of rate limits

    Args:
        now_fn: Optional function that returns the current time as a float
                (seconds since epoch). If not provided, uses time.time().

                WHY THIS EXISTS: Tests inject a fake clock so they can
                "advance time" and verify rate limiting behavior without
                actually waiting 60 seconds.

    Returns:
        A configured FastAPI application instance ready to serve requests.

    Example:
        # For production:
        app = create_app()

        # For testing with a controllable clock:
        fake_time = 1000000.0
        app = create_app(now_fn=lambda: fake_time)
    """

    # Create the FastAPI application instance
    app = FastAPI()

    # -------------------------------------------------------------------------
    # DEPENDENCY SETUP
    # -------------------------------------------------------------------------
    # These components work together to provide the RAG functionality.
    # They are created once and shared across all requests.

    # InMemoryStore: Holds all documents and chunks in memory (dict-based)
    # - Documents keyed by (tenant_id, document_id)
    # - Chunks keyed by tenant_id, then filtered by document_id
    store = InMemoryStore()

    # RAGService: The brain of the operation - you'll implement its methods!
    # It coordinates all the components below to handle ingest and query.
    service = RAGService(
        store=store,

        # FakeEmbedder: Converts text to vectors for similarity search
        # Uses SHA256 hashing for deterministic, reproducible embeddings
        embedder=FakeEmbedder(),

        # FakeGenerator: Creates natural language answers from retrieved context
        # ⚠️  Throws TimeoutError if context > 1200 chars - you must handle this!
        generator=FakeGenerator(),

        # LRUCache: Caches retrieval results to speed up repeated queries
        # Capacity of 128 entries before evicting least-recently-used items
        # ⚠️  YOU IMPLEMENT THIS in cache.py
        cache=LRUCache(capacity=128),

        # FixedWindowRateLimiter: Prevents query abuse
        # - Limit: 10 queries per tenant
        # - Window: 60 seconds
        # - now_fn: Injected clock for testing
        # ⚠️  YOU IMPLEMENT THIS in ratelimit.py
        rate_limiter=FixedWindowRateLimiter(limit=10, window_seconds=60, now_fn=now_fn),
    )

    # ToolRouter: Maps tool names ("rag.ingest", "rag.query", "rag.status")
    # to the corresponding RAGService methods
    router = ToolRouter(service)

    # -------------------------------------------------------------------------
    # ENDPOINT DEFINITIONS
    # -------------------------------------------------------------------------

    @app.get("/healthz")
    def healthz():
        """
        Health check endpoint.

        Used by load balancers, Kubernetes, or monitoring systems to verify
        the server is running and responsive.

        Returns:
            {"ok": True}

        Example:
            GET /healthz → {"ok": true}
        """
        return {"ok": True}

    @app.post("/v1/tools/list")
    def tools_list():
        """
        List all available tools.

        Returns the tool descriptors including name, description, and JSON
        schema for the expected input arguments. This allows clients (like
        AI assistants) to discover what tools are available and how to call them.

        Returns:
            {
                "tools": [
                    {
                        "name": "rag.ingest",
                        "description": "Ingest a document...",
                        "input_schema": {...}
                    },
                    ...
                ]
            }

        Example:
            POST /v1/tools/list → {"tools": [...]}
        """
        return router.tools_list().model_dump()

    @app.post("/v1/tools/call")
    def tools_call(req: ToolsCallRequest):
        """
        Execute a tool by name with the provided arguments.

        This is the main endpoint for interacting with the RAG system.
        It routes the request to the appropriate tool handler based on
        the tool name.

        Args:
            req: The request body containing:
                 - name: Tool name ("rag.ingest", "rag.query", or "rag.status")
                 - arguments: Dict of arguments for the tool

        Returns:
            On success:
                {"content": <tool-specific response>}

            On error:
                {"error": {"code": "<ERROR_CODE>", "message": "<description>"}}

        Error Codes:
            - BAD_REQUEST: Missing or invalid arguments
            - RATE_LIMITED: Tenant exceeded 10 queries per 60 seconds
            - INTERNAL: Unexpected server error

        Examples:
            # Successful ingest
            POST /v1/tools/call
            Body: {"name": "rag.ingest", "arguments": {...}}
            Response: {"content": {"status": "indexed", "chunks_indexed": 5}}

            # Rate limited
            POST /v1/tools/call
            Body: {"name": "rag.query", "arguments": {...}}
            Response: {"error": {"code": "RATE_LIMITED", "message": "..."}}
        """
        try:
            # Route the tool call and wrap successful result in "content"
            return {"content": router.tools_call(req.name, req.arguments)}
        except RAGError as e:
            # RAGError is our controlled exception type - convert to error response
            # This includes BAD_REQUEST and RATE_LIMITED errors
            return {"error": {"code": e.code, "message": e.message}}

    return app


# =============================================================================
# DEFAULT APPLICATION INSTANCE
# =============================================================================

# Create the default app instance for production use.
# This is what uvicorn loads when you run:
#     uvicorn rag_tool_server.http_app:app
#
# For testing, use create_app() directly to get a fresh instance with
# an injectable clock.
app = create_app()
