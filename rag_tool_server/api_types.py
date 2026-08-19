"""
API Types for RAG Tool Server
=============================

Pydantic models for request/response validation and serialization.

These models define the contract between the transport layer (HTTP/MCP)
and the core RAG service.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# =============================================================================
# TOOL DISCOVERY
# =============================================================================

class ToolDescriptor(BaseModel):
    """Description of an available tool for discovery."""
    name: str
    description: str
    input_schema: Dict[str, Any] = Field(default_factory=dict)


class ToolsListResponse(BaseModel):
    """Response for tools/list endpoint."""
    tools: List[ToolDescriptor]


# =============================================================================
# RAG QUERY TYPES
# =============================================================================

class Citation(BaseModel):
    """
    A citation referencing a specific chunk from a document.
    
    Attributes:
        document_id: The source document identifier
        chunk_id: Unique chunk identifier (format: "{document_id}#{index}")
        score: Similarity score (higher = more relevant)
        start: Character offset where chunk starts in original document
        end: Character offset where chunk ends in original document
        snippet: Preview of the chunk text (max 160 characters)
    """
    document_id: str
    chunk_id: str
    score: float
    start: int
    end: int
    snippet: str


class QueryDebug(BaseModel):
    """
    Debug information for a query (only included when debug=True).
    
    This helps diagnose retrieval quality and performance issues.
    
    Attributes:
        cache_hit: Whether the retrieval results came from cache
        chunks_considered: Total chunks in the tenant's index (before filtering)
        chunks_after_filter: Chunks remaining after applying tag filters
        top_scores: Similarity scores of the returned citations
    
    Example:
        {
            "cache_hit": false,
            "chunks_considered": 150,
            "chunks_after_filter": 45,
            "top_scores": [0.92, 0.87, 0.81, 0.75, 0.68]
        }
    """
    cache_hit: bool = False
    chunks_considered: int = 0
    chunks_after_filter: int = 0
    top_scores: List[float] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """
    Response for a RAG query.
    
    Attributes:
        answer: The generated answer based on retrieved context
        citations: List of relevant document chunks used to generate the answer
        debug: Optional debug information (included when debug=True in request)
    """
    answer: str
    citations: List[Citation]
    debug: Optional[QueryDebug] = None


# =============================================================================
# RAG INGEST TYPES
# =============================================================================

class IngestResponse(BaseModel):
    """
    Response after ingesting a document.
    
    Attributes:
        status: Always "indexed" on success
        chunks_indexed: Number of chunks created from the document
    """
    status: str
    chunks_indexed: int


# =============================================================================
# STATUS TYPES
# =============================================================================

class StatusResponse(BaseModel):
    """
    Response for status query.
    
    Attributes:
        documents: Number of documents in the tenant's index
        chunks: Total number of chunks across all documents
    """
    documents: int
    chunks: int
