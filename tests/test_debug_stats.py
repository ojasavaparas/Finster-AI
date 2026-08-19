"""
Tests for Debug Statistics
===========================

These tests verify that the query() method correctly populates the
QueryDebug fields when debug=True is passed.

Debug fields:
- cache_hit: Whether results came from cache
- chunks_considered: Total chunks before filtering
- chunks_after_filter: Chunks after tag filtering
- top_scores: Similarity scores of returned citations

Run with: pytest tests/test_debug_stats.py -v
"""

import pytest
import httpx
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_debug_includes_chunks_considered(app):
    """
    Debug output should include the total number of chunks considered
    before any filtering.
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Ingest a document
        await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "doc-1",
                "text": "Alpha beta gamma delta epsilon.",
                "metadata": {"tags": ["test"]}
            }
        })
        
        # Query with debug=True
        q = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "alpha",
                "top_k": 5,
                "debug": True
            }
        })
        
        result = q.json()
        assert "content" in result
        
        debug = result["content"].get("debug", {})
        
        # Should have chunks_considered field
        assert "chunks_considered" in debug
        assert debug["chunks_considered"] > 0


@pytest.mark.asyncio
async def test_debug_includes_chunks_after_filter(app):
    """
    Debug output should show how many chunks remain after tag filtering.
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Ingest documents with different tags
        await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "billing-doc",
                "text": "Billing information and payment details.",
                "metadata": {"tags": ["billing"]}
            }
        })
        
        await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "tech-doc",
                "text": "Technical documentation and API reference.",
                "metadata": {"tags": ["tech"]}
            }
        })
        
        # Query with tag filter and debug=True
        q = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "information",
                "filters": {"tags_any": ["billing"]},
                "top_k": 5,
                "debug": True
            }
        })
        
        result = q.json()
        assert "content" in result
        
        debug = result["content"].get("debug", {})
        
        # Should have both counts
        assert "chunks_considered" in debug
        assert "chunks_after_filter" in debug
        
        # After filtering, should have fewer (or equal) chunks
        assert debug["chunks_after_filter"] <= debug["chunks_considered"]
        
        # With the billing filter, should have filtered some out
        # (at least the tech-doc chunks should be removed)
        assert debug["chunks_after_filter"] < debug["chunks_considered"]


@pytest.mark.asyncio
async def test_debug_includes_top_scores(app):
    """
    Debug output should include the similarity scores of returned citations.
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Ingest a document
        await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "doc-1",
                "text": "Python is a programming language used for web development.",
                "metadata": {"tags": ["tech"]}
            }
        })
        
        # Query with debug=True
        q = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "Python programming",
                "top_k": 3,
                "debug": True
            }
        })
        
        result = q.json()
        assert "content" in result
        
        debug = result["content"].get("debug", {})
        citations = result["content"].get("citations", [])
        
        # Should have top_scores field
        assert "top_scores" in debug
        
        # Number of scores should match number of citations
        assert len(debug["top_scores"]) == len(citations)
        
        # Scores should be in descending order (highest first)
        scores = debug["top_scores"]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], "Scores should be in descending order"
        
        # Scores should be between -1 and 1 (cosine similarity range)
        for score in scores:
            assert -1.0 <= score <= 1.0


@pytest.mark.asyncio
async def test_debug_false_excludes_debug_info(app):
    """
    When debug=False (or not specified), the debug field should be None
    or not include extended stats.
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Ingest a document
        await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "doc-1",
                "text": "Some test content.",
                "metadata": {}
            }
        })
        
        # Query WITHOUT debug=True
        q = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "test",
                "top_k": 3
                # Note: debug is not specified (defaults to False)
            }
        })
        
        result = q.json()
        assert "content" in result
        
        # Debug should be None or minimal
        debug = result["content"].get("debug")
        assert debug is None or debug == {}, "Debug should be empty when debug=False"


@pytest.mark.asyncio
async def test_debug_cache_hit_on_second_query(app):
    """
    The second identical query should show cache_hit=True in debug.
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Ingest a document
        await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "doc-1",
                "text": "Cache testing document content.",
                "metadata": {}
            }
        })
        
        query_params = {
            "tenant_id": "t1",
            "query": "cache test",
            "top_k": 3,
            "debug": True
        }
        
        # First query - should be cache miss
        q1 = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": query_params
        })
        
        debug1 = q1.json()["content"].get("debug", {})
        assert debug1.get("cache_hit") is False, "First query should be cache miss"
        
        # Second identical query - should be cache hit
        q2 = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": query_params
        })
        
        debug2 = q2.json()["content"].get("debug", {})
        assert debug2.get("cache_hit") is True, "Second query should be cache hit"

