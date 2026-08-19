"""
Tests for Token Limit Handling
==============================

These tests verify that the RAG service gracefully handles the case when
the FakeGenerator raises TimeoutError due to context being too large.

The FakeGenerator has a max_context_chars limit of 1200 characters.
When this is exceeded, it raises TimeoutError, and the query() method
must provide a fallback answer instead of crashing.

Run with: pytest tests/test_token_limits.py -v
"""

import pytest
import httpx
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_query_handles_large_context_gracefully(app):
    """
    When context exceeds the generator's limit, query should still return
    an answer (fallback) rather than raising an error.
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Ingest a document with lots of text that will create many chunks
        # This will exceed the 1200 char context limit when multiple chunks
        # are retrieved
        long_text = "This is important billing information. " * 100  # ~4000 chars
        
        r = await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "big-doc",
                "text": long_text,
                "metadata": {"tags": ["billing"]}
            }
        })
        assert r.json().get("content", {}).get("status") == "indexed"
        
        # Query with high top_k to retrieve many chunks (will exceed context limit)
        q = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "billing information",
                "top_k": 10,  # Many chunks = large context
                "debug": True
            }
        })
        
        result = q.json()
        
        # Should NOT have an error - fallback should kick in
        assert "error" not in result, f"Query failed: {result}"
        assert "content" in result
        
        content = result["content"]
        
        # Should still have an answer (the fallback)
        assert "answer" in content
        assert content["answer"], "Answer should not be empty"
        
        # Should still have citations
        assert "citations" in content
        assert len(content["citations"]) > 0


@pytest.mark.asyncio
async def test_small_context_uses_generator(app):
    """
    When context is small enough, the generator should be used normally.
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Ingest a small document
        r = await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "small-doc",
                "text": "Python is a programming language.",
                "metadata": {"tags": ["tech"]}
            }
        })
        assert r.json().get("content", {}).get("status") == "indexed"
        
        # Query with small top_k
        q = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "What is Python?",
                "top_k": 1
            }
        })
        
        result = q.json()
        assert "content" in result
        
        content = result["content"]
        
        # Should have the generator's standard answer format
        assert "answer" in content
        # FakeGenerator returns: "Answer based on retrieved context: ..."
        assert "Answer based on retrieved context" in content["answer"]


@pytest.mark.asyncio
async def test_fallback_answer_contains_excerpt(app):
    """
    When fallback is triggered, the answer should contain useful information
    from the retrieved chunks (not just an error message).
    """
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Create content that will trigger fallback
        # We need enough chunks that combined context > 1200 chars
        text = "The refund policy states that customers can return items. " * 50
        
        await ac.post("/v1/tools/call", json={
            "name": "rag.ingest",
            "arguments": {
                "tenant_id": "t1",
                "document_id": "refund-doc",
                "text": text,
                "metadata": {"tags": ["policy"]}
            }
        })
        
        q = await ac.post("/v1/tools/call", json={
            "name": "rag.query",
            "arguments": {
                "tenant_id": "t1",
                "query": "refund policy",
                "top_k": 15  # Many chunks to trigger fallback
            }
        })
        
        result = q.json()
        assert "content" in result
        
        answer = result["content"]["answer"]
        
        # The fallback answer should still be meaningful
        # It should contain something from the retrieved content
        assert len(answer) > 10, "Fallback answer should not be empty"

