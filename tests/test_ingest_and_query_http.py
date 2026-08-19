import pytest
import httpx
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_ingest_idempotent_replace_and_query_http(app):
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.post("/v1/tools/call", json={"name":"rag.ingest","arguments":{
            "tenant_id":"t1","document_id":"doc-1","text":"alpha beta gamma","metadata":{"tags":["x"]}
        }})
        j = r.json()
        assert "content" in j and j["content"]["status"] == "indexed"

        r2 = await ac.post("/v1/tools/call", json={"name":"rag.ingest","arguments":{
            "tenant_id":"t1","document_id":"doc-1","text":"delta epsilon zeta","metadata":{"tags":["x"]}
        }})
        assert r2.json()["content"]["status"] == "indexed"

        q = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
            "tenant_id":"t1","query":"delta","top_k":3,"debug":True
        }})
        out = q.json()["content"]
        assert out["citations"], out
        snippets = " ".join(c["snippet"] for c in out["citations"])
        assert "delta" in snippets.lower()
