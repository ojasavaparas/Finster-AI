import pytest
import httpx
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_tenant_isolation_and_tag_filters(app):
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        await ac.post("/v1/tools/call", json={"name":"rag.ingest","arguments":{
            "tenant_id":"t1","document_id":"doc-a","text":"refund policy for billing issues","metadata":{"tags":["billing"]}
        }})
        await ac.post("/v1/tools/call", json={"name":"rag.ingest","arguments":{
            "tenant_id":"t2","document_id":"doc-b","text":"secret internal roadmap","metadata":{"tags":["internal"]}
        }})

        q1 = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
            "tenant_id":"t1","query":"roadmap","top_k":5
        }})
        out1 = q1.json()["content"]
        assert all(c["document_id"] != "doc-b" for c in out1["citations"])

        q2 = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
            "tenant_id":"t1","query":"refund","filters":{"tags_any":["billing"]}, "top_k":5
        }})
        out2 = q2.json()["content"]
        assert out2["citations"], "expected citations with billing tag"
