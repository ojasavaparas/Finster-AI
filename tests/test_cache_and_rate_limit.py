import pytest
import httpx
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_cache_hit_and_rate_limit(app, test_clock):
    _now, advance = test_clock
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        await ac.post("/v1/tools/call", json={"name":"rag.ingest","arguments":{
            "tenant_id":"t1","document_id":"doc-1","text":"alpha beta gamma delta","metadata":{"tags":["x"]}
        }})

        q1 = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
            "tenant_id":"t1","query":"delta","top_k":3,"debug":True
        }})
        out1 = q1.json()["content"]
        assert out1["debug"]["cache_hit"] is False

        q2 = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
            "tenant_id":"t1","query":"delta","top_k":3,"debug":True
        }})
        out2 = q2.json()["content"]
        assert out2["debug"]["cache_hit"] is True

        for _ in range(8):
            r = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
                "tenant_id":"t1","query":"delta","top_k":1
            }})
            assert "content" in r.json()

        r_limit = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
            "tenant_id":"t1","query":"delta","top_k":1
        }})
        body = r_limit.json()
        assert "error" in body, body
        assert body["error"]["code"] == "RATE_LIMITED"

        advance(61)
        r_ok = await ac.post("/v1/tools/call", json={"name":"rag.query","arguments":{
            "tenant_id":"t1","query":"delta","top_k":1
        }})
        assert "content" in r_ok.json()
