import pytest
import httpx
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_tools_list_http(app):
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.post("/v1/tools/list")
        data = r.json()
        names = {t["name"] for t in data["tools"]}
        assert {"rag.ingest", "rag.query", "rag.status"} <= names
