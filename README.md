# Online Coding Test: RAG Tool Server (HTTP + MCP)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/omegafragger/interview_repo?quickstart=1)

> **⏱️ Time: 60 minutes** | **📖 Start here: [INSTRUCTIONS.md](INSTRUCTIONS.md)**

---

## Goal

Implement the core logic for a small "RAG as a Tool" service. The transport
layers (HTTP and MCP) are already provided—you focus on the business logic.

This test assesses both your **implementation skills** and your **understanding
of RAG systems**.

---

## What You Will Do

### Part 1: Implementation

Implement the following components:

| File | What to Implement | Time |
|------|-------------------|------|
| `rag_tool_server/similarity.py` | `cosine()` - Compare embedding vectors | ~10 min |
| `rag_tool_server/rag_core.py` | `ingest()` - Store documents with embeddings | ~10 min |
| `rag_tool_server/rag_core.py` | `query()` - Retrieve and generate answers | ~20 min |

### Already Provided (no changes needed):

| File | Description |
|------|-------------|
| `rag_tool_server/cache.py` | ✅ LRU cache (ready to use) |
| `rag_tool_server/ratelimit.py` | ✅ Rate limiter (ready to use) |

### Part 2: Conceptual Questions

Answer 2-3 questions from `QUESTIONS.md` verbally during the interview.

---

## Timebox

**60 minutes**

- ~40 min: Implementation (similarity + ingest + query)
- ~10 min: Code walkthrough with interviewer
- ~10 min: Conceptual questions + wrap-up

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Tests will fail until you implement the required components.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Transport Layer (provided)                   │
│  HTTP: POST /v1/tools/list, POST /v1/tools/call, GET /healthz   │
│  MCP:  JSON-RPC over stdin/stdout                               │
└─────────────────────────────────┬───────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                     ToolRouter (provided)                       │
│  Routes: rag.ingest, rag.query, rag.status                      │
└─────────────────────────────────┬───────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RAGService (YOU IMPLEMENT)                   │
│  • ingest(): chunk, embed, store documents                      │
│  • query(): retrieve, rank, generate answers                    │
└───────────┬─────────────────────┬───────────────────┬───────────┘
            │                     │                   │
            ▼                     ▼                   ▼
┌───────────────────┐ ┌───────────────────┐ ┌───────────────────┐
│  similarity.py    │ │    cache.py       │ │  ratelimit.py     │
│  (YOU IMPLEMENT)  │ │    (provided)     │ │    (provided)     │
│                   │ │                   │ │                   │
│  cosine()         │ │  LRUCache         │ │  FixedWindow      │
│                   │ │  • get()          │ │  RateLimiter      │
│                   │ │  • set()          │ │  • allow()        │
└───────────────────┘ └───────────────────┘ └───────────────────┘
```

---

## Tool Contracts

### `rag.ingest`

Ingest a document into the tenant's index. **Idempotent**: re-ingesting the
same `document_id` replaces all existing chunks for that document.

**Arguments:**
```json
{
  "tenant_id": "t1",
  "document_id": "doc-1",
  "text": "Your document text here...",
  "metadata": {"tags": ["billing"], "source": "kb"}
}
```

**Returns:**
```json
{"status": "indexed", "chunks_indexed": 12}
```

---

### `rag.query`

Answer a question using retrieved document chunks.

**Arguments:**
```json
{
  "tenant_id": "t1",
  "query": "How do I get a refund?",
  "top_k": 5,
  "filters": {"tags_any": ["billing"]},
  "debug": true
}
```

**Returns:**
```json
{
  "answer": "Based on the retrieved context...",
  "citations": [
    {
      "document_id": "doc-1",
      "chunk_id": "doc-1#3",
      "score": 0.82,
      "start": 400,
      "end": 600,
      "snippet": "Our refund policy allows..."
    }
  ],
  "debug": {"cache_hit": false}
}
```

**Requirements:**
- **Tenant isolation**: A tenant can only query their own documents
- **Tag filtering**: `filters.tags_any` returns only chunks with matching tags
- **Caching**: Cache retrieval results; set `debug.cache_hit` accordingly
- **Rate limiting**: Max 10 queries per 60 seconds per tenant
- **Stable ordering**: Sort by score DESC, then chunk_id ASC
- **Generation fallback**: If generator times out, return excerpt-based answer
- **Snippet length**: Limit snippets to 160 characters

---

### Error Codes

| Code | When |
|------|------|
| `BAD_REQUEST` | Missing or invalid input parameters |
| `RATE_LIMITED` | Tenant exceeded 10 queries per 60 seconds |

---

## What's Provided (Don't Modify)

| File | Description |
|------|-------------|
| `http_app.py` | FastAPI HTTP transport |
| `mcp_server.py` | JSON-RPC stdio transport |
| `tool_router.py` | Routes tool calls to RAGService |
| `api_types.py` | Pydantic models for requests/responses |
| `storage.py` | In-memory document/chunk storage |
| `chunking.py` | Text chunking utility |
| `fake_ai.py` | Deterministic embedder and generator stubs |

---

## The "AI" Stubs

No API keys or model downloads needed. We use deterministic stubs:

**FakeEmbedder**: Converts text → 64-dimensional vector using hash-based approach.
Semantically similar text will have similar embeddings.

**FakeGenerator**: Creates answers from context. Throws `TimeoutError` when
context exceeds 1200 characters—you must handle this gracefully.

---

## Run Servers (Optional)

**HTTP:**
```bash
uvicorn rag_tool_server.http_app:app --reload --port 8000
```

**MCP stdio:**
```bash
python -m rag_tool_server.mcp_server
```

---

## Evaluation Criteria

| Category | Weight |
|----------|--------|
| Tests pass | 50% |
| Conceptual questions (QUESTIONS.md) | 30% |
| Code quality and clarity | 20% |

Good luck!
