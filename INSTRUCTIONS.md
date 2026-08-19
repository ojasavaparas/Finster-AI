# Interview Instructions

Welcome! This is a 60-minute technical assessment.

---

## Your Task

Implement the core logic for a RAG (Retrieval-Augmented Generation) tool service.

### You Will Implement:

| File | What to Implement | Time |
|------|-------------------|------|
| `rag_tool_server/similarity.py` | `cosine()` function | ~10 min |
| `rag_tool_server/rag_core.py` | `ingest()` method | ~10 min |
| `rag_tool_server/rag_core.py` | `query()` method | ~20 min |

### Already Provided (ready to use):

| File | What's Provided |
|------|-----------------|
| `rag_tool_server/cache.py` | ✅ `LRUCache` - use `cache.get(key)` and `cache.set(key, value)` |
| `rag_tool_server/ratelimit.py` | ✅ `FixedWindowRateLimiter` - use `rate_limiter.allow(tenant_id)` |

---

## Quick Start

### GitHub Codespaces (Recommended)

Click the badge in README or:
1. Go to the repo on GitHub
2. Click **Code** → **Codespaces** → **Create codespace**
3. Wait ~2 min for setup
4. You're ready!

---

## Running Tests

```bash
# Run all tests
pytest -v

# Run similarity tests only
pytest tests/test_similarity.py -v

# Run with short traceback
pytest -v --tb=short
```

---

## Suggested Order

### 1. Start with `similarity.py` (~10 min)

Implement the `cosine()` function for comparing embedding vectors.

```bash
pytest tests/test_similarity.py -v
```

### 2. Then `rag_core.py` → `ingest()` (~10 min)

Implement document ingestion: chunk → embed → store.

Read the docstring for hints on what methods to use.

### 3. Then `rag_core.py` → `query()` (~20 min)

Implement query: rate limit → cache check → embed → score → filter → generate.

Key things to remember:
- Use `self.rate_limiter.allow(tenant_id)` - raise error if not allowed
- Use `self.cache.get(key)` and `self.cache.set(key, value)`
- Catch `TimeoutError` from generator and provide fallback

```bash
pytest -v --tb=short
```

---

## Key Files to Reference

| File | What It Contains |
|------|------------------|
| `rag_core.py` | Architecture diagram, method signatures, hints |
| `storage.py` | `StoredChunk` structure and store methods |
| `fake_ai.py` | How embedder and generator work |
| `api_types.py` | `Citation` and `QueryDebug` structures |

---

## Tips

✅ **Read the docstrings** - They contain requirements and hints  
✅ **Test incrementally** - Run tests after each component  
✅ **Ask questions** - If something is unclear, ask!  
✅ **Handle edge cases** - Empty inputs, zero vectors, etc.  

---

## 🎉 See It Working! (Live Demo)

Once tests pass, run the live server:

**Terminal 1:**
```bash
uvicorn rag_tool_server.http_app:app --port 8000
```

**Terminal 2:**
```bash
./demo.sh
```

This ingests sample documents and runs real queries!

---

## What We're Looking For

- Correct implementation of requirements
- Clean, readable code
- Handling of edge cases
- Understanding of RAG concepts

---

Good luck! 🚀
