# Conceptual Questions

Answer these questions briefly (2-4 sentences each) directly in this file.

These questions assess your understanding of RAG systems and the design decisions
behind them. There are no trick questions—we want to see how you think about
these problems.

---

## Q1: Cosine Similarity

We use cosine similarity to compare embeddings. Why is cosine similarity
preferred over Euclidean distance for comparing text embeddings? Give a
concrete example where they would produce different rankings.

**Your answer:**




---

## Q2: Chunking Strategy

Our `chunk_text()` function uses fixed-size character chunking with overlap.
What is one problem with this approach, and what alternative chunking strategy
might work better for a knowledge base of technical documentation?

**Your answer:**




---

## Q3: Cache Invalidation

Our query cache is keyed by `(tenant_id, query, top_k, filters)`. After a
document is re-ingested with updated content, cached queries may return
stale results. How would you solve this problem?

**Your answer:**




---

## Q4: Rate Limiting

We use a fixed-window rate limiter (10 requests per 60 seconds). What is one
weakness of fixed-window rate limiting, and what alternative algorithm would
address it?

**Your answer:**




---

## Q5: Generation Fallback

The `FakeGenerator` raises `TimeoutError` when the context is too large. In a
production RAG system with a real LLM, what are two strategies for handling
queries that retrieve more context than the model's token limit?

**Your answer:**




