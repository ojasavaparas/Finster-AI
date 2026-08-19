"""
AI Components for RAG System
=============================

This module provides embedding and generation components for the RAG system.

COMPONENTS
----------

Embedders:
    FakeEmbedder (used by tests):
        Deterministic hash-based embedder. Fast and reproducible.
    
    RealEmbedder (production example):
        Uses HuggingFace sentence-transformers for true semantic similarity.
        Requires: pip install sentence-transformers

Generators:
    FakeGenerator (used by tests):
        Deterministic answer generator. Raises TimeoutError on large context.
    
    OpenAIGenerator (production example):
        Uses OpenAI API for real LLM generation.
        Requires: pip install openai + OPENAI_API_KEY env var


USING REAL EMBEDDINGS (Optional)
--------------------------------

    pip install sentence-transformers
    
    from rag_tool_server.fake_ai import RealEmbedder
    embedder = RealEmbedder()
    vec = embedder.embed("Hello world")  # True semantic embedding


USING OPENAI GENERATION (Optional)
----------------------------------

    pip install openai
    export OPENAI_API_KEY="sk-..."
    
    from rag_tool_server.fake_ai import OpenAIGenerator
    generator = OpenAIGenerator()
    answer = generator.generate("What is Python?", ["Python is a language..."])


HANDLING TIMEOUTS
-----------------

The FakeGenerator raises TimeoutError when context exceeds the limit.
Your query() implementation MUST catch this and provide a fallback:

    try:
        answer = generator.generate(query, contexts)
    except TimeoutError:
        answer = f"Excerpt: {citations[0].snippet}" if citations else "No results"
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Sequence, Optional, Any
import hashlib
import math
import os

# Load environment variables from .env file (if present)
try:
    from dotenv import load_dotenv
    load_dotenv()
except (ImportError, PermissionError, OSError):
    pass  # dotenv not available or .env not accessible - rely on system env vars


# =============================================================================
# OPTIONAL DEPENDENCIES
# =============================================================================

# Sentence Transformers (for real embeddings)
_SENTENCE_TRANSFORMER_AVAILABLE = False
_REAL_MODEL: Optional[Any] = None

try:
    from sentence_transformers import SentenceTransformer
    _SENTENCE_TRANSFORMER_AVAILABLE = True
except ImportError:
    pass


def _get_real_model() -> Any:
    """Lazily load the real embedding model (all-MiniLM-L6-v2)."""
    global _REAL_MODEL
    if _REAL_MODEL is None:
        if not _SENTENCE_TRANSFORMER_AVAILABLE:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with: pip install sentence-transformers"
            )
        _REAL_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    return _REAL_MODEL


# OpenAI (for real generation)
_OPENAI_AVAILABLE = False

try:
    import openai
    _OPENAI_AVAILABLE = True
except ImportError:
    openai = None  # type: ignore


# =============================================================================
# CUSTOM EXCEPTIONS
# =============================================================================

class TokenLimitExceeded(TimeoutError):
    """
    Raised when the context exceeds the token limit.
    
    Subclass of TimeoutError for backward compatibility.
    """
    def __init__(self, message: str, token_count: int = 0, limit: int = 0):
        super().__init__(message)
        self.token_count = token_count
        self.limit = limit


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _hash_bytes(s: str) -> bytes:
    """Generate a deterministic hash for a string."""
    return hashlib.sha256(s.encode("utf-8")).digest()


# =============================================================================
# REAL EMBEDDER (Production Example)
# =============================================================================

@dataclass
class RealEmbedder:
    """
    Real semantic embedder using HuggingFace sentence-transformers.
    
    Model: all-MiniLM-L6-v2 (384 dimensions, ~80MB)
    
    Requirements:
        pip install sentence-transformers
    
    Example:
        embedder = RealEmbedder()
        vec1 = embedder.embed("I am happy")
        vec2 = embedder.embed("I am joyful")  # High similarity with vec1
    
    Note: Tests use FakeEmbedder for speed and reliability.
    """
    model_name: str = 'all-MiniLM-L6-v2'
    _model: Any = field(default=None, repr=False)
    
    def embed(self, text: str) -> List[float]:
        """Convert text to a 384-dimensional semantic embedding."""
        model = _get_real_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()


# =============================================================================
# FAKE EMBEDDER (Used by Tests)
# =============================================================================

@dataclass
class FakeEmbedder:
    """
    Deterministic text embedder for testing.
    
    Uses hash-based bag-of-words approach. Only matches on exact words,
    not semantic meaning ("happy" and "joyful" will NOT be similar).
    
    Attributes:
        dim: Output vector dimensionality (default: 64)
    
    Example:
        embedder = FakeEmbedder()
        vec = embedder.embed("hello world")
    """
    dim: int = 64

    def embed(self, text: str) -> List[float]:
        """Convert text to a normalized vector."""
        vec = [0.0] * self.dim
        for token in text.lower().split():
            h = int.from_bytes(_hash_bytes(token)[:8], "big", signed=False)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


# =============================================================================
# OPENAI GENERATOR (Production Example)
# =============================================================================

@dataclass
class OpenAIGenerator:
    """
    Real LLM generator using OpenAI API.
    
    This shows how you would integrate with OpenAI in a production RAG system.
    
    Requirements:
        pip install openai
        export OPENAI_API_KEY="sk-..."
    
    Attributes:
        model: The OpenAI model to use (default: gpt-4o-mini)
        max_tokens: Maximum tokens in the response
        temperature: Controls randomness (0 = deterministic)
    
    Example:
        generator = OpenAIGenerator()
        answer = generator.generate(
            query="What is the refund policy?",
            contexts=["Our refund policy allows returns within 30 days..."]
        )
    
    Note: Tests use FakeGenerator to avoid API costs and ensure reproducibility.
    """
    model: str = "gpt-4.1-2025-04-14"
    max_tokens: int = 500
    temperature: float = 0.0  # Deterministic for reproducibility
    api_key: Optional[str] = None
    
    def __post_init__(self):
        # Get API key from parameter or environment
        self.api_key = self.api_key or os.environ.get("OPENAI_API_KEY")
    
    def generate(self, query: str, contexts: Sequence[str]) -> str:
        """
        Generate an answer using OpenAI's API.
        
        Args:
            query: The user's question
            contexts: Retrieved document chunks to use as context
        
        Returns:
            The generated answer string
        
        Raises:
            ImportError: If openai package is not installed
            ValueError: If OPENAI_API_KEY is not set
            openai.OpenAIError: On API errors
        """
        if not _OPENAI_AVAILABLE:
            raise ImportError(
                "openai is not installed. "
                "Install it with: pip install openai"
            )
        
        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it with: export OPENAI_API_KEY='sk-...'"
            )
        
        # Build the prompt with retrieved context
        context_text = "\n\n---\n\n".join(contexts)
        
        system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Only use information from the context to answer. If the context doesn't contain relevant information, say so.
Keep your answer concise and cite the relevant parts of the context."""

        user_prompt = f"""Context:
{context_text}

Question: {query}

Answer based on the context above:"""

        # Call OpenAI API
        client = openai.OpenAI(api_key=self.api_key)
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        
        return response.choices[0].message.content or ""


# =============================================================================
# FAKE GENERATOR (Used by Tests)
# =============================================================================

@dataclass
class FakeGenerator:
    """
    Deterministic answer generator for testing.
    
    IMPORTANT: Raises TimeoutError when context exceeds max_context_chars!
    Your query() implementation MUST handle this gracefully.
    
    Attributes:
        max_context_chars: Maximum allowed context size (default: 1200)
    
    Example:
        generator = FakeGenerator()
        answer = generator.generate("What is X?", ["X is a thing."])
        # Returns: "Answer based on retrieved context: X is a thing."
    """
    max_context_chars: int = 1200

    def count_tokens(self, text: str) -> int:
        """Approximate token count (~4 chars per token)."""
        return len(text) // 4

    def generate(self, query: str, contexts: Sequence[str]) -> str:
        """
        Generate a deterministic answer.
        
        Raises:
            TimeoutError: If context exceeds max_context_chars
        """
        joined = "\n".join(contexts)
        
        if len(joined) > self.max_context_chars:
            raise TokenLimitExceeded(
                f"generation timed out: context has {len(joined)} chars, "
                f"limit is {self.max_context_chars}",
                token_count=self.count_tokens(joined),
                limit=self.max_context_chars // 4
            )
        
        lead = contexts[0].strip()[:200] if contexts else ""
        return f"Answer based on retrieved context: {lead}"
