"""
Vector Similarity for RAG Retrieval
====================================

⚠️  IMPLEMENT: cosine()

This function computes the similarity between embedding vectors.
It is used to find which document chunks are most relevant to a query.

FORMULA REMINDER
----------------

                        A · B
    cosine(A, B) = ─────────────
                   ‖A‖ × ‖B‖

Where:
    • A · B = dot product
    • ‖A‖  = magnitude (L2 norm) of A


REQUIREMENTS
------------
- Return a float in range [-1.0, 1.0]
- Raise ValueError if vectors have different lengths
- Handle zero vectors gracefully (return 0.0)


Run tests: pytest tests/test_similarity.py -v
"""

from __future__ import annotations
from typing import Sequence
import math


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Args:
        a: First vector (e.g., query embedding)
        b: Second vector (e.g., chunk embedding)

    Returns:
        Similarity score between -1.0 and 1.0

    Raises:
        ValueError: If vectors have different lengths
    """
    # TODO: Implement cosine similarity
    raise NotImplementedError
