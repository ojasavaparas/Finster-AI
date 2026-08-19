"""
Tests for Cosine Similarity Implementation
==========================================

These tests verify that the candidate's cosine similarity implementation
is mathematically correct and handles edge cases properly.

Run with: pytest tests/test_similarity.py -v
"""

import pytest
import math
from rag_tool_server.similarity import cosine


class TestCosineSimilarityBasics:
    """Test basic cosine similarity behavior."""

    def test_identical_vectors_return_one(self):
        """Identical vectors should have similarity of exactly 1.0."""
        assert cosine([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
        assert cosine([0.5, 0.5], [0.5, 0.5]) == pytest.approx(1.0)
        assert cosine([1], [1]) == pytest.approx(1.0)

    def test_orthogonal_vectors_return_zero(self):
        """Perpendicular (orthogonal) vectors should have similarity of 0.0."""
        # [1, 0] and [0, 1] are perpendicular in 2D
        assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
        # [1, 0, 0] and [0, 1, 0] are perpendicular in 3D
        assert cosine([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)

    def test_opposite_vectors_return_negative_one(self):
        """Opposite vectors should have similarity of exactly -1.0."""
        assert cosine([1, 0], [-1, 0]) == pytest.approx(-1.0)
        assert cosine([1, 2, 3], [-1, -2, -3]) == pytest.approx(-1.0)

    def test_similar_vectors_return_between_zero_and_one(self):
        """Partially similar vectors should score between 0 and 1."""
        score = cosine([1, 1], [1, 0])
        assert 0 < score < 1
        # Expected: 1 / (√2 × 1) = 1/√2 ≈ 0.7071
        assert score == pytest.approx(1 / math.sqrt(2))

    def test_slightly_different_vectors(self):
        """Vectors that are close but not identical."""
        # [3, 4] and [4, 3] are similar but not the same
        score = cosine([3, 4], [4, 3])
        # dot = 12+12=24, |a|=5, |b|=5, cos = 24/25 = 0.96
        assert score == pytest.approx(0.96)


class TestCosineSimilarityEdgeCases:
    """Test edge cases and error handling."""

    def test_different_length_vectors_raise_error(self):
        """Vectors of different lengths should raise ValueError."""
        with pytest.raises(ValueError):
            cosine([1, 2, 3], [1, 2])

        with pytest.raises(ValueError):
            cosine([1], [1, 2, 3, 4, 5])

        with pytest.raises(ValueError):
            cosine([], [1])

    def test_zero_vector_returns_zero(self):
        """Zero vectors should return 0.0, not raise an error."""
        # A zero vector has no direction, so similarity is undefined
        # We conventionally return 0.0 to avoid division by zero
        assert cosine([0, 0, 0], [1, 2, 3]) == pytest.approx(0.0)
        assert cosine([1, 2, 3], [0, 0, 0]) == pytest.approx(0.0)
        assert cosine([0, 0], [0, 0]) == pytest.approx(0.0)

    def test_single_element_vectors(self):
        """Single-element vectors should work correctly."""
        assert cosine([5], [5]) == pytest.approx(1.0)
        assert cosine([5], [-5]) == pytest.approx(-1.0)
        assert cosine([3], [4]) == pytest.approx(1.0)  # Same direction in 1D

    def test_empty_vectors_same_length(self):
        """Two empty vectors - edge case."""
        # Both have length 0, so they're "equal" but magnitude is 0
        # Should return 0.0 (zero vector case)
        assert cosine([], []) == pytest.approx(0.0)


class TestCosineSimilarityHighDimensional:
    """Test with high-dimensional vectors like real embeddings."""

    def test_64_dimensional_vectors(self):
        """Should work with 64-dim vectors (matching FakeEmbedder)."""
        # Create two 64-dim vectors
        a = [1.0] * 64
        b = [1.0] * 64
        assert cosine(a, b) == pytest.approx(1.0)

    def test_64_dim_partial_overlap(self):
        """Vectors with partial overlap in high dimensions."""
        # First half matches, second half is zero vs non-zero
        a = [1.0] * 32 + [0.0] * 32
        b = [1.0] * 32 + [1.0] * 32

        # dot = 32, |a| = √32, |b| = √64 = 8
        # cos = 32 / (√32 × 8) = 32 / (5.657 × 8) ≈ 0.707
        score = cosine(a, b)
        assert score == pytest.approx(32 / (math.sqrt(32) * math.sqrt(64)))

    def test_sparse_vectors(self):
        """Vectors with mostly zeros (sparse)."""
        # Only one non-zero element each, but in different positions
        a = [0] * 63 + [1]  # Last element is 1
        b = [1] + [0] * 63  # First element is 1
        assert cosine(a, b) == pytest.approx(0.0)  # Orthogonal

        # Same position
        a = [0] * 63 + [1]
        b = [0] * 63 + [1]
        assert cosine(a, b) == pytest.approx(1.0)  # Identical


class TestCosineSimilarityNormalized:
    """Test behavior with pre-normalized vectors."""

    def test_unit_vectors(self):
        """Pre-normalized (unit) vectors should work correctly."""
        # Unit vectors have magnitude 1
        a = [1 / math.sqrt(2), 1 / math.sqrt(2)]  # 45 degrees
        b = [1, 0]  # 0 degrees

        score = cosine(a, b)
        # cos(45°) = 1/√2 ≈ 0.7071
        assert score == pytest.approx(1 / math.sqrt(2))

    def test_normalized_vs_unnormalized_same_direction(self):
        """Scaling a vector shouldn't change cosine similarity."""
        a = [1, 2, 3]
        b = [2, 4, 6]  # Same direction, just scaled by 2

        # These should have cosine similarity of 1.0 (same direction)
        assert cosine(a, b) == pytest.approx(1.0)

    def test_magnitude_independence(self):
        """Cosine similarity should not depend on vector magnitude."""
        # [1, 1] and [100, 100] point in the same direction
        small = [1, 1]
        large = [100, 100]
        assert cosine(small, large) == pytest.approx(1.0)

        # [1, 0] and [0.001, 0] point in the same direction
        assert cosine([1, 0], [0.001, 0]) == pytest.approx(1.0)


class TestCosineSimilarityNumericalStability:
    """Test numerical edge cases."""

    def test_very_small_values(self):
        """Should handle very small floating point values."""
        a = [1e-10, 1e-10]
        b = [1e-10, 1e-10]
        assert cosine(a, b) == pytest.approx(1.0)

    def test_mixed_positive_negative(self):
        """Vectors with mixed positive and negative values."""
        a = [1, -1, 1, -1]
        b = [1, 1, 1, 1]
        # dot = 1 - 1 + 1 - 1 = 0
        assert cosine(a, b) == pytest.approx(0.0)

    def test_float_precision(self):
        """Result should be within floating point precision."""
        a = [0.1, 0.2, 0.3]
        b = [0.1, 0.2, 0.3]
        # Should be exactly 1.0 (or very close due to float representation)
        assert cosine(a, b) == pytest.approx(1.0, abs=1e-10)

