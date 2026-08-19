from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class Chunk:
    text: str
    start: int
    end: int

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> List[Chunk]:
    """Character-based chunking with overlap.
    Overlap is clamped to [0, chunk_size-1].
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text:
        return []
    overlap = max(0, min(overlap, chunk_size - 1))
    step = chunk_size - overlap
    chunks: List[Chunk] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(i + chunk_size, n)
        chunks.append(Chunk(text=text[i:j], start=i, end=j))
        if j == n:
            break
        i += step
    return chunks
