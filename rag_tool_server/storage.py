from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

@dataclass
class StoredChunk:
    tenant_id: str
    document_id: str
    chunk_id: str
    text: str
    start: int
    end: int
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

class InMemoryStore:
    def __init__(self) -> None:
        self._docs: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._chunks: Dict[str, List[StoredChunk]] = {}

    def upsert_document(self, tenant_id: str, document_id: str, doc: Dict[str, Any]) -> None:
        self._docs[(tenant_id, document_id)] = doc

    def delete_chunks_for_document(self, tenant_id: str, document_id: str) -> None:
        chunks = self._chunks.get(tenant_id, [])
        self._chunks[tenant_id] = [c for c in chunks if c.document_id != document_id]

    def add_chunks(self, tenant_id: str, chunks: List[StoredChunk]) -> None:
        self._chunks.setdefault(tenant_id, []).extend(chunks)

    def get_chunks(self, tenant_id: str) -> List[StoredChunk]:
        return list(self._chunks.get(tenant_id, []))

    def counts(self, tenant_id: str | None = None) -> Dict[str, int]:
        if tenant_id is None:
            docs = len(self._docs)
            chunks = sum(len(v) for v in self._chunks.values())
        else:
            docs = sum(1 for (t, _d) in self._docs.keys() if t == tenant_id)
            chunks = len(self._chunks.get(tenant_id, []))
        return {"documents": docs, "chunks": chunks}
