from __future__ import annotations
from typing import Any, Dict, List

from .api_types import ToolDescriptor, ToolsListResponse
from .rag_core import RAGError, RAGService

TOOLS: List[ToolDescriptor] = [
    ToolDescriptor(
        name="rag.ingest",
        description="Ingest a document into the tenant index (idempotent; replaces).",
        input_schema={
            "type": "object",
            "required": ["tenant_id", "document_id", "text"],
            "properties": {
                "tenant_id": {"type": "string"},
                "document_id": {"type": "string"},
                "text": {"type": "string"},
                "metadata": {"type": "object"},
            },
        },
    ),
    ToolDescriptor(
        name="rag.query",
        description="Answer a question using retrieval (with citations).",
        input_schema={
            "type": "object",
            "required": ["tenant_id", "query"],
            "properties": {
                "tenant_id": {"type": "string"},
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
                "filters": {"type": "object"},
                "debug": {"type": "boolean", "default": False},
            },
        },
    ),
    ToolDescriptor(
        name="rag.status",
        description="Return document/chunk counts for a tenant.",
        input_schema={
            "type": "object",
            "required": ["tenant_id"],
            "properties": {"tenant_id": {"type": "string"}},
        },
    ),
]

class ToolRouter:
    def __init__(self, service: RAGService) -> None:
        self.service = service

    def tools_list(self) -> ToolsListResponse:
        return ToolsListResponse(tools=TOOLS)

    def tools_call(self, name: str, arguments: Dict[str, Any]) -> Any:
        try:
            if name == "rag.ingest":
                return self.service.ingest(
                    tenant_id=arguments.get("tenant_id"),
                    document_id=arguments.get("document_id"),
                    text=arguments.get("text"),
                    metadata=arguments.get("metadata"),
                ).model_dump()
            if name == "rag.query":
                return self.service.query(
                    tenant_id=arguments.get("tenant_id"),
                    query=arguments.get("query"),
                    top_k=arguments.get("top_k", 5),
                    filters=arguments.get("filters"),
                    debug=bool(arguments.get("debug", False)),
                ).model_dump()
            if name == "rag.status":
                return self.service.status(tenant_id=arguments.get("tenant_id")).model_dump()
            raise RAGError("BAD_REQUEST", f"Unknown tool: {name}")
        except RAGError:
            raise
        except Exception as e:
            raise RAGError("INTERNAL", str(e)) from e
