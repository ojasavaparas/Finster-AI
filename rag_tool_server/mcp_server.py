"""
MCP (Model Context Protocol) Transport Layer for the RAG Tool Server
=====================================================================

This module provides a JSON-RPC over stdin/stdout interface for the RAG system.
This is an alternative to the HTTP transport (http_app.py) and follows the
MCP-like protocol pattern used by AI assistants and tool-calling systems.

WHAT IS MCP?
------------

MCP (Model Context Protocol) is a protocol for AI assistants to communicate
with external tools. Instead of HTTP requests, it uses:

    - stdin  : Receives JSON-RPC requests (one per line)
    - stdout : Sends JSON-RPC responses (one per line)

This allows the RAG server to run as a subprocess of an AI assistant,
communicating through pipes rather than network sockets.


ARCHITECTURE OVERVIEW
---------------------

    ┌─────────────────────────────────────────────────────────────────┐
    │                     AI ASSISTANT / CLIENT                       │
    │                                                                 │
    │   Spawns subprocess and communicates via pipes:                 │
    │   - Writes JSON-RPC requests to stdin                           │
    │   - Reads JSON-RPC responses from stdout                        │
    └──────────────────────────┬──────────────────────────────────────┘
                               │ stdin/stdout pipes
                               ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                  MCP SERVER (this file)                         │
    │                                                                 │
    │   Reads lines from stdin → Parses JSON-RPC → Routes to tool     │
    │   Gets result → Formats JSON-RPC response → Writes to stdout    │
    │                                                                 │
    │   Supported methods:                                            │
    │     - tools/list : List available tools                         │
    │     - tools/call : Execute a tool                               │
    └──────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                        ToolRouter                               │
    │  (same as HTTP transport - routes to RAGService methods)        │
    └──────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                        RAGService                               │
    │  Core business logic for ingest, query, and status              │
    │  (see rag_core.py - THIS IS WHERE YOU IMPLEMENT THE TODOs)      │
    └─────────────────────────────────────────────────────────────────┘


JSON-RPC PROTOCOL
-----------------

This server implements a subset of JSON-RPC 2.0. Each message is a single
line of JSON (newline-delimited).

REQUEST FORMAT:
    {
        "jsonrpc": "2.0",
        "id": <unique-request-id>,
        "method": "<method-name>",
        "params": { ... }
    }

RESPONSE FORMAT (success):
    {
        "jsonrpc": "2.0",
        "id": <same-id-from-request>,
        "result": { ... }
    }

RESPONSE FORMAT (error):
    {
        "jsonrpc": "2.0",
        "id": <same-id-from-request>,
        "error": {
            "code": "<ERROR_CODE>",
            "message": "<description>"
        }
    }


SUPPORTED METHODS
-----------------

1. tools/list
   - Purpose: Discover available tools and their schemas
   - Params: (none)
   - Returns: {"tools": [{"name": "rag.ingest", ...}, ...]}

   Example:
       → {"jsonrpc":"2.0","id":1,"method":"tools/list"}
       ← {"jsonrpc":"2.0","id":1,"result":{"tools":[...]}}


2. tools/call
   - Purpose: Execute a tool with arguments
   - Params:
       - name: Tool name ("rag.ingest", "rag.query", or "rag.status")
       - arguments: Dict of arguments for the tool
   - Returns: {"content": <tool-specific-response>}

   Example (ingest):
       → {"jsonrpc":"2.0","id":2,"method":"tools/call","params":{
             "name":"rag.ingest",
             "arguments":{"tenant_id":"t1","document_id":"doc-1","text":"Hello world"}
          }}
       ← {"jsonrpc":"2.0","id":2,"result":{"content":{"status":"indexed","chunks_indexed":1}}}

   Example (query):
       → {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
             "name":"rag.query",
             "arguments":{"tenant_id":"t1","query":"What is hello?","top_k":3,"debug":true}
          }}
       ← {"jsonrpc":"2.0","id":3,"result":{"content":{"answer":"...","citations":[...],"debug":{"cache_hit":false}}}}


ERROR HANDLING
--------------

Error codes returned in the error response:

    - BAD_REQUEST   : Unknown method or invalid/missing arguments
    - RATE_LIMITED  : Tenant exceeded 10 queries per 60 seconds
    - INTERNAL      : Unexpected server error

Example error response:
    {"jsonrpc":"2.0","id":5,"error":{"code":"RATE_LIMITED","message":"Too many requests"}}


RUNNING THE MCP SERVER
----------------------

    python -m rag_tool_server.mcp_server

Then type JSON-RPC requests (one per line) and press Enter:

    {"jsonrpc":"2.0","id":1,"method":"tools/list"}
    <press Enter>
    → Server outputs: {"jsonrpc":"2.0","id":1,"result":{"tools":[...]}}

To exit, press Ctrl+D (EOF) or Ctrl+C.


TESTING THE MCP SERVER
----------------------

The test suite (test_mcp_protocol.py) spawns this as a subprocess:

    import subprocess
    proc = subprocess.Popen(
        ["python", "-m", "rag_tool_server.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE
    )
    # Write request to stdin
    proc.stdin.write(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\\n')
    proc.stdin.flush()
    # Read response from stdout
    response = proc.stdout.readline()


COMPARISON: HTTP vs MCP
-----------------------

    ┌─────────────────┬────────────────────────────────────────────────┐
    │    Feature      │     HTTP (http_app.py)    │ MCP (this file)    │
    ├─────────────────┼────────────────────────────────────────────────┤
    │ Transport       │ HTTP over TCP             │ JSON-RPC over pipes│
    │ Communication   │ Request/Response          │ Line-delimited JSON│
    │ Use case        │ Web services, APIs        │ AI subprocess tools│
    │ Health check    │ GET /healthz              │ (not needed)       │
    │ List tools      │ POST /v1/tools/list       │ method: tools/list │
    │ Call tool       │ POST /v1/tools/call       │ method: tools/call │
    │ Error format    │ {"error": {...}}          │ Same structure     │
    └─────────────────┴────────────────────────────────────────────────┘

Both transports share the same underlying ToolRouter and RAGService,
so implementing the TODOs in rag_core.py, cache.py, and ratelimit.py
makes both transports work!
"""

from __future__ import annotations

# =============================================================================
# IMPORTS
# =============================================================================

# Standard library
import json  # For parsing/serializing JSON-RPC messages
import sys   # For stdin/stdout access

# -----------------------------------------------------------------------------
# Internal modules - these are the components you'll be working with
# -----------------------------------------------------------------------------

# LRUCache: Caches query results to avoid redundant computation
# ⚠️  YOU NEED TO IMPLEMENT THIS in cache.py
from .cache import LRUCache

# FakeEmbedder & FakeGenerator: Deterministic AI stubs (no API keys needed!)
# - FakeEmbedder: Converts text → 64-dim vector using hash-based approach
# - FakeGenerator: Creates answers from context (throws TimeoutError if context > 1200 chars)
from .fake_ai import FakeEmbedder, FakeGenerator

# FixedWindowRateLimiter: Limits queries to 10 per 60 seconds per tenant
# ⚠️  YOU NEED TO IMPLEMENT THIS in ratelimit.py
from .ratelimit import FixedWindowRateLimiter

# RAGService: The core business logic for ingest and query operations
# RAGError: Custom exception for controlled error responses
# ⚠️  YOU NEED TO IMPLEMENT THE METHODS in rag_core.py
from .rag_core import RAGService, RAGError

# InMemoryStore: Simple dict-based storage for documents and chunks
# ✅ This is already implemented for you
from .storage import InMemoryStore

# ToolRouter: Maps tool names to RAGService methods
# ✅ This is already implemented for you
from .tool_router import ToolRouter


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main() -> int:
    """
    Main entry point for the MCP server.

    This function:
    1. Sets up all the service dependencies (same as http_app.py)
    2. Enters a read loop on stdin
    3. Parses each line as a JSON-RPC request
    4. Routes the request to the appropriate handler
    5. Writes the JSON-RPC response to stdout
    6. Continues until EOF (stdin closes)

    Returns:
        int: Exit code (0 for success)

    The server is stateful - documents ingested in one request are available
    for querying in subsequent requests (within the same session).

    Note: Unlike http_app.py, this doesn't accept a now_fn parameter for
    clock injection. The rate limiter uses the real system clock.
    """

    # -------------------------------------------------------------------------
    # DEPENDENCY SETUP
    # -------------------------------------------------------------------------
    # These are identical to http_app.py - both transports share the same
    # underlying service architecture.

    # InMemoryStore: Holds all documents and chunks in memory
    store = InMemoryStore()

    # RAGService: Coordinates all components for ingest/query operations
    # ⚠️  You'll implement the ingest() and query() methods in rag_core.py
    service = RAGService(
        store=store,
        embedder=FakeEmbedder(),       # Deterministic text → vector
        generator=FakeGenerator(),      # Deterministic answer generation
        cache=LRUCache(capacity=128),   # ⚠️  YOU IMPLEMENT in cache.py
        rate_limiter=FixedWindowRateLimiter(limit=10, window_seconds=60),  # ⚠️  YOU IMPLEMENT in ratelimit.py
    )

    # ToolRouter: Maps tool names to service methods
    router = ToolRouter(service)

    # -------------------------------------------------------------------------
    # MAIN READ LOOP
    # -------------------------------------------------------------------------
    # Process JSON-RPC requests from stdin, one line at a time.
    # Each line should be a complete JSON object.

    for line in sys.stdin:
        # Skip empty lines (e.g., extra newlines)
        line = line.strip()
        if not line:
            continue

        # Initialize output variable for error handling
        out: dict

        try:
            # -----------------------------------------------------------------
            # PARSE THE JSON-RPC REQUEST
            # -----------------------------------------------------------------
            # Expected format:
            # {
            #     "jsonrpc": "2.0",
            #     "id": <request-id>,
            #     "method": "<method-name>",
            #     "params": { ... }  (optional)
            # }
            msg = json.loads(line)

            # Extract the request ID - we need to echo this back in the response
            # so the client can match responses to requests
            mid = msg.get("id")

            # Extract the method name to determine what action to take
            method = msg.get("method")

            # -----------------------------------------------------------------
            # ROUTE TO THE APPROPRIATE HANDLER
            # -----------------------------------------------------------------

            if method == "tools/list":
                # -------------------------------------------------------------
                # METHOD: tools/list
                # -------------------------------------------------------------
                # Returns a list of all available tools with their schemas.
                # No parameters required.
                #
                # Response:
                # {
                #     "jsonrpc": "2.0",
                #     "id": <id>,
                #     "result": {
                #         "tools": [
                #             {"name": "rag.ingest", "description": "...", "input_schema": {...}},
                #             {"name": "rag.query", "description": "...", "input_schema": {...}},
                #             {"name": "rag.status", "description": "...", "input_schema": {...}}
                #         ]
                #     }
                # }
                out = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": router.tools_list().model_dump()
                }

            elif method == "tools/call":
                # -------------------------------------------------------------
                # METHOD: tools/call
                # -------------------------------------------------------------
                # Executes a tool with the provided arguments.
                #
                # Expected params:
                # {
                #     "name": "<tool-name>",      // e.g., "rag.ingest"
                #     "arguments": { ... }         // tool-specific arguments
                # }
                #
                # Response (success):
                # {
                #     "jsonrpc": "2.0",
                #     "id": <id>,
                #     "result": {
                #         "content": <tool-response>
                #     }
                # }
                params = msg.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}

                # Call the tool through the router
                content = router.tools_call(name, args)

                out = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {"content": content}
                }

            else:
                # -------------------------------------------------------------
                # UNKNOWN METHOD
                # -------------------------------------------------------------
                # Return an error for unrecognized methods
                out = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "error": {
                        "code": "BAD_REQUEST",
                        "message": f"Unknown method: {method}"
                    }
                }

        except RAGError as e:
            # -----------------------------------------------------------------
            # CONTROLLED ERROR (from RAGService)
            # -----------------------------------------------------------------
            # RAGError is raised for expected error conditions:
            # - BAD_REQUEST: Invalid or missing arguments
            # - RATE_LIMITED: Too many queries from this tenant
            #
            # We convert it to a JSON-RPC error response.
            out = {
                "jsonrpc": "2.0",
                "id": msg.get("id") if 'msg' in locals() else None,
                "error": {
                    "code": e.code,
                    "message": e.message
                }
            }

        except Exception as e:
            # -----------------------------------------------------------------
            # UNEXPECTED ERROR
            # -----------------------------------------------------------------
            # For any other exceptions (JSON parse errors, bugs, etc.),
            # return an INTERNAL error. In production, you'd log the full
            # traceback for debugging.
            out = {
                "jsonrpc": "2.0",
                "id": msg.get("id") if 'msg' in locals() else None,
                "error": {
                    "code": "INTERNAL",
                    "message": str(e)
                }
            }

        # ---------------------------------------------------------------------
        # SEND THE RESPONSE
        # ---------------------------------------------------------------------
        # Write the JSON response to stdout, followed by a newline.
        # The newline is important - it marks the end of this response
        # and allows the client to read line-by-line.
        sys.stdout.write(json.dumps(out) + "\n")

        # Flush immediately to ensure the client receives the response
        # without waiting for a buffer to fill up.
        sys.stdout.flush()

    # Exit successfully when stdin closes (EOF)
    return 0


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Run the main function and exit with its return code.
    # Usage: python -m rag_tool_server.mcp_server
    #
    # The raise SystemExit pattern ensures the exit code is properly
    # propagated to the shell/parent process.
    raise SystemExit(main())
