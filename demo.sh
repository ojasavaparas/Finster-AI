#!/bin/bash
# =============================================================================
# RAG Tool Server Demo
# =============================================================================
# Run this after implementing the code to see your endpoints in action!
#
# Usage:
#   ./demo.sh          # Run full demo
#   ./demo.sh quick    # Quick test (just ingest + query)
# =============================================================================

set -e

BASE_URL="http://localhost:8000"
BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo ""
echo -e "${BLUE}╔═══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║           🚀 RAG Tool Server Demo                             ║${NC}"
echo -e "${BLUE}╚═══════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Check if server is running
if ! curl -s "$BASE_URL/healthz" > /dev/null 2>&1; then
    echo -e "${RED}❌ Server not running!${NC}"
    echo ""
    echo "Start it first with:"
    echo -e "${YELLOW}  uvicorn rag_tool_server.http_app:app --port 8000${NC}"
    echo ""
    echo "Then run this demo again."
    exit 1
fi

echo -e "${GREEN}✓ Server is running${NC}"
echo ""

# =============================================================================
# 1. Health Check
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}1. Health Check${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "GET /healthz"
curl -s "$BASE_URL/healthz" | python3 -m json.tool
echo ""

# =============================================================================
# 2. List Tools
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}2. List Available Tools${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "POST /v1/tools/list"
curl -s -X POST "$BASE_URL/v1/tools/list" | python3 -m json.tool
echo ""

# =============================================================================
# 3. Ingest Documents
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}3. Ingest Documents${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

echo -e "${GREEN}Ingesting: Refund Policy document...${NC}"
curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.ingest",
    "arguments": {
      "tenant_id": "acme-corp",
      "document_id": "refund-policy",
      "text": "Our refund policy allows customers to return products within 30 days of purchase. To request a refund, contact our support team with your order number. Refunds are processed within 5-7 business days. Items must be in original condition with tags attached. Digital products are non-refundable after download. Gift cards cannot be refunded but can be transferred.",
      "metadata": {"tags": ["billing", "support"], "source": "knowledge-base"}
    }
  }' | python3 -m json.tool
echo ""

echo -e "${GREEN}Ingesting: Shipping Info document...${NC}"
curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.ingest",
    "arguments": {
      "tenant_id": "acme-corp",
      "document_id": "shipping-info",
      "text": "We offer free shipping on orders over $50. Standard shipping takes 5-7 business days. Express shipping is available for an additional $15 and arrives in 2-3 business days. We ship to all 50 US states and internationally to over 100 countries. Tracking information is emailed once your order ships.",
      "metadata": {"tags": ["shipping", "orders"], "source": "knowledge-base"}
    }
  }' | python3 -m json.tool
echo ""

echo -e "${GREEN}Ingesting: Technical Docs for different tenant...${NC}"
curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.ingest",
    "arguments": {
      "tenant_id": "other-company",
      "document_id": "secret-docs",
      "text": "This is confidential information for other-company only. Top secret project details and internal roadmap.",
      "metadata": {"tags": ["internal"], "source": "confidential"}
    }
  }' | python3 -m json.tool
echo ""

# =============================================================================
# 4. Check Status
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}4. Check Status (Document/Chunk Counts)${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

echo "Status for acme-corp:"
curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.status",
    "arguments": {"tenant_id": "acme-corp"}
  }' | python3 -m json.tool
echo ""

# =============================================================================
# 5. Query - Basic
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}5. Query: How do I get a refund?${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.query",
    "arguments": {
      "tenant_id": "acme-corp",
      "query": "How do I get a refund?",
      "top_k": 3,
      "debug": true
    }
  }' | python3 -m json.tool
echo ""

if [ "$1" == "quick" ]; then
    echo -e "${GREEN}✓ Quick demo complete!${NC}"
    exit 0
fi

# =============================================================================
# 6. Query with Tag Filter
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}6. Query with Tag Filter (billing only)${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.query",
    "arguments": {
      "tenant_id": "acme-corp",
      "query": "What are the policies?",
      "top_k": 3,
      "filters": {"tags_any": ["billing"]},
      "debug": true
    }
  }' | python3 -m json.tool
echo ""

# =============================================================================
# 7. Tenant Isolation Test
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}7. Tenant Isolation (acme-corp cannot see other-company docs)${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

echo "Querying 'secret project' as acme-corp (should NOT find other-company's docs):"
curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.query",
    "arguments": {
      "tenant_id": "acme-corp",
      "query": "secret project confidential",
      "top_k": 3
    }
  }' | python3 -m json.tool
echo ""

# =============================================================================
# 8. Cache Hit Test
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}8. Cache Hit Test (same query twice)${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

echo "First query (cache_hit should be false):"
curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.query",
    "arguments": {
      "tenant_id": "acme-corp",
      "query": "shipping time",
      "top_k": 2,
      "debug": true
    }
  }' | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'cache_hit: {d.get(\"content\",{}).get(\"debug\",{}).get(\"cache_hit\")}')"

echo ""
echo "Second query (cache_hit should be true):"
curl -s -X POST "$BASE_URL/v1/tools/call" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "rag.query",
    "arguments": {
      "tenant_id": "acme-corp",
      "query": "shipping time",
      "top_k": 2,
      "debug": true
    }
  }' | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'cache_hit: {d.get(\"content\",{}).get(\"debug\",{}).get(\"cache_hit\")}')"
echo ""

# =============================================================================
# Done!
# =============================================================================
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}✅ Demo Complete!${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "Your RAG system is working! You can now:"
echo "  • Add more documents with rag.ingest"
echo "  • Query with different filters"
echo "  • Test rate limiting (make >10 queries in 60s)"
echo ""

