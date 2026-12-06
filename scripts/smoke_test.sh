#!/usr/bin/env bash
# Query every endpoint of a running Cora server.  Usage: bash scripts/smoke_test.sh [base_url]
set -u
BASE=${1:-http://localhost:8000}
j() { python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin), indent=1)[:${2:-600}])"; }
echo "== GET /health";            curl -s "$BASE/health" | j
echo "== GET /orders/W7017301";   curl -s "$BASE/orders/W7017301" | j 300
echo "== GET /users/mei_martin_4260"; curl -s "$BASE/users/mei_martin_4260" | j 300
echo "== GET /policy";            curl -s "$BASE/policy" | j 400
echo "== POST /policy/check (cancel a shipped order -> blocked by R5)"
curl -s -X POST "$BASE/policy/check" -H "Content-Type: application/json" \
  -d '{"tool":"cancel_pending_order","arguments":{"order_id":"#W3288665","reason":"no longer needed"},"verified_user_id":"mei_martin_4260","last_customer_message":"yes"}' | j
echo "== POST /chat (needs the model; first reply can take a minute on CPU)"
OUT=$(curl -s -X POST "$BASE/chat" -H "Content-Type: application/json" \
  -d '{"message":"Hi, I want to cancel order #W7017301. My email is mei.martin4637@example.com"}')
echo "$OUT" | j 800
SID=$(echo "$OUT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('session_id',''))" 2>/dev/null)
if [ -n "$SID" ]; then echo "== GET /audit/$SID"; curl -s "$BASE/audit/$SID" | j 800; fi
