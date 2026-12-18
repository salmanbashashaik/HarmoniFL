#!/usr/bin/env bash
# Realistic-deployment demo on one machine: every hospital is its own process on its own port,
# and the coordinator trains over HTTP with secure aggregation. Synthetic data only.
#   bash scripts/network_demo.sh [OUT_DIR] [EPSILON]
set -euo pipefail
OUT="${1:-runs/network_demo}"
EPS="${2:-3}"
TOKEN="demo-$(date +%s)"
mkdir -p "$OUT"
[ -f "$OUT/network/registry.json" ] || harmonifl build-synthetic --out "$OUT" --small
[ -d "$OUT/network/policies" ] || harmonifl policy init --network "$OUT/network"

IDS=$(python -c "import json,sys; print(' '.join(str(d['hospital_id']) for d in json.load(open('$OUT/network/registry.json'))))")
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
echo "[" > "$OUT/nodes.json"
PORT=9101; FIRST=1
for H in $IDS; do
  harmonifl node serve --network "$OUT/network" --hospital "$H" --port "$PORT" --token "$TOKEN" \
    > "$OUT/node_$H.log" 2>&1 &
  PIDS+=($!)
  [ $FIRST -eq 1 ] || echo "," >> "$OUT/nodes.json"
  echo "{\"url\": \"http://127.0.0.1:$PORT\", \"token\": \"$TOKEN\"}" >> "$OUT/nodes.json"
  FIRST=0; PORT=$((PORT + 1))
done
echo "]" >> "$OUT/nodes.json"

for P in $(seq 9101 $((PORT - 1))); do  # wait until every node answers
  for _ in $(seq 1 120); do
    curl -sf -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$P/v1/info" > /dev/null && break
    sleep 1
  done
done
echo "$((PORT - 9101)) hospital nodes up; coordinating..."
harmonifl coordinate --nodes "$OUT/nodes.json" --out "$OUT/run" --epsilon "$EPS"
echo "Each hospital's own ledger: $OUT/network/*.ledger.jsonl"
