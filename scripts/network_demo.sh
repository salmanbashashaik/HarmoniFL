#!/usr/bin/env bash
# Realistic-deployment demo on one machine: every hospital is its own process on its own port,
# and the coordinator trains over HTTPS (mutual TLS) with secure aggregation. Synthetic data only.
#   bash scripts/network_demo.sh [OUT_DIR] [EPSILON]
set -euo pipefail
OUT="${1:-runs/network_demo}"
EPS="${2:-3}"
TOKEN="demo-$(date +%s)"
mkdir -p "$OUT"
[ -f "$OUT/network/registry.json" ] || harmonifl build-synthetic --out "$OUT" --small
[ -d "$OUT/network/policies" ] || harmonifl policy init --network "$OUT/network"
[ -f "$OUT/pki/ca.pem" ] || harmonifl pki init --network "$OUT/network" --out "$OUT/pki"
PKI="$OUT/pki"

IDS=$(python -c "import json,sys; print(' '.join(str(d['hospital_id']) for d in json.load(open('$OUT/network/registry.json'))))")
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
echo "[" > "$OUT/nodes.json"
PORT=9101; FIRST=1
for H in $IDS; do
  harmonifl node serve --network "$OUT/network" --hospital "$H" --port "$PORT" --token "$TOKEN" \
    --tls-cert "$PKI/hospital-$H.pem" --tls-key "$PKI/hospital-$H.key" --tls-ca "$PKI/ca.pem" \
    > "$OUT/node_$H.log" 2>&1 &
  PIDS+=($!)
  [ $FIRST -eq 1 ] || echo "," >> "$OUT/nodes.json"
  echo "{\"url\": \"https://127.0.0.1:$PORT\", \"token\": \"$TOKEN\", \"ca\": \"pki/ca.pem\"," \
       "\"cert\": \"pki/coordinator.pem\", \"key\": \"pki/coordinator.key\"}" >> "$OUT/nodes.json"
  FIRST=0; PORT=$((PORT + 1))
done
echo "]" >> "$OUT/nodes.json"

for P in $(seq 9101 $((PORT - 1))); do  # wait until every node answers
  for _ in $(seq 1 120); do
    curl -sf --cacert "$PKI/ca.pem" --cert "$PKI/coordinator.pem" --key "$PKI/coordinator.key" \
      -H "Authorization: Bearer $TOKEN" "https://127.0.0.1:$P/v1/info" > /dev/null && break
    sleep 1
  done
done
echo "$((PORT - 9101)) hospital nodes up (mutual TLS); coordinating..."
harmonifl coordinate --nodes "$OUT/nodes.json" --out "$OUT/run" --epsilon "$EPS"
echo "Each hospital's own ledger: $OUT/network/h*/omop.ledger.jsonl"
