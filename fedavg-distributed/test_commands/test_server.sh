#!/bin/bash

# Script to test the federated learning server
# Make sure the server is running before executing this!

BASE_URL="http://localhost:3000"

echo "================================"
echo "Testing Federated Learning Server"
echo "================================"
echo ""

# Check if server is running
echo "1. Health Check..."
if curl -s $BASE_URL/health > /dev/null; then
    echo "   ✅ Server is running"
else
    echo "   ❌ Server is not responding. Start the server first!"
    exit 1
fi
echo ""

# Register clients
echo "2. Registering Client 1..."
curl -s -X POST $BASE_URL/register \
  -H "Content-Type: application/json" \
  -d '{"client_id":"client1","model_name":"mnist"}' | python3 -m json.tool
echo ""

echo "3. Registering Client 2..."
curl -s -X POST $BASE_URL/register \
  -H "Content-Type: application/json" \
  -d '{"client_id":"client2","model_name":"mnist"}' | python3 -m json.tool
echo ""

# Initialize model
echo "4. Initializing Model..."
curl -s -X POST $BASE_URL/init \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist"}' | python3 -m json.tool
echo ""

# Get model status
echo "5. Getting Model Status (should be Ready)..."
curl -s -X POST $BASE_URL/get \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist"}' | python3 -c "import sys, json; data=json.load(sys.stdin); print(f'Status: {data[\"status\"]}, Round: {data[\"round\"]}')"
echo ""

# Start training
echo "6. Starting Training (1 round)..."
curl -s -X POST $BASE_URL/train \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist","rounds":1}' | python3 -m json.tool
echo ""

# Get training status
echo "7. Getting Model Status (should be Training, round 0)..."
curl -s -X POST $BASE_URL/get \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist"}' | python3 -c "import sys, json; data=json.load(sys.stdin); print(f'Status: {data[\"status\"]}, Round: {data[\"round\"]}')"
echo ""

echo "================================"
echo "✅ Server tests complete!"
echo "================================"
echo ""
echo "The server is ready and waiting for clients to:"
echo "  1. Fetch the global model (POST /get)"
echo "  2. Train locally on their data"
echo "  3. Submit updates (POST /update)"
echo ""
