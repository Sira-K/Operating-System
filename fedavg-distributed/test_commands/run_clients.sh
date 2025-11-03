#!/bin/bash

# Script to run two federated learning clients
# Make sure the server is running first!

cd ~/Desktop/operating\ system/fedavg-distributed

echo "================================"
echo "Starting Federated Learning Clients"
echo "================================"
echo ""

# Check if server is running
if ! curl -s http://localhost:3000/health > /dev/null; then
    echo "❌ Server is not running!"
    echo "Start the server first with: ./run_server.sh"
    exit 1
fi

echo "✅ Server is running"
echo ""

# Build clients
echo "Building clients..."
cargo build --release -p client
echo ""

# Run client 1 in background
echo "Starting Client 1 (first half of data)..."
cd client
cargo run --release -- --client-id client1 --data-split 0 &
CLIENT1_PID=$!
echo "Client 1 started (PID: $CLIENT1_PID)"
cd ..

sleep 2

# Run client 2 in background  
echo "Starting Client 2 (second half of data)..."
cd client
cargo run --release -- --client-id client2 --data-split 1 &
CLIENT2_PID=$!
echo "Client 2 started (PID: $CLIENT2_PID)"
cd ..

echo ""
echo "================================"
echo "✅ Both clients are running!"
echo "================================"
echo ""
echo "Client 1 PID: $CLIENT1_PID"
echo "Client 2 PID: $CLIENT2_PID"
echo ""
echo "Now trigger training from server:"
echo "  curl -X POST http://localhost:3000/train \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model_name\":\"mnist\",\"rounds\":5}'"
echo ""
echo "To stop clients:"
echo "  kill $CLIENT1_PID $CLIENT2_PID"
echo ""

# Wait for both clients
wait $CLIENT1_PID $CLIENT2_PID
