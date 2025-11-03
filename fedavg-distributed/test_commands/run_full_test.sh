#!/bin/bash

# Complete end-to-end federated learning test
# This script runs everything: server, clients, and triggers training

cd ~/Desktop/operating\ system/fedavg-distributed

echo "========================================"
echo "Federated Learning - Complete Test"
echo "========================================"
echo ""

# Clean build
echo "1. Building all components..."
cargo build --release
if [ $? -ne 0 ]; then
    echo "❌ Build failed"
    exit 1
fi
echo "✅ Build successful"
echo ""

# Start server in background
echo "2. Starting server..."
cd server
cargo run --release > ../server.log 2>&1 &
SERVER_PID=$!
cd ..
echo "   Server PID: $SERVER_PID"

# Wait for server to start
sleep 5

# Check if server is running
if ! curl -s http://localhost:3000/health > /dev/null; then
    echo "❌ Server failed to start. Check server.log"
    kill $SERVER_PID 2>/dev/null
    exit 1
fi
echo "✅ Server is running"
echo ""

# Start client 1
echo "3. Starting Client 1..."
cd client
cargo run --release -- --client-id client1 --data-split 0 > ../client1.log 2>&1 &
CLIENT1_PID=$!
cd ..
echo "   Client 1 PID: $CLIENT1_PID"
sleep 2

# Start client 2
echo "4. Starting Client 2..."
cd client
cargo run --release -- --client-id client2 --data-split 1 > ../client2.log 2>&1 &
CLIENT2_PID=$!
cd ..
echo "   Client 2 PID: $CLIENT2_PID"
echo "✅ Both clients started"
echo ""

# Wait for clients to register
sleep 3

# Initialize model
echo "5. Initializing model..."
curl -s -X POST http://localhost:3000/init \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist"}' | python3 -m json.tool
echo ""

# Start training
echo "6. Starting federated training (5 rounds)..."
curl -s -X POST http://localhost:3000/train \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist","rounds":5}' | python3 -m json.tool
echo ""

echo "========================================"
echo "Training in progress..."
echo "========================================"
echo ""
echo "Logs are being written to:"
echo "  - server.log"
echo "  - client1.log"  
echo "  - client2.log"
echo ""
echo "Monitor training:"
echo "  tail -f server.log"
echo "  tail -f client1.log"
echo ""

# Wait for training to complete (estimate: 5 rounds * 10 epochs * 2 sec = ~100 seconds)
echo "Waiting for training to complete (~2 minutes)..."
sleep 120

# Test final model
echo ""
echo "7. Testing final global model..."
ACCURACY=$(curl -s -X POST http://localhost:3000/test \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist"}' | python3 -c "import sys, json; print(json.load(sys.stdin)['accuracy'])")

echo "Final Global Model Accuracy: $(python3 -c "print(f'{float('$ACCURACY') * 100:.2f}%')")"
echo ""

# Cleanup
echo "8. Cleaning up..."
kill $CLIENT1_PID $CLIENT2_PID $SERVER_PID 2>/dev/null
echo "✅ All processes stopped"
echo ""

echo "========================================"
echo "Test Complete!"
echo "========================================"
echo ""
echo "Check logs for detailed training information:"
echo "  cat server.log"
echo "  cat client1.log"
echo "  cat client2.log"
