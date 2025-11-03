#!/bin/bash

# Script to build and run the federated learning server

cd ~/Desktop/operating\ system/fedavg-distributed

echo "================================"
echo "Building Federated Learning Server"
echo "================================"
echo ""

# Build everything from the root
cargo build --release

if [ $? -eq 0 ]; then
    echo ""
    echo "Build successful!"
    echo ""
    echo "================================"
    echo "Starting Server on port 3000"
    echo "================================"
    echo ""

    # Run the server
    cd server
    cargo run --release
else
    echo ""
    echo "Build failed. Please check the errors above."
    exit 1
fi
