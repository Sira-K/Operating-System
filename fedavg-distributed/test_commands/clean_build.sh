#!/bin/bash

# Script to clean and rebuild everything

cd ~/Desktop/operating\ system/fedavg-distributed

echo "================================"
echo "Cleaning previous builds..."
echo "================================"
echo ""

cargo clean

echo ""
echo "================================"
echo "Building from scratch..."
echo "================================"
echo ""

cargo build --release

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Clean build successful!"
    echo ""
    echo "Run './run_server.sh' to start the server"
else
    echo ""
    echo "❌ Build failed. Please check the errors above."
    exit 1
fi
