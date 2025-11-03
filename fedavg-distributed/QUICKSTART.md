# Federated Learning System - Quick Start

## Directory Structure

```
fedavg-distributed/
├── common/          # Shared types and utilities
├── server/          # Parameter server
├── client/          # Federated clients (to be implemented)
└── scripts/         # Helper scripts
```

## Quick Start Scripts

### 1. Run the Server

```bash
./run_server.sh
```

This will:
- Build the project in release mode
- Start the server on port 3000
- Load the MNIST test dataset

### 2. Test the Server (in another terminal)

```bash
./test_server.sh
```

This will:
- Check if server is running
- Register 2 clients
- Initialize a model
- Start training
- Verify the server is working

### 3. Clean Build

```bash
./clean_build.sh
```

Use this if you want to rebuild everything from scratch.

## Manual Commands

### Build
```bash
cd ~/Desktop/operating\ system/fedavg-distributed
cargo build --release
```

### Run Server
```bash
cd server
cargo run --release
```

### Test with curl
```bash
# Health check
curl http://localhost:3000/health

# Register client
curl -X POST http://localhost:3000/register \
  -H "Content-Type: application/json" \
  -d '{"client_id":"client1","model_name":"mnist"}'

# Initialize model
curl -X POST http://localhost:3000/init \
  -H "Content-Type: application/json" \
  -d '{"model_name":"mnist"}'
```

## Next Steps

After the server is working:
1. Implement the client
2. Test federated training with 2 clients
3. Verify accuracy matches the baseline (~78%)

## Troubleshooting

### Port already in use
If you see "Address already in use":
```bash
# Find process using port 3000
lsof -i :3000

# Kill it
kill -9 <PID>
```

### Build errors
- Make sure you have Rust installed: `rustc --version`
- Try clean build: `./clean_build.sh`
- Check that all files are created correctly

### Server not responding
- Check if server is running: `curl http://localhost:3000/health`
- Check server logs for errors
- Make sure no firewall is blocking port 3000
