# Distributed Memory Grid for Real-Time LLM Inference

**Intern Name:** Anagha Shree GK  
**Intern ID:** INT2026-009655  

## Overview
A distributed LLM inference engine built with Python, PyTorch (`torch.distributed`), gRPC, `asyncio`, and FastAPI/WebSockets that shards model weights across worker nodes using tensor parallelism and continuous batching.

## Folder Structure
- `protos/` – gRPC service definitions for master-worker communication
- `master/` – Coordinator node, continuous batching scheduler, and KV-cache manager
- `worker/` – Tensor-parallel worker nodes and `safetensors` memory-mapped loader
- `gateway/` – FastAPI + WebSocket client streaming API
## Live Demo & Deployment Verification
- **Server Startup:** python -m uvicorn gateway.api:app --host 127.0.0.1 --port 8000
- **Benchmark Verification:** python benchmark.py
