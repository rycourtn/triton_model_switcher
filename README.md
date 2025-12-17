# Hyper-Swap Local Inference Station

A high-performance local AI inference system designed for Linux workstations with NVIDIA RTX 5090 GPUs. Enables rapid model swapping and efficient resource utilization through intelligent scheduling, memory management, and containerized deployment using Triton Inference Server with vLLM backend.

## Features

- Sub-second model swapping via RAM caching (vmtouch) + PCIe 5.0 bandwidth
- Intelligent convoy-style request scheduling
- FastAPI-based request routing with authentication
- Triton Inference Server with vLLM backend
- Real-time observability and monitoring

## Requirements

### System Dependencies
- Linux (Ubuntu 22.04+ recommended)
- NVIDIA RTX 5090 GPU with CUDA support
- Docker with NVIDIA Container Runtime
- vmtouch for memory management
- huggingface-cli for model downloads

### Python Dependencies
Managed via `uv`. See `pyproject.toml` for details.

## Setup

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Run tests
uv run pytest
```

## Project Structure

```
├── scripts/          # Shell scripts (download, warmup, triton startup)
├── config/           # Configuration files
├── src/
│   └── hyper_swap_station/  # Main Python package
├── tests/            # Test suite
└── pyproject.toml    # Project configuration
```
