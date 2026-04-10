#!/bin/bash
# Run TensorRT conversion inside the TensorRT container
# This script handles the ONNX -> TensorRT engine conversion
#
# Usage:
#   ./scripts/convert_in_trt_container.sh [model_name]
#   ./scripts/convert_in_trt_container.sh                    # Convert all non-LLM models
#   ./scripts/convert_in_trt_container.sh all-MiniLM-L6-v2   # Convert specific model

set -euo pipefail

# Configuration - Use 25.04 to match TensorRT 10.9.x in tritonserver:25.05-py3
TRT_IMAGE="${TRT_IMAGE:-nvcr.io/nvidia/tensorrt:25.04-py3}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Check Docker
if ! command -v docker &> /dev/null; then
    log_error "Docker not found. Please install Docker."
    exit 1
fi

# Check models directory
if [ ! -d "${MODELS_DIR}" ]; then
    log_error "Models directory not found: ${MODELS_DIR}"
    exit 1
fi

log_info "TensorRT Conversion Container"
log_info "=============================="
log_info "Image: ${TRT_IMAGE}"
log_info "Models: ${MODELS_DIR}"
log_info "Project: ${PROJECT_DIR}"

# Build command args
CONVERT_ARGS=""
if [ $# -gt 0 ]; then
    CONVERT_ARGS="--model $1"
    log_info "Converting specific model: $1"
else
    log_info "Converting all non-LLM models"
fi

# Pull image if needed
log_info "Ensuring TensorRT image is available..."
docker pull "${TRT_IMAGE}" 2>/dev/null || true

# Run conversion in container
log_info "Starting conversion container..."
docker run --rm \
    --gpus all \
    --ipc=host \
    -v "${MODELS_DIR}:/models" \
    -v "${PROJECT_DIR}:/workspace" \
    -w /workspace \
    "${TRT_IMAGE}" \
    bash -c "
        # Install Python dependencies for ONNX export
        pip install -q torch transformers onnx onnxruntime onnxscript
        
        # Run conversion script
        python scripts/convert_to_trt.py \
            --models-dir /models \
            --engines-dir /models/trt_engines \
            --triton-dir /models \
            ${CONVERT_ARGS}
    "

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    log_info "Conversion complete!"
    log_info "TRT engines are in: ${MODELS_DIR}/trt_engines"
    log_info "Triton configs are in: ${MODELS_DIR}"
else
    log_error "Conversion failed with exit code: ${EXIT_CODE}"
fi

exit $EXIT_CODE
