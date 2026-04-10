#!/bin/bash
# Build the combined Triton image with TensorRT-LLM + TensorRT backends
#
# Usage:
#   ./scripts/build_combined_image.sh [version]
#   ./scripts/build_combined_image.sh          # Uses 25.05
#   ./scripts/build_combined_image.sh 25.03    # Specific version

set -euo pipefail

TRITON_VERSION="${1:-25.05}"
IMAGE_NAME="triton-combined:${TRITON_VERSION}"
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

log_info "Building Combined Triton Image"
log_info "==============================="
log_info "Triton Version: ${TRITON_VERSION}"
log_info "Image Name: ${IMAGE_NAME}"
log_info ""

# Pull base images first (for better progress visibility)
log_info "Pulling base images (this may take a while on first run)..."
docker pull "nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-trtllm-python-py3" || {
    log_error "Failed to pull TRT-LLM image"
    exit 1
}

docker pull "nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-py3" || {
    log_error "Failed to pull standard Triton image"
    exit 1
}

# Build combined image
log_info "Building combined image..."
docker build \
    -f "${PROJECT_DIR}/docker/Dockerfile.combined" \
    --build-arg TRITON_VERSION="${TRITON_VERSION}" \
    -t "${IMAGE_NAME}" \
    "${PROJECT_DIR}"

if [ $? -eq 0 ]; then
    log_info ""
    log_info "Build successful!"
    log_info "Image: ${IMAGE_NAME}"
    log_info ""
    log_info "To use this image, run:"
    log_info "  ./scripts/start_triton_combined.sh"
    log_info ""
    log_info "Or set TRITON_IMAGE environment variable:"
    log_info "  TRITON_IMAGE=${IMAGE_NAME} ./scripts/start_triton_trtllm.sh"
else
    log_error "Build failed!"
    exit 1
fi
