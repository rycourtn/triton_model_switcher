#!/bin/bash
# Triton Container Deployment Script with TensorRT-LLM Backend
# Starts Triton Inference Server with TensorRT-LLM for optimized LLM inference
# Use this instead of start_triton.sh after converting models with convert_to_trtllm.py

set -euo pipefail

# Configuration
CONTAINER_NAME="${CONTAINER_NAME:-triton-trtllm}"
# TensorRT-LLM optimized Triton image
TRITON_IMAGE="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:25.01-trtllm-python-py3}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
HTTP_PORT="${HTTP_PORT:-8000}"
GRPC_PORT="${GRPC_PORT:-8001}"
METRICS_PORT="${METRICS_PORT:-8002}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_dependencies() {
    log_info "Checking dependencies..."
    
    if ! command -v docker &> /dev/null; then
        log_error "Docker not found. Please install Docker."
        exit 1
    fi
    log_info "Docker found"
    
    if ! docker info 2>/dev/null | grep -q "Runtimes.*nvidia"; then
        log_warn "NVIDIA Container Runtime may not be configured."
        log_warn "Ensure nvidia-container-toolkit is installed for GPU support."
    else
        log_info "NVIDIA Container Runtime found"
    fi
    
    if [ ! -d "${MODELS_DIR}" ]; then
        log_error "Models directory not found: ${MODELS_DIR}"
        log_error "Run download_models.sh and convert_to_trtllm.py first."
        exit 1
    fi
    
    # Check for TRT-LLM converted models
    local trt_models=$(find "${MODELS_DIR}" -maxdepth 1 -type d -name "*_trt" 2>/dev/null | wc -l)
    if [ "$trt_models" -eq 0 ]; then
        log_warn "No TensorRT-LLM models found (directories ending in _trt)"
        log_warn "Run convert_to_trtllm.py to convert your models first."
        log_warn "Continuing anyway in case models are in a different location..."
    else
        log_info "Found ${trt_models} TensorRT-LLM model(s)"
    fi
}

check_ports() {
    log_info "Checking port availability..."
    
    local ports=("${HTTP_PORT}" "${GRPC_PORT}" "${METRICS_PORT}")
    local port_names=("HTTP" "GRPC" "Metrics")
    
    for i in "${!ports[@]}"; do
        local port="${ports[$i]}"
        local name="${port_names[$i]}"
        
        if ss -tuln 2>/dev/null | grep -q ":${port} " || \
           netstat -tuln 2>/dev/null | grep -q ":${port} "; then
            log_error "Port ${port} (${name}) is already in use."
            exit 1
        fi
    done
    
    log_info "All ports available: HTTP=${HTTP_PORT}, GRPC=${GRPC_PORT}, Metrics=${METRICS_PORT}"
}

stop_existing_container() {
    # Stop both possible container names
    for name in "triton-trtllm" "triton-vllm" "${CONTAINER_NAME}"; do
        if docker ps -q -f name="${name}" 2>/dev/null | grep -q .; then
            log_info "Stopping existing container: ${name}"
            docker stop "${name}" >/dev/null 2>&1 || true
        fi
        if docker ps -aq -f name="${name}" 2>/dev/null | grep -q .; then
            log_info "Removing existing container: ${name}"
            docker rm "${name}" >/dev/null 2>&1 || true
        fi
    done
}

start_triton() {
    log_info "Starting Triton Inference Server with TensorRT-LLM..."
    log_info "Image: ${TRITON_IMAGE}"
    log_info "Container name: ${CONTAINER_NAME}"
    
    # TensorRT-LLM specific Docker configuration:
    # - --gpus all: Enable GPU access
    # - --ipc=host: Required for shared memory
    # - --shm-size=8g: Larger shared memory for TRT-LLM
    # - --ulimit memlock=-1: Unlimited locked memory for GPU operations
    docker run -d \
        --name "${CONTAINER_NAME}" \
        --gpus all \
        --ipc=host \
        --shm-size=8g \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        -p "${HTTP_PORT}:8000" \
        -p "${GRPC_PORT}:8001" \
        -p "${METRICS_PORT}:8002" \
        -v "${MODELS_DIR}:/models:ro" \
        "${TRITON_IMAGE}" \
        tritonserver \
        --model-repository=/models \
        --model-control-mode=explicit \
        --strict-model-config=false \
        --log-verbose=1
    
    local exit_code=$?
    if [ $exit_code -ne 0 ]; then
        log_error "Failed to start Triton container"
        exit 1
    fi
    
    log_info "Container started successfully"
}

wait_for_triton() {
    log_info "Waiting for Triton server to be ready..."
    
    local max_attempts=60
    local attempt=0
    
    while [ $attempt -lt $max_attempts ]; do
        if curl -s "http://localhost:${HTTP_PORT}/v2/health/ready" >/dev/null 2>&1; then
            log_info "Triton server is ready!"
            return 0
        fi
        
        attempt=$((attempt + 1))
        echo -n "."
        sleep 2
    done
    
    echo ""
    log_error "Triton server failed to become ready within timeout"
    log_error "Check container logs: docker logs ${CONTAINER_NAME}"
    return 1
}

show_status() {
    echo ""
    log_info "Triton Inference Server (TensorRT-LLM) Status"
    log_info "=============================================="
    log_info "Container: ${CONTAINER_NAME}"
    log_info "Backend: TensorRT-LLM (optimized)"
    log_info "HTTP API: http://localhost:${HTTP_PORT}"
    log_info "GRPC API: localhost:${GRPC_PORT}"
    log_info "Metrics: http://localhost:${METRICS_PORT}/metrics"
    log_info ""
    log_info "Model Control Mode: explicit"
    log_info "Models Directory: ${MODELS_DIR} -> /models"
    log_info ""
    log_info "TensorRT-LLM models should have '_trt' suffix"
    log_info ""
    log_info "Useful commands:"
    log_info "  View logs: docker logs -f ${CONTAINER_NAME}"
    log_info "  Stop server: docker stop ${CONTAINER_NAME}"
    log_info "  Health check: curl http://localhost:${HTTP_PORT}/v2/health/ready"
    log_info "  List models: curl http://localhost:${HTTP_PORT}/v2/models"
}

main() {
    log_info "Triton TensorRT-LLM Deployment Script"
    log_info "======================================"
    
    check_dependencies
    check_ports
    stop_existing_container
    start_triton
    
    if wait_for_triton; then
        show_status
        exit 0
    else
        exit 1
    fi
}

case "${1:-start}" in
    start)
        main
        ;;
    stop)
        log_info "Stopping Triton container..."
        docker stop "${CONTAINER_NAME}" 2>/dev/null || log_warn "Container not running"
        docker rm "${CONTAINER_NAME}" 2>/dev/null || true
        log_info "Container stopped"
        ;;
    restart)
        $0 stop
        $0 start
        ;;
    status)
        if docker ps -q -f name="${CONTAINER_NAME}" | grep -q .; then
            log_info "Container ${CONTAINER_NAME} is running"
            docker ps -f name="${CONTAINER_NAME}"
        else
            log_warn "Container ${CONTAINER_NAME} is not running"
        fi
        ;;
    logs)
        docker logs -f "${CONTAINER_NAME}"
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|logs}"
        exit 1
        ;;
esac
