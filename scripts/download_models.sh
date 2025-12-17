#!/bin/bash
# Model Download System for Hyper-Swap Inference Station
# Downloads AI models from Hugging Face Hub with selective file filtering
# Requirements: 1.1, 1.2, 1.3, 1.4

set -euo pipefail

# Configuration
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
MODELS=(
    "meta-llama/Llama-3.1-8B-Instruct"
    "mistralai/Mistral-7B-Instruct-v0.3"
)

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check for huggingface-cli
check_dependencies() {
    if ! command -v huggingface-cli &> /dev/null; then
        log_error "huggingface-cli not found. Install with: pip install huggingface-hub"
        exit 1
    fi
    log_info "huggingface-cli found"
}

# Create organized directory structure
setup_directories() {
    log_info "Setting up directory structure at ${MODELS_DIR}"
    mkdir -p "${MODELS_DIR}"
}

# Download a single model with safetensor filtering
download_model() {
    local model_id="$1"
    local model_name="${model_id##*/}"  # Extract name after /
    local target_dir="${MODELS_DIR}/${model_name}"
    
    log_info "Downloading model: ${model_id}"
    log_info "Target directory: ${target_dir}"
    
    # Create model-specific directory
    mkdir -p "${target_dir}"
    
    # Download model files, excluding large non-essential files (Requirement 1.3)
    # We exclude .bin files (PyTorch format) since we use safetensors
    # We exclude .gguf files (llama.cpp format)
    # We exclude .ot files (ONNX format)
    huggingface-cli download "${model_id}" \
        --exclude "*.bin" \
        --exclude "*.gguf" \
        --exclude "*.ot" \
        --exclude "original/*" \
        --exclude "consolidated*" \
        --local-dir "${target_dir}" \
        --local-dir-use-symlinks False
    
    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        log_info "Successfully downloaded: ${model_id}"
        return 0
    else
        log_error "Failed to download: ${model_id}"
        return 1
    fi
}

# Main execution
# Verify downloaded models using Python integrity checker
verify_models() {
    local script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    local project_dir="$(cd "${script_dir}/.." && pwd)"
    local verify_script="${script_dir}/verify_models.py"
    
    if [ -f "${verify_script}" ]; then
        log_info "Running integrity verification..."
        # Use uv run to ensure we're in the project's virtual environment
        if command -v uv &> /dev/null; then
            (cd "${project_dir}" && uv run python3 "${verify_script}" --models-dir "${MODELS_DIR}")
        else
            python3 "${verify_script}" --models-dir "${MODELS_DIR}"
        fi
        return $?
    else
        log_warn "Verification script not found, skipping integrity check"
        return 0
    fi
}

main() {
    log_info "Starting Model Download System"
    log_info "Models directory: ${MODELS_DIR}"
    
    check_dependencies
    setup_directories
    
    local failed_models=()
    
    for model in "${MODELS[@]}"; do
        if ! download_model "${model}"; then
            failed_models+=("${model}")
        fi
    done
    
    echo ""
    log_info "Download Summary:"
    log_info "=================="
    
    if [ ${#failed_models[@]} -eq 0 ]; then
        log_info "All models downloaded successfully!"
        log_info "Models stored in: ${MODELS_DIR}"
        
        # Run integrity verification (Requirement 1.5)
        if ! verify_models; then
            log_error "Model integrity verification failed!"
            exit 1
        fi
        
        exit 0
    else
        log_error "Failed to download ${#failed_models[@]} model(s):"
        for model in "${failed_models[@]}"; do
            log_error "  - ${model}"
        done
        exit 1
    fi
}

main "$@"
