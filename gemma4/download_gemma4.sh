#!/bin/bash
# Download Gemma 4 31B Dense for Hyper-Swap Inference Station
#
# Model: google/gemma-4-31B-it (instruction-tuned, dense transformer)
# Parameters: 31B dense (all active every forward pass)
# Context: 256K tokens, 1024-token sliding window
# License: Apache 2.0
#
# VRAM planning (RTX 5090 32GB):
#   BF16:  ~61 GB  — does not fit
#   Q8:    ~33 GB  — does not fit
#   Q4:    ~19 GB  — fits well, ~13GB left for KV cache + overhead
#
# This script downloads the BF16 safetensors checkpoint.
# Quantization to 4-bit is handled at serving time by vLLM (bitsandbytes NF4).
#
# Prerequisites:
#   1. pip install huggingface-hub
#   2. huggingface-cli login
#   3. Accept the Gemma 4 license at https://huggingface.co/google/gemma-4-31B-it

set -euo pipefail

# Configuration
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
MODEL_ID="google/gemma-4-31B-it"
MODEL_NAME="${MODEL_ID##*/}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

check_dependencies() {
    if ! command -v huggingface-cli &> /dev/null; then
        log_error "huggingface-cli not found. Install with: pip install huggingface-hub"
        exit 1
    fi
    log_info "huggingface-cli found"

    if ! huggingface-cli whoami &> /dev/null; then
        log_error "Not logged in to Hugging Face. Run: huggingface-cli login"
        log_error "You must also accept the Gemma 4 license at:"
        log_error "  https://huggingface.co/google/gemma-4-31B-it"
        exit 1
    fi
    log_info "Hugging Face authentication OK"
}

check_disk_space() {
    local required_gb=65

    mkdir -p "${MODELS_DIR}"

    if command -v df &> /dev/null; then
        local available_gb
        available_gb=$(df -BG "${MODELS_DIR}" 2>/dev/null | tail -1 | awk '{print $4}' | tr -d 'G')
        if [ -n "${available_gb}" ] && [ "${available_gb}" -lt "${required_gb}" ]; then
            log_warn "Low disk space: ${available_gb}GB available, ~${required_gb}GB recommended"
            log_warn "The BF16 checkpoint is ~61GB on disk"
        else
            log_info "Disk space OK (${available_gb}GB available)"
        fi
    fi
}

download_model() {
    local target_dir="${MODELS_DIR}/${MODEL_NAME}"

    log_info "Downloading: ${MODEL_ID}"
    log_info "Target: ${target_dir}"

    mkdir -p "${target_dir}"

    huggingface-cli download "${MODEL_ID}" \
        --exclude "*.bin" \
        --exclude "*.gguf" \
        --exclude "*.ot" \
        --exclude "original/*" \
        --exclude "consolidated*" \
        --local-dir "${target_dir}" \
        --local-dir-use-symlinks False

    if [ $? -eq 0 ]; then
        log_info "Successfully downloaded: ${MODEL_ID}"
    else
        log_error "Failed to download: ${MODEL_ID}"
        exit 1
    fi
}

verify_download() {
    local target_dir="${MODELS_DIR}/${MODEL_NAME}"

    local safetensor_count
    safetensor_count=$(find "${target_dir}" -name "*.safetensors" 2>/dev/null | wc -l)

    if [ "${safetensor_count}" -eq 0 ]; then
        log_error "No safetensors files found in ${target_dir}"
        exit 1
    fi
    log_info "Found ${safetensor_count} safetensors file(s)"

    if [ ! -f "${target_dir}/config.json" ]; then
        log_error "config.json not found — download may be incomplete"
        exit 1
    fi

    if [ ! -f "${target_dir}/tokenizer.json" ] && [ ! -f "${target_dir}/tokenizer_config.json" ]; then
        log_warn "Tokenizer files not found — model may not serve correctly"
    fi

    local total_size
    total_size=$(du -sh "${target_dir}" 2>/dev/null | awk '{print $1}')
    log_info "Total download size: ${total_size}"
    log_info "Download verification passed"
}

print_next_steps() {
    echo ""
    log_info "=========================================="
    log_info "Gemma 4 31B Dense downloaded successfully!"
    log_info "=========================================="
    echo ""
    log_info "Model location: ${MODELS_DIR}/${MODEL_NAME}"
    echo ""
    log_info "Next steps:"
    log_info "  1. Generate Triton config (vLLM backend):"
    log_info "     python scripts/create_configs.py --models-dir ${MODELS_DIR}"
    echo ""
    log_info "  2. To fit in 32GB VRAM, serve with 4-bit quantization."
    log_info "     Add these vLLM parameters to the Triton config:"
    log_info "       quantization: bitsandbytes"
    log_info "       load_format: bitsandbytes"
    echo ""
    log_info "  3. Recommended vLLM settings for RTX 5090:"
    log_info "       max_model_len: 8192  (start conservative, increase if VRAM allows)"
    log_info "       gpu_memory_utilization: 0.90"
    log_info "       enforce_eager: true"
    echo ""
}

main() {
    log_info "Gemma 4 31B Dense — Download Script"
    log_info "===================================="
    log_info "Models directory: ${MODELS_DIR}"
    echo ""

    check_dependencies
    check_disk_space
    download_model
    verify_download
    print_next_steps
}

main "$@"
