#!/bin/bash
# Download common embedding models for TensorRT conversion
#
# These are non-LLM models that can be converted to TensorRT
# for fast inference alongside your TRT-LLM models.
#
# Usage:
#   ./scripts/download_embedding_models.sh

set -euo pipefail

MODELS_DIR="${MODELS_DIR:-$HOME/models}"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }

# Popular embedding models (small, fast, good quality)
EMBEDDING_MODELS=(
    "sentence-transformers/all-MiniLM-L6-v2"      # 80MB, great for semantic search
    "sentence-transformers/all-mpnet-base-v2"     # 420MB, higher quality
    # "BAAI/bge-small-en-v1.5"                    # 130MB, excellent quality
    # "thenlper/gte-small"                        # 67MB, very fast
)

log_info "Embedding Model Downloader"
log_info "=========================="
log_info "Models directory: ${MODELS_DIR}"
echo

mkdir -p "${MODELS_DIR}"

for model in "${EMBEDDING_MODELS[@]}"; do
    model_name=$(basename "$model")
    model_dir="${MODELS_DIR}/${model_name}"
    
    if [ -d "$model_dir" ]; then
        log_warn "Model already exists: ${model_name}"
        continue
    fi
    
    log_info "Downloading: ${model}"
    
    # Use huggingface-cli if available, otherwise use Python
    if command -v huggingface-cli &> /dev/null; then
        huggingface-cli download "$model" --local-dir "$model_dir"
    else
        python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('${model}', local_dir='${model_dir}')
"
    fi
    
    log_info "Downloaded: ${model_name}"
done

echo
log_info "Download complete!"
log_info "To convert to TensorRT, run:"
log_info "  ./scripts/convert_in_trt_container.sh"
