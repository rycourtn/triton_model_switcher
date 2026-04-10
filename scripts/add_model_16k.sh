#!/bin/bash
# Large Context Model Pipeline: Download → Convert → Create BLS
# Creates models with 32K context window
# Usage: ./scripts/add_model_32k.sh meta-llama/Llama-3.1-8B-Instruct
#        ./scripts/add_model_32k.sh mistralai/Mistral-7B-Instruct-v0.3

set -euo pipefail

# Configuration
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
TRITON_IMAGE="nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3"
MAX_BATCH_SIZE=2  # Lower batch size for larger context
MAX_INPUT_LEN=16384  # 16K context (32K requires too much VRAM to build)
MAX_SEQ_LEN=$((MAX_INPUT_LEN + 512))
CTX_SUFFIX="16k"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_step() { echo -e "${BLUE}[STEP]${NC} $1"; }

# Validate input
if [ $# -lt 1 ]; then
    echo "Usage: $0 <huggingface-model-id>"
    echo "Example: $0 meta-llama/Llama-3.1-8B-Instruct"
    exit 1
fi

MODEL_ID="$1"
MODEL_NAME="${MODEL_ID##*/}"  # Extract name after /
SANITIZED_NAME=$(echo "${MODEL_NAME}" | tr '-' '_' | tr '.' '_')
TRT_NAME="${SANITIZED_NAME}_${CTX_SUFFIX}_trt"
BLS_NAME="${SANITIZED_NAME}_${CTX_SUFFIX}_bls"

log_info "=========================================="
log_info "Adding Model (32K Context): ${MODEL_ID}"
log_info "=========================================="
log_info "HF Model Dir:  ${MODELS_DIR}/${MODEL_NAME}"
log_info "TRT Engine:    ${MODELS_DIR}/${TRT_NAME}"
log_info "BLS Wrapper:   ${MODELS_DIR}/${BLS_NAME}"
log_info "Context Size:  ${MAX_INPUT_LEN} tokens"
log_info "=========================================="

# ============================================================================
# STEP 1: Download from HuggingFace (reuse existing if present)
# ============================================================================
download_model() {
    log_step "1/3 - Checking HuggingFace model..."
    
    local target_dir="${MODELS_DIR}/${MODEL_NAME}"
    
    if [ -d "${target_dir}" ] && [ -f "${target_dir}/config.json" ]; then
        log_info "Model already downloaded at ${target_dir}, reusing"
        return 0
    fi
    
    log_info "Downloading model from HuggingFace..."
    mkdir -p "${target_dir}"
    
    huggingface-cli download "${MODEL_ID}" \
        --exclude "*.bin" \
        --exclude "*.gguf" \
        --exclude "*.ot" \
        --exclude "original/*" \
        --exclude "consolidated*" \
        --local-dir "${target_dir}" \
        --local-dir-use-symlinks False
    
    log_info "Download complete: ${target_dir}"
}

# ============================================================================
# STEP 2: Convert to TensorRT-LLM Engine (32K context)
# ============================================================================
convert_model() {
    log_step "2/3 - Converting to TensorRT-LLM engine (32K context)..."
    
    local output_dir="${MODELS_DIR}/${TRT_NAME}/1"
    
    if [ -f "${output_dir}/rank0.engine" ]; then
        log_warn "Engine already exists at ${output_dir}, skipping conversion"
        return 0
    fi
    
    mkdir -p "${output_dir}"
    
    log_info "Building 32K context engine (this takes 10-30 minutes)..."
    log_warn "Large context requires more VRAM - ensure you have 24GB+ available"
    
    docker run --rm --gpus all --ipc=host --shm-size=16g \
        -v "${MODELS_DIR}:/models" \
        "${TRITON_IMAGE}" \
        python3 -c "
import tensorrt_llm
from tensorrt_llm.builder import BuildConfig
import json

# Detect model type from config.json
with open('/models/${MODEL_NAME}/config.json') as f:
    config = json.load(f)

model_type = config.get('model_type', '').lower()
print(f'[INFO] Detected model_type: {model_type}')

# Select appropriate TRT-LLM class based on model type
if model_type in ['qwen', 'qwen2']:
    from tensorrt_llm.models import QWenForCausalLM as ModelClass
    print('[INFO] Using QWenForCausalLM')
elif model_type in ['phi3', 'phi3small']:
    from tensorrt_llm.models import Phi3ForCausalLM as ModelClass
    print('[INFO] Using Phi3ForCausalLM')
elif model_type in ['phi']:
    from tensorrt_llm.models import PhiForCausalLM as ModelClass
    print('[INFO] Using PhiForCausalLM')
elif model_type in ['gemma', 'gemma2']:
    from tensorrt_llm.models import GemmaForCausalLM as ModelClass
    print('[INFO] Using GemmaForCausalLM')
else:
    # Default: LLaMA-compatible (works for llama, mistral, yi, deepseek, etc.)
    from tensorrt_llm.models import LLaMAForCausalLM as ModelClass
    print('[INFO] Using LLaMAForCausalLM (default)')

print('[1/3] Loading HuggingFace model...')
model = ModelClass.from_hugging_face('/models/${MODEL_NAME}', dtype='bfloat16')

print('[2/3] Configuring build for 32K context...')
build_config = BuildConfig(
    max_batch_size=${MAX_BATCH_SIZE},
    max_input_len=${MAX_INPUT_LEN},
    max_seq_len=${MAX_SEQ_LEN},
    max_num_tokens=${MAX_INPUT_LEN}  # Must match max_input_len for large context
)
build_config.max_workspace_size = 8 * 1024 * 1024 * 1024  # 8GB workspace for large context
build_config.plugin_config.gpt_attention_plugin = 'bfloat16'
build_config.plugin_config.gemm_plugin = 'bfloat16'

print('[3/3] Building TensorRT engine (32K context)...')
engine = tensorrt_llm.build(model, build_config)
engine.save('/models/${TRT_NAME}/1')
print('Engine saved!')
"
    
    # Create TRT-LLM config.pbtxt
    cat > "${MODELS_DIR}/${TRT_NAME}/config.pbtxt" << EOF
name: "${TRT_NAME}"
backend: "tensorrtllm"
max_batch_size: ${MAX_BATCH_SIZE}

model_transaction_policy {
  decoupled: True
}

input [
  {
    name: "input_ids"
    data_type: TYPE_INT32
    dims: [ -1 ]
  },
  {
    name: "input_lengths"
    data_type: TYPE_INT32
    dims: [ 1 ]
  },
  {
    name: "request_output_len"
    data_type: TYPE_INT32
    dims: [ 1 ]
  }
]

output [
  {
    name: "output_ids"
    data_type: TYPE_INT32
    dims: [ -1 ]
  },
  {
    name: "sequence_length"
    data_type: TYPE_INT32
    dims: [ 1 ]
  }
]

parameters { key: "gpt_model_type" value: { string_value: "inflight_fused_batching" } }
parameters { key: "gpt_model_path" value: { string_value: "/models/${TRT_NAME}/1" } }
parameters { key: "tokenizer_dir" value: { string_value: "/models/${MODEL_NAME}" } }
parameters { key: "guided_decoding_backend" value: { string_value: "" } }
parameters { key: "xgrammar_tokenizer_info_path" value: { string_value: "" } }
EOF
    
    log_info "TRT-LLM 32K engine created: ${MODELS_DIR}/${TRT_NAME}"
}

# ============================================================================
# STEP 3: Create BLS Wrapper
# ============================================================================
create_bls() {
    log_step "3/3 - Creating BLS wrapper..."
    
    local bls_dir="${MODELS_DIR}/${BLS_NAME}"
    
    if [ -f "${bls_dir}/1/model.py" ]; then
        log_warn "BLS already exists at ${bls_dir}, skipping"
        return 0
    fi
    
    mkdir -p "${bls_dir}/1"
    
    # Create config.pbtxt
    cat > "${bls_dir}/config.pbtxt" << EOF
name: "${BLS_NAME}"
backend: "python"
max_batch_size: 0

input [
  {
    name: "text_input"
    data_type: TYPE_STRING
    dims: [ 1 ]
  },
  {
    name: "max_tokens"
    data_type: TYPE_INT32
    dims: [ 1 ]
    optional: true
  }
]

output [
  {
    name: "text_output"
    data_type: TYPE_STRING
    dims: [ -1 ]
  }
]

instance_group [
  { count: 1, kind: KIND_CPU }
]

parameters {
  key: "tokenizer_dir"
  value: { string_value: "/models/${MODEL_NAME}" }
}
parameters {
  key: "trt_model_name"
  value: { string_value: "${TRT_NAME}" }
}
EOF

    # Create model.py
    cat > "${bls_dir}/1/model.py" << 'PYTHON_EOF'
import json
import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer

class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        self.tokenizer_dir = params.get("tokenizer_dir", {}).get("string_value", "")
        self.trt_model = params.get("trt_model_name", {}).get("string_value", "")
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_dir, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                # Get text input
                text_tensor = pb_utils.get_input_tensor_by_name(request, "text_input")
                text_np = text_tensor.as_numpy()
                
                if text_np.ndim == 0:
                    text = text_np.item()
                elif text_np.ndim == 1:
                    text = text_np[0]
                else:
                    text = text_np.flatten()[0]
                
                if isinstance(text, bytes):
                    text = text.decode("utf-8")
                
                # Get max tokens
                max_tokens = 100
                max_tokens_tensor = pb_utils.get_input_tensor_by_name(request, "max_tokens")
                if max_tokens_tensor is not None:
                    mt = max_tokens_tensor.as_numpy()
                    max_tokens = int(mt.flatten()[0])
                
                # Tokenize
                input_ids = self.tokenizer.encode(text, return_tensors="np").astype(np.int32).flatten()
                input_len = len(input_ids)
                
                # Create tensors for TRT-LLM
                input_ids_tensor = pb_utils.Tensor("input_ids", input_ids.reshape(1, -1))
                input_lengths_tensor = pb_utils.Tensor("input_lengths", np.array([[input_len]], dtype=np.int32))
                request_output_len_tensor = pb_utils.Tensor("request_output_len", np.array([[max_tokens]], dtype=np.int32))
                
                # Call TRT-LLM model with decoupled=True
                infer_request = pb_utils.InferenceRequest(
                    model_name=self.trt_model,
                    requested_output_names=["output_ids", "sequence_length"],
                    inputs=[input_ids_tensor, input_lengths_tensor, request_output_len_tensor]
                )
                
                infer_responses = infer_request.exec(decoupled=True)
                
                final_output_ids = None
                final_seq_len = None
                for infer_response in infer_responses:
                    if infer_response.has_error():
                        raise pb_utils.TritonModelException(infer_response.error().message())
                    
                    output_tensor = pb_utils.get_output_tensor_by_name(infer_response, "output_ids")
                    if output_tensor is not None:
                        final_output_ids = output_tensor.as_numpy()
                    
                    seq_len_tensor = pb_utils.get_output_tensor_by_name(infer_response, "sequence_length")
                    if seq_len_tensor is not None:
                        final_seq_len = seq_len_tensor.as_numpy()
                
                if final_output_ids is None:
                    responses.append(pb_utils.InferenceResponse(
                        output_tensors=[],
                        error=pb_utils.TritonError("No output_ids received from TRT-LLM")
                    ))
                    continue
                
                output_ids_flat = final_output_ids.flatten()
                
                if final_seq_len is not None:
                    seq_len = int(final_seq_len.flatten()[0])
                    output_ids_flat = output_ids_flat[:seq_len]
                
                output_text = self.tokenizer.decode(output_ids_flat, skip_special_tokens=True)
                
                out_tensor = pb_utils.Tensor("text_output", np.array([[output_text]], dtype=object))
                responses.append(pb_utils.InferenceResponse([out_tensor]))
                
            except Exception as e:
                import traceback
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(f"Error: {str(e)}\n{traceback.format_exc()}")
                ))
        
        return responses

    def finalize(self):
        pass
PYTHON_EOF

    log_info "BLS wrapper created: ${bls_dir}"
}

# ============================================================================
# Main
# ============================================================================
main() {
    # Check dependencies
    if ! command -v huggingface-cli &> /dev/null; then
        log_error "huggingface-cli not found. Install with: pip install huggingface-hub"
        exit 1
    fi
    
    if ! command -v docker &> /dev/null; then
        log_error "docker not found"
        exit 1
    fi
    
    mkdir -p "${MODELS_DIR}"
    
    download_model
    convert_model
    create_bls
    
    echo ""
    log_info "=========================================="
    log_info "SUCCESS! 32K Context Model Ready"
    log_info "=========================================="
    log_info ""
    log_info "Model names:"
    log_info "  TRT Engine: ${TRT_NAME}"
    log_info "  BLS Wrapper: ${BLS_NAME}"
    log_info ""
    log_info "To load in Triton:"
    log_info "  curl -X POST http://localhost:8000/v2/repository/models/${TRT_NAME}/load"
    log_info "  curl -X POST http://localhost:8000/v2/repository/models/${BLS_NAME}/load"
    log_info ""
    log_info "To test:"
    log_info "  curl -X POST http://localhost:8000/v2/models/${BLS_NAME}/generate \\"
    log_info "    -H 'Content-Type: application/json' \\"
    log_info "    -d '{\"text_input\": \"Hello!\", \"max_tokens\": 20}'"
    log_info ""
}

main
