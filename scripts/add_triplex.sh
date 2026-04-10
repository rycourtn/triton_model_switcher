#!/bin/bash
# Add SciPhi Triplex (Phi-3 based Knowledge Graph Extraction Model)
# Usage: ./scripts/add_triplex.sh

set -euo pipefail

# Configuration
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
TRITON_IMAGE="nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3"
MAX_BATCH_SIZE=8
MAX_INPUT_LEN=2048
MAX_SEQ_LEN=$((MAX_INPUT_LEN + 512))

# Model identifiers
MODEL_ID="SciPhi/Triplex"
MODEL_NAME="Triplex"
TRT_NAME="triplex_trt"
BLS_NAME="triplex_bls"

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

log_info "=========================================="
log_info "Adding SciPhi Triplex (Phi-3 based)"
log_info "=========================================="
log_info "HF Model Dir:  ${MODELS_DIR}/${MODEL_NAME}"
log_info "TRT Engine:    ${MODELS_DIR}/${TRT_NAME}"
log_info "BLS Wrapper:   ${MODELS_DIR}/${BLS_NAME}"
log_info "=========================================="

# ============================================================================
# STEP 1: Download from HuggingFace
# ============================================================================
download_model() {
    log_step "1/3 - Downloading Triplex from HuggingFace..."
    
    local target_dir="${MODELS_DIR}/${MODEL_NAME}"
    
    if [ -d "${target_dir}" ] && [ -f "${target_dir}/config.json" ]; then
        log_warn "Model already downloaded at ${target_dir}, skipping download"
        return 0
    fi
    
    mkdir -p "${target_dir}"
    
    huggingface-cli download "${MODEL_ID}" \
        --exclude "*.bin" \
        --exclude "*.gguf" \
        --exclude "*.ot" \
        --exclude "original/*" \
        --local-dir "${target_dir}" \
        --local-dir-use-symlinks False
    
    log_info "Download complete: ${target_dir}"
}

# ============================================================================
# STEP 2: Convert to TensorRT-LLM Engine (Phi-3 architecture)
# ============================================================================
convert_model() {
    log_step "2/3 - Converting to TensorRT-LLM engine (Phi3ForCausalLM)..."
    
    local output_dir="${MODELS_DIR}/${TRT_NAME}/1"
    
    if [ -f "${output_dir}/rank0.engine" ]; then
        log_warn "Engine already exists at ${output_dir}, skipping conversion"
        return 0
    fi
    
    mkdir -p "${output_dir}"
    
    log_info "Building engine with Phi3ForCausalLM (this takes 5-15 minutes)..."
    
    docker run --rm --gpus all --ipc=host --shm-size=16g \
        -v "${MODELS_DIR}:/models" \
        "${TRITON_IMAGE}" \
        python3 -c "
import tensorrt_llm
from tensorrt_llm.models import Phi3ForCausalLM
from tensorrt_llm.builder import BuildConfig

print('[1/3] Loading Triplex (Phi-3 based) model...')
model = Phi3ForCausalLM.from_hugging_face('/models/${MODEL_NAME}', dtype='bfloat16')

print('[2/3] Configuring build...')
build_config = BuildConfig(
    max_batch_size=${MAX_BATCH_SIZE},
    max_input_len=${MAX_INPUT_LEN},
    max_seq_len=${MAX_SEQ_LEN}
)
build_config.max_workspace_size = 4 * 1024 * 1024 * 1024
build_config.plugin_config.gpt_attention_plugin = 'bfloat16'
build_config.plugin_config.gemm_plugin = 'bfloat16'

print('[3/3] Building TensorRT engine...')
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
  },
  {
    name: "temperature"
    data_type: TYPE_FP32
    dims: [ 1 ]
    optional: true
  },
  {
    name: "repetition_penalty"
    data_type: TYPE_FP32
    dims: [ 1 ]
    optional: true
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
    
    log_info "TRT-LLM engine created: ${MODELS_DIR}/${TRT_NAME}"
}

# ============================================================================
# STEP 3: Create BLS Wrapper with Triplex-specific prompt/parsing
# ============================================================================
create_bls() {
    log_step "3/3 - Creating Triplex BLS wrapper..."
    
    local bls_dir="${MODELS_DIR}/${BLS_NAME}"
    
    if [ -f "${bls_dir}/1/model.py" ]; then
        log_warn "BLS already exists at ${bls_dir}, skipping"
        return 0
    fi
    
    mkdir -p "${bls_dir}/1"
    
    # Create config.pbtxt
    cat > "${bls_dir}/config.pbtxt" << 'EOF'
name: "triplex_bls"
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
  },
  {
    name: "entity_types"
    data_type: TYPE_STRING
    dims: [ -1 ]
    optional: true
  },
  {
    name: "predicates"
    data_type: TYPE_STRING
    dims: [ -1 ]
    optional: true
  }
]

output [
  {
    name: "text_output"
    data_type: TYPE_STRING
    dims: [ -1 ]
  },
  {
    name: "entities"
    data_type: TYPE_STRING
    dims: [ -1 ]
  },
  {
    name: "triplets"
    data_type: TYPE_STRING
    dims: [ -1 ]
  }
]

instance_group [
  { count: 1, kind: KIND_CPU }
]

parameters {
  key: "tokenizer_dir"
  value: { string_value: "/models/Triplex" }
}
parameters {
  key: "trt_model_name"
  value: { string_value: "triplex_trt" }
}
EOF

    # Create model.py with Triplex-specific prompt format and JSON parsing
    cat > "${bls_dir}/1/model.py" << 'PYTHON_EOF'
import json
import re
import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer

class TritonPythonModel:
    """
    Triplex BLS - Knowledge Graph Triplet Extraction
    
    Handles Triplex-specific prompt formatting and parses the JSON output
    containing entities and relationship triplets.
    
    Input format: Raw text to extract knowledge from
    Output format: JSON with entities and triplets
    
    Triplex output example:
    {"entities_and_triples": ["[1], PERSON:John Smith", "[2], ORGANIZATION:Acme Corp", "[1] CEO_OF [2]"]}
    """
    
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        self.tokenizer_dir = params.get("tokenizer_dir", {}).get("string_value", "")
        self.trt_model = params.get("trt_model_name", {}).get("string_value", "")
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_dir, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _format_triplex_prompt(self, text: str, entity_types: list = None, predicates: list = None) -> str:
        """
        Format input for Triplex model.
        
        Triplex expects:
        <|input|>
        [text to extract from]
        <|output|>
        
        Optionally with entity types and predicates to constrain extraction.
        """
        prompt_parts = []
        
        # Add entity types if provided
        if entity_types:
            prompt_parts.append(f"Entity types: {', '.join(entity_types)}")
        
        # Add predicates if provided  
        if predicates:
            prompt_parts.append(f"Predicates: {', '.join(predicates)}")
        
        # Add the main text
        prompt_parts.append(text)
        
        # Format with Triplex special tokens
        content = "\n".join(prompt_parts)
        return f"<|input|>\n{content}\n<|output|>"

    def _parse_triplex_output(self, raw_output: str) -> dict:
        """
        Parse Triplex JSON output into structured entities and triplets.
        
        Input: {"entities_and_triples": ["[1], PERSON:John Smith", "[2], ORGANIZATION:Acme Corp", "[1] CEO_OF [2]"]}
        
        Output: {
            "entities": [{"id": "1", "type": "PERSON", "name": "John Smith"}, ...],
            "triplets": [{"subject": "1", "predicate": "CEO_OF", "object": "2"}, ...],
            "raw": [original list]
        }
        """
        result = {
            "entities": [],
            "triplets": [],
            "raw": []
        }
        
        try:
            # Try to extract JSON from the output
            json_match = re.search(r'\{[^{}]*"entities_and_triples"[^{}]*\[.*?\][^{}]*\}', raw_output, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                items = data.get("entities_and_triples", [])
            else:
                # Try parsing the whole thing as JSON
                data = json.loads(raw_output)
                items = data.get("entities_and_triples", [])
            
            result["raw"] = items
            
            # Parse each item
            for item in items:
                item = item.strip()
                
                # Entity pattern: [id], TYPE:Name
                entity_match = re.match(r'\[(\d+)\],?\s*([A-Z_]+):(.+)', item)
                if entity_match:
                    result["entities"].append({
                        "id": entity_match.group(1),
                        "type": entity_match.group(2),
                        "name": entity_match.group(3).strip()
                    })
                    continue
                
                # Triplet pattern: [subject_id] PREDICATE [object_id]
                triplet_match = re.match(r'\[(\d+)\]\s+([A-Z_]+)\s+\[(\d+)\]', item)
                if triplet_match:
                    result["triplets"].append({
                        "subject": triplet_match.group(1),
                        "predicate": triplet_match.group(2),
                        "object": triplet_match.group(3)
                    })
                    
        except (json.JSONDecodeError, AttributeError) as e:
            # If parsing fails, return raw output
            result["parse_error"] = str(e)
            result["raw_text"] = raw_output
        
        return result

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
                
                # Get optional entity_types
                entity_types = None
                et_tensor = pb_utils.get_input_tensor_by_name(request, "entity_types")
                if et_tensor is not None:
                    et_np = et_tensor.as_numpy()
                    entity_types = [e.decode("utf-8") if isinstance(e, bytes) else e for e in et_np.flatten()]
                
                # Get optional predicates
                predicates = None
                pred_tensor = pb_utils.get_input_tensor_by_name(request, "predicates")
                if pred_tensor is not None:
                    pred_np = pred_tensor.as_numpy()
                    predicates = [p.decode("utf-8") if isinstance(p, bytes) else p for p in pred_np.flatten()]
                
                # Get max tokens
                max_tokens = 512  # Triplex needs more tokens for JSON output
                max_tokens_tensor = pb_utils.get_input_tensor_by_name(request, "max_tokens")
                if max_tokens_tensor is not None:
                    mt = max_tokens_tensor.as_numpy()
                    max_tokens = int(mt.flatten()[0])
                
                # Format prompt for Triplex
                formatted_prompt = self._format_triplex_prompt(text, entity_types, predicates)
                
                # Tokenize
                input_ids = self.tokenizer.encode(formatted_prompt, return_tensors="np").astype(np.int32).flatten()
                input_len = len(input_ids)
                
                # Create tensors for TRT-LLM
                input_ids_tensor = pb_utils.Tensor("input_ids", input_ids.reshape(1, -1))
                input_lengths_tensor = pb_utils.Tensor("input_lengths", np.array([[input_len]], dtype=np.int32))
                request_output_len_tensor = pb_utils.Tensor("request_output_len", np.array([[max_tokens]], dtype=np.int32))
                
                # Sampling parameters to reduce repetition
                temperature_tensor = pb_utils.Tensor("temperature", np.array([[0.1]], dtype=np.float32))
                repetition_penalty_tensor = pb_utils.Tensor("repetition_penalty", np.array([[1.15]], dtype=np.float32))
                
                # Call TRT-LLM model
                infer_request = pb_utils.InferenceRequest(
                    model_name=self.trt_model,
                    requested_output_names=["output_ids", "sequence_length"],
                    inputs=[
                        input_ids_tensor,
                        input_lengths_tensor,
                        request_output_len_tensor,
                        temperature_tensor,
                        repetition_penalty_tensor
                    ]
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
                
                # Decode output
                raw_output = self.tokenizer.decode(output_ids_flat, skip_special_tokens=True)
                
                # Remove the input prompt from output if present
                if formatted_prompt in raw_output:
                    raw_output = raw_output.replace(formatted_prompt, "").strip()
                
                # Parse Triplex output
                parsed = self._parse_triplex_output(raw_output)
                
                # Create output tensors
                text_output = json.dumps(parsed)
                entities_json = json.dumps(parsed.get("entities", []))
                triplets_json = json.dumps(parsed.get("triplets", []))
                
                out_tensor = pb_utils.Tensor("text_output", np.array([[text_output]], dtype=object))
                entities_tensor = pb_utils.Tensor("entities", np.array([[entities_json]], dtype=object))
                triplets_tensor = pb_utils.Tensor("triplets", np.array([[triplets_json]], dtype=object))
                
                responses.append(pb_utils.InferenceResponse([out_tensor, entities_tensor, triplets_tensor]))
                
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
    log_info "SUCCESS! Triplex ready to use"
    log_info "=========================================="
    log_info ""
    log_info "To load in Triton:"
    log_info "  curl -X POST http://localhost:8000/v2/repository/models/${TRT_NAME}/load"
    log_info "  curl -X POST http://localhost:8000/v2/repository/models/${BLS_NAME}/load"
    log_info ""
    log_info "To test knowledge graph extraction:"
    log_info '  curl -X POST http://localhost:8000/v2/models/triplex_bls/generate \'
    log_info '    -H "Content-Type: application/json" \'
    log_info '    -d '"'"'{"text_input": "John Smith is the CEO of Acme Corp, founded in 2020."}'"'"
    log_info ""
}

main
