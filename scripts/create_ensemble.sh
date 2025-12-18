#!/bin/bash
# Create TRT-LLM Ensemble Models with Preprocessing/Postprocessing
# Following the official TensorRT-LLM Triton backend structure

set -euo pipefail

MODELS_DIR="${MODELS_DIR:-$HOME/models}"

create_ensemble() {
    local hf_model="$1"        # e.g., "Llama-3.1-8B-Instruct"
    local engine_name="$2"     # e.g., "Llama_3_1_8B_Instruct_trt"
    local short_name="$3"      # e.g., "llama" or "mistral"
    
    echo "========================================"
    echo "Creating ensemble for: ${hf_model}"
    echo "  TRT Engine: ${engine_name}"
    echo "  Short name: ${short_name}"
    echo "========================================"
    
    local preproc="${short_name}_preprocessing"
    local postproc="${short_name}_postprocessing"
    local ensemble="${short_name}_ensemble"
    
    mkdir -p "${MODELS_DIR}/${preproc}/1"
    mkdir -p "${MODELS_DIR}/${postproc}/1"
    mkdir -p "${MODELS_DIR}/${ensemble}/1"
    
    # ============================================
    # PREPROCESSING (tokenizer)
    # ============================================
    cat > "${MODELS_DIR}/${preproc}/config.pbtxt" << EOF
name: "${preproc}"
backend: "python"
max_batch_size: 8

input [
  {
    name: "QUERY"
    data_type: TYPE_STRING
    dims: [ -1 ]
  },
  {
    name: "REQUEST_OUTPUT_LEN"
    data_type: TYPE_INT32
    dims: [ -1 ]
    optional: true
  }
]

output [
  {
    name: "INPUT_ID"
    data_type: TYPE_INT32
    dims: [ -1 ]
  },
  {
    name: "REQUEST_INPUT_LEN"
    data_type: TYPE_INT32
    dims: [ 1 ]
  },
  {
    name: "REQUEST_OUTPUT_LEN"
    data_type: TYPE_INT32
    dims: [ -1 ]
  }
]

instance_group [
  { count: 1, kind: KIND_CPU }
]

parameters {
  key: "tokenizer_dir"
  value: { string_value: "/models/${hf_model}" }
}
EOF

    cat > "${MODELS_DIR}/${preproc}/1/model.py" << 'PYEOF'
import json
import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer

class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        tokenizer_dir = params.get("tokenizer_dir", {}).get("string_value", "")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def execute(self, requests):
        responses = []
        for request in requests:
            query = pb_utils.get_input_tensor_by_name(request, "QUERY").as_numpy()
            text = query[0][0].decode("utf-8") if query.ndim > 1 else query[0].decode("utf-8")
            
            output_len_tensor = pb_utils.get_input_tensor_by_name(request, "REQUEST_OUTPUT_LEN")
            output_len = 100
            if output_len_tensor is not None:
                output_len = int(output_len_tensor.as_numpy().flatten()[0])
            
            input_ids = self.tokenizer.encode(text, return_tensors="np").astype(np.int32).flatten()
            input_len = np.array([len(input_ids)], dtype=np.int32)
            req_output_len = np.array([output_len], dtype=np.int32)
            
            responses.append(pb_utils.InferenceResponse([
                pb_utils.Tensor("INPUT_ID", input_ids),
                pb_utils.Tensor("REQUEST_INPUT_LEN", input_len),
                pb_utils.Tensor("REQUEST_OUTPUT_LEN", req_output_len)
            ]))
        return responses

    def finalize(self):
        pass
PYEOF

    # ============================================
    # POSTPROCESSING (detokenizer)
    # ============================================
    cat > "${MODELS_DIR}/${postproc}/config.pbtxt" << EOF
name: "${postproc}"
backend: "python"
max_batch_size: 8

input [
  {
    name: "OUTPUT_ID"
    data_type: TYPE_INT32
    dims: [ -1 ]
  }
]

output [
  {
    name: "OUTPUT"
    data_type: TYPE_STRING
    dims: [ -1 ]
  }
]

instance_group [
  { count: 1, kind: KIND_CPU }
]

parameters {
  key: "tokenizer_dir"
  value: { string_value: "/models/${hf_model}" }
}
EOF

    cat > "${MODELS_DIR}/${postproc}/1/model.py" << 'PYEOF'
import json
import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer

class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        tokenizer_dir = params.get("tokenizer_dir", {}).get("string_value", "")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)

    def execute(self, requests):
        responses = []
        for request in requests:
            output_ids = pb_utils.get_input_tensor_by_name(request, "OUTPUT_ID").as_numpy()
            ids = output_ids.flatten().tolist()
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            out = np.array([[text]], dtype=object)
            responses.append(pb_utils.InferenceResponse([pb_utils.Tensor("OUTPUT", out)]))
        return responses

    def finalize(self):
        pass
PYEOF

    # ============================================
    # ENSEMBLE
    # ============================================
    cat > "${MODELS_DIR}/${ensemble}/config.pbtxt" << EOF
name: "${ensemble}"
platform: "ensemble"
max_batch_size: 8

input [
  {
    name: "text_input"
    data_type: TYPE_STRING
    dims: [ -1 ]
  },
  {
    name: "max_tokens"
    data_type: TYPE_INT32
    dims: [ -1 ]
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

ensemble_scheduling {
  step [
    {
      model_name: "${preproc}"
      model_version: -1
      input_map { key: "QUERY" value: "text_input" }
      input_map { key: "REQUEST_OUTPUT_LEN" value: "max_tokens" }
      output_map { key: "INPUT_ID" value: "_INPUT_ID" }
      output_map { key: "REQUEST_INPUT_LEN" value: "_REQUEST_INPUT_LEN" }
      output_map { key: "REQUEST_OUTPUT_LEN" value: "_REQUEST_OUTPUT_LEN" }
    },
    {
      model_name: "${engine_name}"
      model_version: -1
      input_map { key: "input_ids" value: "_INPUT_ID" }
      input_map { key: "input_lengths" value: "_REQUEST_INPUT_LEN" }
      input_map { key: "request_output_len" value: "_REQUEST_OUTPUT_LEN" }
      output_map { key: "output_ids" value: "_OUTPUT_ID" }
    },
    {
      model_name: "${postproc}"
      model_version: -1
      input_map { key: "OUTPUT_ID" value: "_OUTPUT_ID" }
      output_map { key: "OUTPUT" value: "text_output" }
    }
  ]
}
EOF

    echo "[SUCCESS] Created: ${preproc}, ${postproc}, ${ensemble}"
}

# Create ensembles
create_ensemble "Llama-3.1-8B-Instruct" "Llama_3_1_8B_Instruct_trt" "llama"
create_ensemble "Mistral-7B-Instruct-v0.3" "Mistral_7B_Instruct_v0_3_trt" "mistral"

echo ""
echo "Done! Restart Triton and test with:"
echo ""
echo 'curl -X POST "http://localhost:8000/v2/models/llama_ensemble/generate" \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '\''{"text_input": "Hello, how are you?", "max_tokens": 50}'\'''
