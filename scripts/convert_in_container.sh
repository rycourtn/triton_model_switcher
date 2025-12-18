
set -euo pipefail

# Configuration
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
TRITON_IMAGE="nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3"
MAX_BATCH_SIZE=8
MAX_INPUT_LEN=2048
MAX_SEQ_LEN=$((MAX_INPUT_LEN + 512))

convert_model() {
    local model_name="$1"
    local sanitized_name=$(echo "${model_name}" | tr '-' '_' | tr '.' '_')_trt
    local output_dir="${MODELS_DIR}/${sanitized_name}/1"
    
    # 1. Skip if already done (Optional, remove if you want to force rebuild)
    if [ -f "${output_dir}/rank0.engine" ]; then
        echo "[INFO] Engine for ${model_name} already exists. Skipping."
        return
    fi
    
    mkdir -p "${output_dir}"
    
    # --- CRITICAL FIX FOR MISTRAL ---
    # TRT-LLM 0.19.0 uses LLaMAForCausalLM for Mistral models too.
    local model_cls="LLaMAForCausalLM"

    echo "========================================================================"
    echo "[INFO] Starting Build for: ${model_name}"
    echo "[INFO] Class: ${model_cls} | Architecture: sm_120 | Precision: bfloat16"
    echo "========================================================================"

    docker run --rm --gpus all --ipc=host --shm-size=16g \
        -v "${MODELS_DIR}:/models" \
        "${TRITON_IMAGE}" \
        python3 -c "
import tensorrt_llm
from tensorrt_llm.models import ${model_cls}
from tensorrt_llm.builder import BuildConfig
import os

try:
    print('[Step 1/3] Loading HuggingFace model into VRAM...')
    # Load model (Mistral v0.3 works fine with the Llama class loader)
    model = ${model_cls}.from_hugging_face('/models/${model_name}', dtype='bfloat16')

    print('[Step 2/3] Configuring Build...')
    build_config = BuildConfig(
        max_batch_size=${MAX_BATCH_SIZE},
        max_input_len=${MAX_INPUT_LEN},
        max_seq_len=${MAX_SEQ_LEN}
    )

    # --- MEMORY SAFETY ---
    # Cap workspace to 4GB to prevent OOM
    build_config.max_workspace_size = 4 * 1024 * 1024 * 1024
    
    # Use modern property assignment for plugins
    build_config.plugin_config.gpt_attention_plugin = 'bfloat16'
    build_config.plugin_config.gemm_plugin = 'bfloat16'

    print('[Step 3/3] Compiling TensorRT Engine...')
    engine = tensorrt_llm.build(model, build_config)

    print('Saving engine...')
    engine.save('/models/${sanitized_name}/1')

except Exception as e:
    print(f'\n[ERROR] Build failed: {e}')
    exit(1)
"
    
    # Triton Config - includes tokenizer_dir for proper inference
    cat > "${MODELS_DIR}/${sanitized_name}/config.pbtxt" << EOF
name: "${sanitized_name}"
backend: "tensorrtllm"
max_batch_size: ${MAX_BATCH_SIZE}
model_transaction_policy { decoupled: True }
parameters {
  key: "gpt_model_type"
  value: { string_value: "inflight_fused_batching" }
}
parameters {
  key: "gpt_model_path"
  value: { string_value: "/models/${sanitized_name}/1" }
}
parameters {
  key: "tokenizer_dir"
  value: { string_value: "/models/${model_name}" }
}
parameters {
  key: "guided_decoding_backend"
  value: { string_value: "" }
}
parameters {
  key: "xgrammar_tokenizer_info_path"
  value: { string_value: "" }
}
EOF

    echo "[SUCCESS] Model converted: ${sanitized_name}"
    echo ""
}

# Run conversions
convert_model "Llama-3.1-8B-Instruct"
convert_model "Mistral-7B-Instruct-v0.3"

echo "[INFO] All conversions complete!"