# Hyper-Swap Inference Station - Complete Technical Summary

## What This Project Does

This project enables **fast model swapping** for LLM inference on a single GPU. Instead of waiting 30-60 seconds to load a new model, pre-compiled TensorRT-LLM engines can be swapped in ~2-3 seconds.

The system converts HuggingFace models to optimized TensorRT-LLM engines, serves them through NVIDIA Triton Inference Server, and wraps them with BLS (Business Logic Scripting) models that handle tokenization.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              User Request                                    │
│                    POST /v2/models/llama_bls/generate                       │
│                    {"text_input": "Hello!", "max_tokens": 50}               │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Triton Inference Server                              │
│                              (Port 8000)                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         BLS Model (Python)                              │ │
│  │                         e.g., llama_bls                                 │ │
│  │                                                                         │ │
│  │  1. Receive text_input string                                          │ │
│  │  2. Load tokenizer from HuggingFace model directory                    │ │
│  │  3. Tokenize: "Hello!" → [128000, 9906, 0]                             │ │
│  │  4. Create tensors: input_ids, input_lengths, request_output_len       │ │
│  │  5. Call TRT-LLM engine with exec(decoupled=True)                      │ │
│  │  6. Iterate through streaming responses                                 │ │
│  │  7. Decode output_ids back to text                                      │ │
│  │  8. Return text_output                                                  │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                      │                                       │
│                                      ▼                                       │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                    TRT-LLM Engine (GPU)                                 │ │
│  │                    e.g., Llama_3_1_8B_Instruct_trt                      │ │
│  │                                                                         │ │
│  │  - Pre-compiled TensorRT engine (~15GB)                                │ │
│  │  - Runs on GPU with optimized CUDA kernels                             │ │
│  │  - Uses inflight batching for concurrent requests                      │ │
│  │  - KV cache for efficient autoregressive generation                    │ │
│  │  - Decoupled mode for streaming token output                           │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Response                                        │
│              {"text_output": "Hello! How can I help you today?"}            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
~/models/                                    # Model repository (mounted in Triton)
├── Llama-3.1-8B-Instruct/                  # Original HuggingFace model
│   ├── config.json                          # Model architecture config
│   ├── tokenizer.json                       # Tokenizer vocabulary
│   ├── tokenizer_config.json                # Tokenizer settings
│   └── model-*.safetensors                  # Model weights (not used by TRT-LLM)
│
├── Llama_3_1_8B_Instruct_trt/              # TensorRT-LLM engine
│   ├── config.pbtxt                         # Triton model config
│   └── 1/                                   # Version 1
│       ├── config.json                      # TRT-LLM engine config
│       └── rank0.engine                     # Compiled TensorRT engine (~15GB)
│
├── llama_bls/                               # BLS wrapper model
│   ├── config.pbtxt                         # Triton model config
│   └── 1/
│       └── model.py                         # Python tokenization logic
│
├── Mistral-7B-Instruct-v0.3/               # HuggingFace model
├── Mistral_7B_Instruct_v0_3_trt/           # TRT-LLM engine
├── mistral_bls/                             # BLS wrapper
│
├── Qwen2.5-7B-Instruct/                    # HuggingFace model
├── Qwen2_5_7B_Instruct_trt/                # TRT-LLM engine
├── Qwen2_5_7B_Instruct_bls/                # BLS wrapper
│
├── Phi-3-small-8k-instruct/                # HuggingFace model
├── Phi_3_small_8k_instruct_trt/            # TRT-LLM engine
├── Phi_3_small_8k_instruct_bls/            # BLS wrapper
│
└── gemma-2-9b-it/                          # HuggingFace model
    gemma_2_9b_it_trt/                      # TRT-LLM engine
    gemma_2_9b_it_bls/                      # BLS wrapper
```

---

## The Conversion Pipeline

### Step 1: Download from HuggingFace

```bash
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct \
  --exclude "*.bin" --exclude "*.gguf" \
  --local-dir ~/models/Llama-3.1-8B-Instruct
```

Downloads:
- `config.json` - Architecture definition
- `tokenizer.json` - Vocabulary
- `*.safetensors` - Model weights

### Step 2: Convert to TensorRT-LLM Engine

```python
from tensorrt_llm.models import LLaMAForCausalLM
from tensorrt_llm.builder import BuildConfig

# Load HuggingFace model
model = LLaMAForCausalLM.from_hugging_face('/models/Llama-3.1-8B-Instruct', dtype='bfloat16')

# Configure build
build_config = BuildConfig(
    max_batch_size=8,
    max_input_len=2048,
    max_seq_len=2560
)

# Build and save engine
engine = tensorrt_llm.build(model, build_config)
engine.save('/models/Llama_3_1_8B_Instruct_trt/1')
```

This creates:
- `rank0.engine` - Compiled CUDA kernels optimized for your specific GPU
- `config.json` - Engine metadata

### Step 3: Create Triton Configs

**TRT-LLM Engine Config** (`config.pbtxt`):
```protobuf
name: "Llama_3_1_8B_Instruct_trt"
backend: "tensorrtllm"
max_batch_size: 8

model_transaction_policy {
  decoupled: True  # Required for streaming
}

input [
  { name: "input_ids", data_type: TYPE_INT32, dims: [ -1 ] },
  { name: "input_lengths", data_type: TYPE_INT32, dims: [ 1 ] },
  { name: "request_output_len", data_type: TYPE_INT32, dims: [ 1 ] }
]

output [
  { name: "output_ids", data_type: TYPE_INT32, dims: [ -1 ] },
  { name: "sequence_length", data_type: TYPE_INT32, dims: [ 1 ] }
]

parameters { key: "gpt_model_type" value: { string_value: "inflight_fused_batching" } }
parameters { key: "gpt_model_path" value: { string_value: "/models/Llama_3_1_8B_Instruct_trt/1" } }
parameters { key: "tokenizer_dir" value: { string_value: "/models/Llama-3.1-8B-Instruct" } }
parameters { key: "guided_decoding_backend" value: { string_value: "" } }
parameters { key: "xgrammar_tokenizer_info_path" value: { string_value: "" } }
```

**BLS Wrapper Config** (`config.pbtxt`):
```protobuf
name: "llama_bls"
backend: "python"
max_batch_size: 0

input [
  { name: "text_input", data_type: TYPE_STRING, dims: [ 1 ] },
  { name: "max_tokens", data_type: TYPE_INT32, dims: [ 1 ], optional: true }
]

output [
  { name: "text_output", data_type: TYPE_STRING, dims: [ -1 ] }
]

instance_group [ { count: 1, kind: KIND_CPU } ]

parameters { key: "tokenizer_dir" value: { string_value: "/models/Llama-3.1-8B-Instruct" } }
parameters { key: "trt_model_name" value: { string_value: "Llama_3_1_8B_Instruct_trt" } }
```

---

## Why BLS is Necessary

### The Problem

TRT-LLM engines expect **tokenized input** (integer arrays), not text:

```
Input Expected:  input_ids = [128000, 9906, 0]  (INT32 tensor)
Input We Have:   text_input = "Hello!"          (string)
```

The `tokenizer_dir` parameter in TRT-LLM config does NOT enable automatic tokenization. It's only used for guided decoding (JSON schema constraints).

### The Solution

BLS (Business Logic Scripting) is a Python model that runs in Triton and can call other models. Our BLS:

1. Accepts `text_input` (string)
2. Loads HuggingFace tokenizer
3. Tokenizes text to `input_ids`
4. Calls TRT-LLM engine
5. Decodes `output_ids` back to text
6. Returns `text_output`

### Decoupled Mode

TRT-LLM uses "decoupled mode" for streaming - one request produces multiple responses (one per token). The BLS must handle this:

```python
# This returns an iterator, not a single response
infer_responses = infer_request.exec(decoupled=True)

for infer_response in infer_responses:
    output = pb_utils.get_output_tensor_by_name(infer_response, "output_ids")
    # Each iteration may have more tokens
```

---

## Model Type Detection

Different model architectures require different TRT-LLM classes:

| HuggingFace model_type | TRT-LLM Class | Models |
|------------------------|---------------|--------|
| `llama` | `LLaMAForCausalLM` | Llama, Mistral, Yi, DeepSeek |
| `qwen`, `qwen2` | `QWenForCausalLM` | Qwen, Qwen2, Qwen2.5 |
| `phi3`, `phi3small` | `Phi3ForCausalLM` | Phi-3-mini, Phi-3-small |
| `phi` | `PhiForCausalLM` | Phi-1, Phi-2 |
| `gemma`, `gemma2` | `GemmaForCausalLM` | Gemma, Gemma 2 |

The `add_model.sh` script auto-detects this from `config.json`.

---

## Memory Layout

For an 8B parameter model in bfloat16:

```
Component                    Size
─────────────────────────────────────
Model Weights               ~15 GB
KV Cache (8 batch, 2560 seq) ~13 GB
Activation Memory            ~1 GB
CUDA Contexts                ~1 GB
─────────────────────────────────────
Total VRAM                  ~30 GB
```

Your RTX 5090 has 32GB, so one 8B model fits comfortably. Two would OOM.

---

## Triton Server Endpoints

### Inference
```bash
# Generate text (via BLS)
POST http://localhost:8000/v2/models/llama_bls/generate
{"text_input": "Hello!", "max_tokens": 50}

# Direct inference (via raw API)
POST http://localhost:8000/v2/models/llama_bls/infer
{
  "inputs": [
    {"name": "text_input", "datatype": "BYTES", "shape": [1], "data": ["Hello!"]},
    {"name": "max_tokens", "datatype": "INT32", "shape": [1], "data": [50]}
  ]
}
```

### Model Management
```bash
# List all models
GET http://localhost:8000/v2/repository/index

# Load a model
POST http://localhost:8000/v2/repository/models/{model_name}/load

# Unload a model
POST http://localhost:8000/v2/repository/models/{model_name}/unload

# Model metadata
GET http://localhost:8000/v2/models/{model_name}
```

### Health & Metrics
```bash
# Health checks
GET http://localhost:8000/v2/health/live
GET http://localhost:8000/v2/health/ready

# Prometheus metrics
GET http://localhost:8002/metrics
```

---

## Model Swapping Process

### To swap from Llama to Mistral:

```bash
# 1. Unload current model
curl -X POST http://localhost:8000/v2/repository/models/Llama_3_1_8B_Instruct_trt/unload
curl -X POST http://localhost:8000/v2/repository/models/llama_bls/unload

# 2. Load new model
curl -X POST http://localhost:8000/v2/repository/models/Mistral_7B_Instruct_v0_3_trt/load
curl -X POST http://localhost:8000/v2/repository/models/mistral_bls/load

# 3. Use new model
curl -X POST http://localhost:8000/v2/models/mistral_bls/generate \
  -H 'Content-Type: application/json' \
  -d '{"text_input": "Hello!", "max_tokens": 20}'
```

### Timing Breakdown

| Step | Time | Notes |
|------|------|-------|
| Unload from VRAM | ~1-2s | Free GPU memory |
| Load engine to VRAM | ~2-3s | If already in system RAM |
| Allocate KV cache | ~0.5-1s | Based on max_seq_len |
| CUDA context init | ~0.5s | One-time per load |
| **Total** | **~4-6s** | |

If engine is not in RAM (cold start): add ~10-15s for disk read.

---

## Scripts Reference

### `scripts/add_model.sh`
One-command model onboarding:
```bash
./scripts/add_model.sh meta-llama/Llama-3.1-8B-Instruct
```

Does:
1. Downloads from HuggingFace
2. Converts to TRT-LLM engine
3. Creates BLS wrapper
4. Generates all configs

### `scripts/start_triton_trtllm.sh`
Starts/stops Triton server:
```bash
./scripts/start_triton_trtllm.sh        # Start
./scripts/start_triton_trtllm.sh stop   # Stop
```

### `scripts/convert_in_container.sh`
Batch conversion of multiple models (legacy, use add_model.sh instead).

---

## Configuration Files

### `~/models/{model}_trt/config.pbtxt`
TRT-LLM engine configuration. Critical parameters:
- `gpt_model_type`: Must be `inflight_fused_batching`
- `gpt_model_path`: Path to engine directory
- `tokenizer_dir`: Path to HuggingFace model (for guided decoding only)
- `guided_decoding_backend`: Set to empty string if not using
- `xgrammar_tokenizer_info_path`: Set to empty string if not using

### `~/models/{model}_bls/config.pbtxt`
BLS wrapper configuration:
- `tokenizer_dir`: Path to HuggingFace model (for actual tokenization)
- `trt_model_name`: Name of TRT-LLM model to call

### `~/models/{model}_bls/1/model.py`
Python code that handles tokenization and model calling.

---

## Prometheus Metrics Available

```
# Request counts
nv_inference_request_success{model="llama_bls",version="1"}
nv_inference_request_failure{model="llama_bls",version="1"}

# Latency (microseconds)
nv_inference_request_duration_us{model="llama_bls",version="1"}
nv_inference_queue_duration_us{model="llama_bls",version="1"}
nv_inference_compute_infer_duration_us{model="llama_bls",version="1"}

# GPU metrics
nv_gpu_utilization{gpu_uuid="..."}
nv_gpu_memory_used_bytes{gpu_uuid="..."}
nv_gpu_memory_total_bytes{gpu_uuid="..."}

# Model-specific
nv_inference_count{model="llama_bls",version="1"}
nv_inference_exec_count{model="llama_bls",version="1"}
```

---

## Known Limitations

1. **Single GPU**: Can only load one large model at a time
2. **No chat templates**: BLS doesn't apply chat formatting (model generates completion-style)
3. **No streaming to client**: BLS waits for full response before returning
4. **Model-specific classes**: Some models need specific TRT-LLM classes (Qwen, Phi3, Gemma)
5. **Build time**: Engine compilation takes 5-15 minutes per model

---

## Tested Models

| Model | Status | TRT-LLM Class | Notes |
|-------|--------|---------------|-------|
| Llama-3.1-8B-Instruct | ✅ Working | LLaMAForCausalLM | |
| Mistral-7B-Instruct-v0.3 | ✅ Working | LLaMAForCausalLM | |
| Qwen2.5-7B-Instruct | ✅ Working | QWenForCausalLM | Must use QWen class |
| Phi-3-small-8k-instruct | ✅ Working | Phi3ForCausalLM | Must use Phi3 class |
| Gemma-2-9b-it | ⚠️ Builds | GemmaForCausalLM | May have runtime issues |

---

## Environment

- **GPU**: NVIDIA RTX 5090 (Blackwell, sm_120, 32GB VRAM)
- **Container**: `nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3`
- **TensorRT-LLM**: 0.19.0
- **Triton**: 2.58.0

---

## Quick Start

```bash
# 1. Add a model
./scripts/add_model.sh meta-llama/Llama-3.1-8B-Instruct

# 2. Start Triton
./scripts/start_triton_trtllm.sh

# 3. Load model
curl -X POST http://localhost:8000/v2/repository/models/Llama_3_1_8B_Instruct_trt/load
curl -X POST http://localhost:8000/v2/repository/models/llama_bls/load

# 4. Generate text
curl -X POST http://localhost:8000/v2/models/llama_bls/generate \
  -H 'Content-Type: application/json' \
  -d '{"text_input": "Hello!", "max_tokens": 50}'
```
