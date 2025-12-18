# Understanding TensorRT-LLM + Triton: A Deep Dive

## What Are We Actually Doing?

We're taking a HuggingFace model (like Llama-3.1-8B) and making it run FAST on your GPU. Here's the journey:

```
HuggingFace Model → TensorRT-LLM Engine → Triton Server → Your App
     (slow)              (fast)            (serves it)    (uses it)
```

---

## Part 1: Why TensorRT-LLM?

### The Problem with Normal PyTorch Inference

When you run a HuggingFace model normally:
```python
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
output = model.generate(input_ids)
```

This works, but it's slow because:
- PyTorch executes operations one at a time
- No GPU-specific optimizations
- Memory isn't managed efficiently

### What TensorRT-LLM Does

TensorRT-LLM compiles your model into an "engine" that:
- Fuses multiple operations into single GPU kernels
- Uses GPU-specific optimizations (tensor cores, etc.)
- Manages memory with KV caching
- Supports continuous batching (multiple requests at once)

**Result:** 2-10x faster inference depending on the model.

---

## Part 2: The Conversion Process

### Step 1: Convert HuggingFace → TRT-LLM Checkpoint

```bash
python convert_checkpoint.py \
  --model_dir /path/to/hf/model \
  --output_dir /path/to/checkpoint \
  --dtype float16
```

This extracts the weights and converts them to TRT-LLM's format.

### Step 2: Build the Engine

```bash
trtllm-build \
  --checkpoint_dir /path/to/checkpoint \
  --output_dir /path/to/engine \
  --gemm_plugin float16 \
  --max_batch_size 8 \
  --max_input_len 2048 \
  --max_seq_len 2560
```

This compiles everything into a GPU-optimized engine. The parameters matter:
- `max_batch_size`: How many requests can run simultaneously
- `max_input_len`: Maximum input tokens (affects memory)
- `max_seq_len`: Maximum total tokens (input + output)

**Trade-off:** Higher values = more VRAM usage but more flexibility.

---

## Part 3: Triton Inference Server

### What is Triton?

Triton is NVIDIA's model serving platform. Think of it as a "web server for AI models."

```
HTTP Request → Triton → Model → Response
```

### Why Use Triton?

1. **Multiple backends:** TensorRT, PyTorch, ONNX, Python, TensorRT-LLM
2. **Dynamic batching:** Combines multiple requests for efficiency
3. **Model management:** Load/unload models without restart
4. **Metrics:** Built-in Prometheus metrics

### The Model Repository

Triton expects models in a specific structure:
```
/models/
├── model_name/
│   ├── config.pbtxt      # Model configuration
│   └── 1/                # Version 1
│       └── model files
```

---

## Part 4: The Input/Output Problem

### What TRT-LLM Actually Expects

Here's the key insight that took us forever to figure out:

**TRT-LLM engines do NOT accept text.** They expect:

| Input | Type | Shape | Description |
|-------|------|-------|-------------|
| `input_ids` | INT32 | [batch, seq_len] | Tokenized input |
| `input_lengths` | INT32 | [batch, 1] | Length of each input |
| `request_output_len` | INT32 | [batch, 1] | Tokens to generate |

| Output | Type | Shape | Description |
|--------|------|-------|-------------|
| `output_ids` | INT32 | [batch, beam, seq_len] | All tokens (input + generated) |
| `sequence_length` | INT32 | [batch, 1] | Actual length |

### The tokenizer_dir Misconception

The config has a `tokenizer_dir` parameter:
```
parameters { key: "tokenizer_dir" value: { string_value: "/models/Llama-3.1-8B-Instruct" } }
```

**This does NOT enable automatic tokenization!** It's only used for:
- Guided decoding (JSON schema, regex constraints)
- Stop token detection

---

## Part 5: The BLS Solution

### What is BLS?

BLS = Business Logic Scripting. It's a Python model in Triton that can:
- Accept any input format
- Call other Triton models
- Transform data between steps
- Return any output format

### Our BLS Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        llama_bls                             │
│                                                              │
│  Input: {"text_input": "Hello!", "max_tokens": 20}          │
│                           │                                  │
│                           ▼                                  │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ 1. Apply Chat Template                               │    │
│  │    "Hello!" → "<|begin_of_text|>...<|eot_id|>..."   │    │
│  └─────────────────────────────────────────────────────┘    │
│                           │                                  │
│                           ▼                                  │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ 2. Tokenize                                          │    │
│  │    text → [128000, 128006, 882, 128007, ...]        │    │
│  └─────────────────────────────────────────────────────┘    │
│                           │                                  │
│                           ▼                                  │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ 3. Call TRT-LLM Engine                               │    │
│  │    input_ids, input_lengths, request_output_len     │    │
│  └─────────────────────────────────────────────────────┘    │
│                           │                                  │
│                           ▼                                  │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ 4. Decode Output                                     │    │
│  │    [128000, 128006, ...] → "Hello! How can I help?" │    │
│  └─────────────────────────────────────────────────────┘    │
│                           │                                  │
│  Output: {"text_output": "Hello! How can I help?"}          │
└─────────────────────────────────────────────────────────────┘
```

### The Decoupled Mode Challenge

TRT-LLM uses "decoupled mode" for streaming:
```
model_transaction_policy { decoupled: True }
```

This means:
- One request can produce multiple responses
- Each response contains partial output (streaming tokens)
- You must iterate through all responses

**The Code:**
```python
# This returns an iterator, not a single response!
infer_responses = infer_request.exec(decoupled=True)

for infer_response in infer_responses:
    # Each iteration gives you more tokens
    output = pb_utils.get_output_tensor_by_name(infer_response, "output_ids")
```

---

## Part 6: The Config Files

### TRT-LLM Engine Config (config.pbtxt)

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
  { name: "sequence_length", data_type: TYPE_INT32, dims: [ 1 ] }  # Required!
]

# These are ALL required, even if empty
parameters { key: "gpt_model_type" value: { string_value: "inflight_fused_batching" } }
parameters { key: "gpt_model_path" value: { string_value: "/models/Llama_3_1_8B_Instruct_trt/1" } }
parameters { key: "tokenizer_dir" value: { string_value: "/models/Llama-3.1-8B-Instruct" } }
parameters { key: "guided_decoding_backend" value: { string_value: "" } }
parameters { key: "xgrammar_tokenizer_info_path" value: { string_value: "" } }
```

### BLS Config (config.pbtxt)

```protobuf
name: "llama_bls"
backend: "python"
max_batch_size: 0  # 0 = no batching (handle one request at a time)

input [
  { name: "text_input", data_type: TYPE_STRING, dims: [ 1 ] },
  { name: "max_tokens", data_type: TYPE_INT32, dims: [ 1 ], optional: true }
]

output [
  { name: "text_output", data_type: TYPE_STRING, dims: [ -1 ] }
]

instance_group [
  { count: 1, kind: KIND_CPU }  # Runs on CPU (tokenization doesn't need GPU)
]

parameters {
  key: "tokenizer_dir"
  value: { string_value: "/models/Llama-3.1-8B-Instruct" }
}
parameters {
  key: "trt_model_name"
  value: { string_value: "Llama_3_1_8B_Instruct_trt" }
}
```

---

## Part 7: Memory Considerations

### What Uses VRAM?

1. **Model weights:** ~16GB for 8B model in FP16
2. **KV Cache:** Scales with `max_seq_len × batch_size × num_layers`
3. **Activation memory:** Temporary during inference

### The KV Cache

When generating text, the model needs to remember previous tokens. This is stored in the KV (Key-Value) cache.

```
max_tokens_in_kv_cache = num_blocks × tokens_per_block
memory = num_blocks × block_size × num_layers × 2 (K and V)
```

From our logs:
```
Number of blocks in KV cache primary pool: 3344
Number of tokens per block: 32
Total KV cache tokens: 107,008
Memory allocated: 13.06 GiB
```

### Why We Can't Load Two 8B Models

Your RTX 5090 has 32GB VRAM:
- Llama 8B: ~16GB weights + ~13GB KV cache = ~29GB
- Mistral 7B: ~14GB weights + ~13GB KV cache = ~27GB

Loading both simultaneously would need ~56GB. That's why we need model swapping!

---

## Part 8: The Request Flow

```
1. Client sends: POST /v2/models/llama_bls/generate
   {"text_input": "Hello!", "max_tokens": 20}

2. Triton routes to llama_bls Python model

3. BLS model.py execute():
   a. Extract text_input from request
   b. Apply chat template
   c. Tokenize to input_ids
   d. Create InferenceRequest for TRT-LLM
   e. Call exec(decoupled=True)
   f. Iterate through responses
   g. Decode output_ids to text
   h. Return text_output

4. Triton returns: {"text_output": "Hi there! How can I help?"}
```

---

## Summary: The Mental Model

Think of it like a restaurant:

| Component | Restaurant Analogy |
|-----------|-------------------|
| HuggingFace Model | Recipe book |
| TRT-LLM Conversion | Training a chef to cook faster |
| TRT-LLM Engine | The trained chef |
| Triton Server | The restaurant |
| BLS Model | The waiter (takes orders, delivers food) |
| config.pbtxt | The menu |
| KV Cache | The chef's memory of what's cooking |

The waiter (BLS) takes your order in plain English, translates it to kitchen language (tokens), gives it to the chef (TRT-LLM), and brings back your food (decoded text).
