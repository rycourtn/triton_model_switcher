# Everything I Learned: TensorRT-LLM + Triton Inference Server

## The Core Problem We Solved

Converting HuggingFace models to TensorRT-LLM engines and serving them through Triton for faster inference and model swapping.

---

## Key Discovery #1: TRT-LLM Engines Don't Accept Text

**The Misconception:** We initially thought setting `tokenizer_dir` in the TRT-LLM config would enable automatic tokenization of `text_input`.

**The Reality:** The `tokenizer_dir` parameter is ONLY used for guided decoding (constrained generation). The raw TRT-LLM engine expects:
- `input_ids` (INT32 tensor) - tokenized input
- `input_lengths` (INT32 tensor) - length of input
- `request_output_len` (INT32 tensor) - how many tokens to generate

**The Fix:** Create a BLS (Business Logic Scripting) Python model that:
1. Accepts `text_input` (string)
2. Tokenizes using HuggingFace tokenizer
3. Calls TRT-LLM engine with proper tensors
4. Decodes output tokens back to text

---

## Key Discovery #2: Decoupled Mode is Mandatory

**The Problem:** TRT-LLM uses `model_transaction_policy { decoupled: True }` for streaming responses.

**What This Means:**
- The model can send multiple responses per request (streaming tokens)
- You CANNOT use simple `infer_request.exec()` - it won't work
- You MUST use `infer_request.exec(decoupled=True)` which returns an iterator

**The Code Pattern:**
```python
infer_responses = infer_request.exec(decoupled=True)
for infer_response in infer_responses:
    if infer_response.has_error():
        raise Exception(infer_response.error().message())
    output_tensor = pb_utils.get_output_tensor_by_name(infer_response, "output_ids")
```

**Failed Approach:** `async_exec(decoupled=True)` - requires an event loop which doesn't exist in Triton's Python backend execute() method.

---

## Key Discovery #3: Required Output Tensors

**The Error:** `sequence_length tensor must be present in list of output tensors`

**The Fix:** TRT-LLM config.pbtxt MUST include `sequence_length` in outputs:
```
output [
  { name: "output_ids", data_type: TYPE_INT32, dims: [ -1 ] },
  { name: "sequence_length", data_type: TYPE_INT32, dims: [ 1 ] }
]
```

And the BLS must request it:
```python
requested_output_names=["output_ids", "sequence_length"]
```

---

## Key Discovery #4: Required TRT-LLM Parameters

TRT-LLM 0.19.0 requires these parameters in config.pbtxt or it fails to load:
```
parameters { key: "gpt_model_type" value: { string_value: "inflight_fused_batching" } }
parameters { key: "gpt_model_path" value: { string_value: "/models/MODEL_NAME/1" } }
parameters { key: "tokenizer_dir" value: { string_value: "/models/HF_MODEL_NAME" } }
parameters { key: "guided_decoding_backend" value: { string_value: "" } }
parameters { key: "xgrammar_tokenizer_info_path" value: { string_value: "" } }
```

Even if you don't use guided decoding, you must include empty strings for those parameters.

---

## Key Discovery #5: Ensemble Models Don't Work Well Here

**What We Tried:** Creating preprocessing → TRT-LLM → postprocessing ensemble.

**Why It Failed:** Batch dimension mismatches between ensemble steps. The ensemble scheduler expects consistent batch dimensions, but tokenization can change sequence lengths unpredictably.

**Better Solution:** BLS (Business Logic Scripting) - a single Python model that handles the entire flow internally.

---

## Key Discovery #6: Chat Templates Matter

**The Symptom:** Model generates weird/random text like "I'm a 30-year-old woman..."

**The Cause:** Instruct models expect specific chat formatting:
```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>
Hello!<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

**The Fix:** Use the tokenizer's chat template:
```python
messages = [{"role": "user", "content": text}]
formatted_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

---

## Key Discovery #7: Output Contains Input Tokens

**The Issue:** TRT-LLM returns ALL tokens (input + generated) in `output_ids`.

**The Fix:** Skip input tokens when decoding:
```python
new_tokens = output_ids_flat[input_len:]
output_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
```

---

## Architecture That Works

```
┌─────────────────────────────────────────────────────────────┐
│                    Triton Inference Server                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐         ┌─────────────────────────────┐   │
│  │  llama_bls   │ ──────► │  Llama_3_1_8B_Instruct_trt  │   │
│  │  (Python)    │         │  (TensorRT-LLM backend)     │   │
│  │              │         │                             │   │
│  │ - Tokenize   │         │  - GPU inference            │   │
│  │ - Chat fmt   │         │  - Decoupled streaming      │   │
│  │ - Decode     │         │  - KV cache                 │   │
│  └──────────────┘         └─────────────────────────────┘   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## File Structure That Works

```
~/models/
├── Llama-3.1-8B-Instruct/          # Original HF model (for tokenizer)
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── ...
├── Llama_3_1_8B_Instruct_trt/      # TRT-LLM engine
│   ├── config.pbtxt
│   └── 1/
│       ├── config.json
│       ├── rank0.engine
│       └── ...
└── llama_bls/                       # BLS wrapper
    ├── config.pbtxt
    └── 1/
        └── model.py
```

---

## Commands That Work

**Build TRT-LLM Engine:**
```bash
trtllm-build \
  --checkpoint_dir /models/checkpoint \
  --output_dir /models/Llama_3_1_8B_Instruct_trt/1 \
  --gemm_plugin float16 \
  --max_batch_size 8 \
  --max_input_len 2048 \
  --max_seq_len 2560
```

**Load Models:**
```bash
curl -s -X POST "http://localhost:8000/v2/repository/models/Llama_3_1_8B_Instruct_trt/load"
curl -s -X POST "http://localhost:8000/v2/repository/models/llama_bls/load"
```

**Inference:**
```bash
curl -X POST "http://localhost:8000/v2/models/llama_bls/generate" \
  -H "Content-Type: application/json" \
  -d '{"text_input": "Hello!", "max_tokens": 20}'
```

---

## What NOT to Do

1. **Don't send text_input directly to TRT-LLM engine** - it expects tokenized tensors
2. **Don't use async_exec in BLS** - no event loop available
3. **Don't forget sequence_length output** - TRT-LLM requires it
4. **Don't skip the chat template for instruct models** - you'll get garbage
5. **Don't use ensemble models for tokenization** - batch dimension hell
6. **Don't forget guided_decoding_backend parameter** - even if empty, it's required
