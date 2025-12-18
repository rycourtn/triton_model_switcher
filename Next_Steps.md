# Next Steps: Universal Model Pipeline

## The Vision

A single command to add any model to the inference station:

```bash
./add_model.sh meta-llama/Llama-3.1-8B-Instruct
./add_model.sh mistralai/Mistral-7B-Instruct-v0.3
./add_model.sh openai/clip-vit-large-patch14
./add_model.sh microsoft/resnet-50
```

And it just works.

---

## Phase 1: Complete the Current LLM Pipeline

### 1.1 Fix the Chat Template in BLS (Immediate)

Update `~/models/llama_bls/1/model.py` to apply chat template:
```python
messages = [{"role": "user", "content": text}]
formatted_text = self.tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
```

### 1.2 Create Mistral BLS Model

Duplicate the llama_bls structure for Mistral:
```
~/models/
├── mistral_bls/
│   ├── config.pbtxt
│   └── 1/
│       └── model.py
```

### 1.3 Update the Router

Modify `src/hyper_swap_station/triton_client.py` to:
- Target BLS models instead of raw TRT engines
- Use the `/generate` endpoint with `text_input`

### 1.4 Test Model Swapping

Verify that:
- Loading llama_bls works
- Unloading llama_bls and loading mistral_bls works
- Inference works after swap

---

## Phase 2: Automated LLM Onboarding

### 2.1 Model Detection Script

Create `scripts/detect_model_type.py`:
```python
def detect_model_type(model_name: str) -> dict:
    """
    Detect model type and return configuration.
    
    Returns:
        {
            "type": "causal_lm" | "seq2seq" | "embedding" | "vision" | "classification",
            "architecture": "llama" | "mistral" | "qwen" | "bert" | "clip" | "resnet",
            "backend": "tensorrtllm" | "tensorrt" | "onnxruntime" | "python",
            "has_chat_template": True | False,
            "tokenizer_type": "sentencepiece" | "tiktoken" | "bpe",
        }
    """
```

### 2.2 Unified Conversion Script

Create `scripts/convert_model.py`:
```python
def convert_model(model_name: str, output_dir: str):
    """
    Automatically convert any supported model.
    
    1. Download from HuggingFace
    2. Detect model type
    3. Choose appropriate conversion method
    4. Build optimized engine
    5. Generate config.pbtxt
    6. Generate BLS wrapper if needed
    """
```

### 2.3 Config Generator

Create `scripts/generate_configs.py`:
```python
def generate_triton_config(model_info: dict) -> str:
    """Generate config.pbtxt based on model type."""
    
def generate_bls_model(model_info: dict) -> str:
    """Generate model.py for BLS wrapper."""
```

---

## Phase 3: Support Different Model Types

### 3.1 Embedding Models (e.g., GTE-Qwen2, NV-Embed)

**Input:** Text
**Output:** Float vector (embeddings)

```
┌─────────────┐     ┌──────────────────┐
│ embed_bls   │ ──► │ embedding_engine │
│ (tokenize)  │     │ (TensorRT)       │
└─────────────┘     └──────────────────┘
```

**Conversion:** Use TensorRT (not TRT-LLM) or ONNX Runtime

### 3.2 Vision Models (e.g., CLIP, ResNet)

**Input:** Image (base64 or URL)
**Output:** Classification or embeddings

```
┌─────────────┐     ┌──────────────────┐
│ vision_bls  │ ──► │ vision_engine    │
│ (preprocess)│     │ (TensorRT)       │
└─────────────┘     └──────────────────┘
```

**Conversion:** 
1. Export to ONNX: `torch.onnx.export()`
2. Convert to TensorRT: `trtexec --onnx=model.onnx --saveEngine=model.engine`

### 3.3 Multi-Modal Models (e.g., LLaVA, Qwen-VL)

**Input:** Text + Image
**Output:** Text

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ multimodal  │ ──► │ vision_encoder   │ ──► │ llm_engine      │
│ _bls        │     │ (TensorRT)       │     │ (TRT-LLM)       │
└─────────────┘     └──────────────────┘     └─────────────────┘
```

---

## Phase 4: The Universal Add Model Script

### 4.1 Main Script: `add_model.sh`

```bash
#!/bin/bash
MODEL_NAME=$1
OUTPUT_DIR=${2:-~/models}

echo "Adding model: $MODEL_NAME"

# Step 1: Detect model type
MODEL_INFO=$(python scripts/detect_model_type.py "$MODEL_NAME")

# Step 2: Download model
python scripts/download_model.py "$MODEL_NAME" "$OUTPUT_DIR"

# Step 3: Convert based on type
case $(echo $MODEL_INFO | jq -r '.type') in
  "causal_lm")
    ./scripts/convert_llm.sh "$MODEL_NAME" "$OUTPUT_DIR"
    ;;
  "embedding")
    ./scripts/convert_embedding.sh "$MODEL_NAME" "$OUTPUT_DIR"
    ;;
  "vision")
    ./scripts/convert_vision.sh "$MODEL_NAME" "$OUTPUT_DIR"
    ;;
esac

# Step 4: Generate configs
python scripts/generate_configs.py "$MODEL_NAME" "$OUTPUT_DIR"

# Step 5: Register with router
python scripts/register_model.py "$MODEL_NAME"

echo "Model $MODEL_NAME added successfully!"
```

### 4.2 Model Registry

Create `config/models.yaml`:
```yaml
models:
  llama-3.1-8b:
    hf_name: meta-llama/Llama-3.1-8B-Instruct
    type: causal_lm
    engine_name: Llama_3_1_8B_Instruct_trt
    bls_name: llama_bls
    vram_gb: 29
    
  mistral-7b:
    hf_name: mistralai/Mistral-7B-Instruct-v0.3
    type: causal_lm
    engine_name: Mistral_7B_Instruct_v0_3_trt
    bls_name: mistral_bls
    vram_gb: 27
    
  clip-vit-large:
    hf_name: openai/clip-vit-large-patch14
    type: vision_embedding
    engine_name: clip_vit_large_trt
    bls_name: clip_bls
    vram_gb: 2
```

---

## Phase 5: Smart Model Swapping

### 5.1 VRAM-Aware Scheduler

Update `src/hyper_swap_station/scheduler.py`:
```python
class VRAMScheduler:
    def __init__(self, total_vram_gb: float):
        self.total_vram = total_vram_gb
        self.loaded_models = {}
    
    def can_load(self, model_name: str) -> bool:
        """Check if model fits in available VRAM."""
        model_vram = self.get_model_vram(model_name)
        used_vram = sum(self.loaded_models.values())
        return (used_vram + model_vram) <= self.total_vram
    
    def get_eviction_candidates(self, required_vram: float) -> list:
        """Get models to unload to free up space."""
        # LRU or priority-based eviction
```

### 5.2 Preemptive Loading

```python
class PredictiveLoader:
    def __init__(self):
        self.request_history = []
    
    def predict_next_model(self) -> str:
        """Predict which model will be needed next."""
        # Based on request patterns, time of day, etc.
    
    def preload_if_possible(self):
        """Load predicted model if VRAM allows."""
```

---

## Phase 6: API Standardization

### 6.1 OpenAI-Compatible API

```python
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat endpoint."""
    
@app.post("/v1/embeddings")
async def embeddings(request: EmbeddingRequest):
    """OpenAI-compatible embedding endpoint."""
```

### 6.2 Unified Request Format

```python
class UniversalRequest(BaseModel):
    model: str
    input: Union[str, List[str], bytes]  # Text, batch, or image
    parameters: Optional[dict] = {}
```

---

## Implementation Priority

### Week 1: Complete LLM Pipeline
- [ ] Fix chat template in llama_bls
- [ ] Create mistral_bls
- [ ] Update router to use BLS models
- [ ] Test model swapping

### Week 2: Automation Scripts
- [ ] Model type detection
- [ ] Automated config generation
- [ ] Unified conversion script

### Week 3: Additional Model Types
- [ ] Embedding model support
- [ ] Vision model support
- [ ] Multi-modal exploration

### Week 4: Production Hardening
- [ ] VRAM-aware scheduling
- [ ] Error handling improvements
- [ ] Monitoring and metrics

---

## File Structure Goal

```
hyper-swap-station/
├── scripts/
│   ├── add_model.sh              # Main entry point
│   ├── detect_model_type.py      # Model type detection
│   ├── download_model.py         # HF download
│   ├── convert_llm.sh            # LLM conversion
│   ├── convert_embedding.sh      # Embedding conversion
│   ├── convert_vision.sh         # Vision conversion
│   ├── generate_configs.py       # Config generation
│   └── register_model.py         # Router registration
├── templates/
│   ├── bls/
│   │   ├── causal_lm.py          # Template for LLM BLS
│   │   ├── embedding.py          # Template for embedding BLS
│   │   └── vision.py             # Template for vision BLS
│   └── configs/
│       ├── tensorrtllm.pbtxt     # TRT-LLM config template
│       ├── tensorrt.pbtxt        # TensorRT config template
│       └── python.pbtxt          # Python backend template
├── config/
│   └── models.yaml               # Model registry
└── src/
    └── hyper_swap_station/
        ├── model_registry.py     # Model metadata management
        ├── vram_scheduler.py     # VRAM-aware scheduling
        └── ...
```

---

## Success Criteria

1. **Single Command:** `./add_model.sh <model_name>` works for any supported model
2. **Auto-Detection:** Script automatically determines model type and conversion method
3. **Zero Config:** No manual config.pbtxt or model.py editing required
4. **Smart Swapping:** Models load/unload based on VRAM availability
5. **Unified API:** Same endpoint format regardless of model type
