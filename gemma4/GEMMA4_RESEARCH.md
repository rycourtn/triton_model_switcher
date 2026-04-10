# Gemma 4 Research Notes

Everything learned while evaluating Gemma 4 for the Hyper-Swap Inference Station
on an RTX 5090 (32GB VRAM). Research conducted April 9, 2026.

---

## The Gemma 4 Family

Released April 2, 2026 by Google DeepMind. First Gemma release under Apache 2.0 license.
Built on the same research as Gemini 3. All models are multimodal (text + image input, text output).

| Model | Architecture | Total Params | Active Params | Context | Sliding Window | Modalities |
|-------|-------------|-------------|---------------|---------|----------------|------------|
| 31B | Dense Transformer | 31B | 31B (all) | 256K | 1024 tokens | Text, Image |
| 26B A4B | MoE — 128 experts | 26B | 3.8B | 256K | 1024 tokens | Text, Image |
| E4B | Dense + PLE | 7.9B (w/ embeddings) | 4.5B effective | 128K | 512 tokens | Text, Image, Audio |
| E2B | Dense + PLE | 5.1B (w/ embeddings) | 2.3B effective | 128K | 512 tokens | Text, Image, Audio |

Sources: [Google model card](https://ai.google.dev/gemma/docs/core/model_card_4),
[NVIDIA edge blog](https://developer.nvidia.com/blog/bringing-ai-closer-to-the-edge-and-on-device-with-gemma-4/),
[HuggingFace Gemma 4 blog](https://huggingface.co/blog/gemma4)

---

## HuggingFace Model IDs

- `google/gemma-4-31B-it` — 31B dense, instruction-tuned
- `google/gemma-4-31B` — 31B dense, base/pretrained
- `google/gemma-4-26B-A4B-it` — 26B MoE, instruction-tuned
- `google/gemma-4-26B-A4B` — 26B MoE, base/pretrained
- E4B and E2B variants also available under `google/gemma-4-E4B-it`, `google/gemma-4-E2B-it`

---

## Benchmark Comparison (instruction-tuned variants)

From Google's official model card (April 2026):

| Benchmark | 31B Dense | 26B A4B (MoE) | E4B | E2B | Gemma 3 27B (ref) |
|-----------|-----------|---------------|-----|-----|-------------------|
| MMLU Pro | 85.2% | 82.6% | 69.4% | 60.0% | 67.6% |
| AIME 2026 (no tools) | 89.2% | 88.3% | 42.5% | 37.5% | 20.8% |
| LiveCodeBench v6 | 80.0% | 77.1% | 52.0% | 44.0% | 29.1% |
| Codeforces ELO | 2150 | 1718 | 940 | 633 | 110 |
| GPQA Diamond | 84.3% | 82.3% | 58.6% | 43.4% | 42.4% |
| Tau2 (avg) | 76.9% | 68.2% | 42.2% | 24.5% | 16.2% |
| HLE (no tools) | 19.5% | 8.7% | — | — | — |
| HLE (with search) | 26.5% | 17.2% | — | — | — |
| BigBench Extra Hard | 74.4% | 64.8% | 33.1% | 21.9% | 19.3% |
| MMMLU | 88.4% | 86.3% | 76.6% | 67.4% | 70.7% |
| MMMU Pro (vision) | 76.9% | 73.8% | 52.6% | 44.2% | 49.7% |
| OmniDocBench 1.5 (↓) | 0.131 | 0.149 | 0.181 | 0.290 | 0.365 |
| MATH-Vision | 85.6% | 82.4% | 59.5% | 52.4% | 46.0% |
| MedXPertQA MM | 61.3% | 58.1% | 28.7% | 23.5% | — |

Key takeaway: The 31B dense is the quality leader. The 26B MoE is 2-3 points behind
on most benchmarks but falls harder on the toughest reasoning tasks (HLE, BigBench Extra Hard,
Codeforces). The E4B and E2B are a tier below — designed for edge/mobile, not workstation use.

---

## 31B Dense vs 26B A4B MoE — The Real Tradeoff

The 26B A4B only activates 3.8B parameters per token (out of 26B total). This means:
- Compute per token is dramatically lower (closer to running a 4B model)
- Throughput/latency is much better than the 31B dense
- But ALL 26B weights still need to live in VRAM — memory savings are modest

The 31B dense activates all 31B parameters every forward pass. Slower per token,
but simpler architecture and the best quality in the family.

For most benchmarks the gap is small (2-3 points). The 31B pulls ahead more on:
- Competitive coding: Codeforces ELO 2150 vs 1718
- Hard reasoning: HLE 19.5% vs 8.7%, BigBench Extra Hard 74.4% vs 64.8%
- Agentic tasks: Tau2 76.9% vs 68.2%

---

## VRAM Requirements

### RTX 5090: 32GB GDDR7, 512-bit bus, ~1.79 TB/s bandwidth

### 31B Dense
| Format | Size | Fits 32GB? | Notes |
|--------|------|-----------|-------|
| BF16 | ~61 GB | No | Needs 80GB class GPU |
| Q8 | ~33 GB | Barely no | Over budget before KV cache |
| Q4 (AWQ/GPTQ/NF4) | ~19 GB | Yes | Leaves ~13GB for KV cache + overhead |

### 26B A4B MoE
| Format | Size | Fits 32GB? | Notes |
|--------|------|-----------|-------|
| BF16 | ~50 GB | No | |
| Q8 | ~27 GB | Tight | Little room for context |
| Q4 | ~17 GB | Yes | ~15GB headroom |

### E4B
| Format | Size | Fits 32GB? | Notes |
|--------|------|-----------|-------|
| BF16 | ~16 GB | Yes | No quantization needed |

### E2B
| Format | Size | Fits 32GB? | Notes |
|--------|------|-----------|-------|
| BF16 | ~10 GB | Yes | No quantization needed |

Sources: [ggml-org GGUF listings](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF),
[Unsloth local guides](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF),
[avenchat VRAM guide](https://avenchat.com/blog/gemma-4-31b-vram-requirements)

---

## Quantization Notes

### 31B Dense (our chosen model)
Standard dense transformer. Quantization is well-understood and battle-tested.
- AWQ INT4: works, widely available pre-quantized checkpoints
- GPTQ INT4: works
- bitsandbytes NF4: works via vLLM on-the-fly quantization
- GGUF Q4_K_M: works for llama.cpp/Ollama

Research from large-scale studies (500K+ evaluations) shows:
- FP8 (W8A8): effectively lossless across all model scales
- INT8 (W8A8): 1-3% accuracy degradation, surprisingly low
- INT4 weight-only (W4A16): competitive with 8-bit, typically 1-3% loss

Source: ["Give Me BF16 or Give Me Death?" — arxiv.org/html/2411.02355](https://arxiv.org/html/2411.02355)

### 26B A4B MoE (NOT chosen — here's why)
Google stores MoE expert weights as fused 3D tensors. As of April 2026, no standard
quantization tool (AWQ, GPTQ, AutoRound) handles this natively. The community workarounds:
- GGUF quants work (llama.cpp/Ollama path)
- NVFP4 works on Blackwell GPUs
- bitsandbytes NF4 via vLLM: reported working but less tested
- Pre-baked AWQ checkpoints: unreliable, community attempts are early

This fused tensor issue is why we chose the 31B dense instead — proven quant path,
no architecture surprises.

Source: [NVIDIA Developer Forums — Gemma 4 vLLM thread](https://forums.developer.nvidia.com/t/gemma-4-models-which-vllm-version-any-prs-spotted/365490/76)

---

## Architecture Details

### What makes Gemma 4 different from Llama/Mistral

1. **Hybrid attention**: Alternates local sliding-window attention (1024 tokens for 31B/26B,
   512 for E4B/E2B) with full global attention layers. Reduces quadratic cost of long context.

2. **HuggingFace architecture class**: `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM`.
   This is NEW — not the same as Gemma 2 (`Gemma2ForCausalLM`) or Gemma 3 (`Gemma3ForCausalLM`).

3. **Per-Layer Embeddings (PLE)**: Used in E2B and E4B only. Each decoder layer gets its own
   small embedding per token. This is why "effective parameters" differ from total — the
   embeddings inflate the total but don't all participate in every layer.

4. **MoE routing** (26B A4B only): 128 total experts + 1 shared expert, 8 active per token.
   Router selects which experts fire. All expert weights must be in VRAM.

5. **Variable-resolution vision**: Configurable visual token budgets (70, 140, 280, 560, 1120
   tokens per image). Lower = faster, higher = better for OCR/small text.

6. **Native function calling**: Built-in tool use / structured output support.

7. **Configurable thinking mode**: `enable_thinking` option in the prompt format for
   chain-of-thought reasoning.

8. **Knowledge cutoff**: January 2025 (despite April 2026 release).

---

## TensorRT-LLM Compatibility

### Current state (April 2026)
TRT-LLM v0.21.0 support matrix lists: Gemma/Gemma2 under the TensorRT backend.
The codebase has model classes for:
- `GemmaForCausalLM`
- `Gemma2ForCausalLM`
- `Gemma3ForCausalLM`

**Gemma 4 (`Gemma4ForCausalLM`) is NOT supported yet.**

The existing conversion scripts in this project (`convert_to_trtllm.py`,
`convert_in_container.sh`) use `LLaMAForCausalLM` which will not work for Gemma's
different architecture (sliding window attention, softcapping, different head dims, etc.).

### What works instead
- **vLLM**: Day-0 Gemma 4 support. This is the recommended serving path.
- **Triton + vLLM backend**: Works. The `create_configs.py` script generates configs
  for this path. Gemma 4 31B slots in here.
- **Triton + TRT-LLM backend**: Does NOT work for Gemma 4 yet.

Source: [TRT-LLM support matrix](https://nvidia.github.io/TensorRT-LLM/0.21.0/reference/support-matrix.html),
[vLLM Gemma 4 announcement](https://vllm.ai/blog/gemma4)

---

## Serving on Triton (vLLM backend)

The project's `create_configs.py` generates Triton model repo configs with the vLLM backend.
Gemma 4 31B works through this path. Key config parameters for RTX 5090:

```
backend: "vllm"
gpu_memory_utilization: 0.90
max_model_len: 8192          # start conservative, increase if VRAM allows
enforce_eager: true           # skip CUDA graph warmup for faster loading
quantization: bitsandbytes    # 4-bit NF4 quantization
load_format: bitsandbytes
```

Note: `create_configs.py` does not currently pass quantization parameters.
This needs to be added for Gemma 4 to fit in 32GB.

---

## Comparison with Existing Models in This Project

| Model | Params | Architecture | TRT-LLM? | vLLM? | BF16 VRAM |
|-------|--------|-------------|----------|-------|-----------|
| Llama 3.1 8B Instruct | 8B | Dense | Yes | Yes | ~16 GB |
| Mistral 7B Instruct v0.3 | 7B | Dense | Yes | Yes | ~14 GB |
| **Gemma 4 31B-it** | **31B** | **Dense** | **No** | **Yes** | **~61 GB** |

Gemma 4 is significantly larger and requires quantization to fit on the 5090.
The existing models fit in BF16 without quantization.

---

## Competitive Landscape (April 2026)

How Gemma 4 31B compares to other open models:

- **DeepSeek-R1**: 671B total / 37B active (MoE). Still the reasoning reference point.
  Much larger, not comparable for single-GPU deployment.
- **Qwen 3.5**: Pushing hard on agent-native multimodality. Flagship is 397B-A17B.
  Also too large for single consumer GPU at full precision.
- **Llama 4 Scout**: 10M token context window ambition. Different design goals.
- **Gemma 4 31B**: Sits on a strong Pareto frontier for quality vs. local deployability.
  Ranked #3 on Arena AI text leaderboard at launch. Beats models 20x its size.

For single-GPU consumer deployment, Gemma 4 31B at Q4 is one of the strongest
options available as of April 2026.

---

## RTX 5090 Specs (for reference)

- GPU: NVIDIA GB202 (Blackwell consumer)
- VRAM: 32 GB GDDR7
- Memory bus: 512-bit
- Memory bandwidth: ~1.79 TB/s (78% improvement over RTX 4090)
- CUDA cores: 21,760
- Tensor cores: 680 (Blackwell architecture)
- TDP: 575W
- Price: $1,999

Source: [RunPod RTX 5090 guide](https://www.runpod.io/articles/guides/nvidia-rtx-5090)

---

## Decision Summary

**Chosen model: Gemma 4 31B Dense (`google/gemma-4-31B-it`)**

Why:
1. Best quality in the Gemma 4 family across all benchmarks
2. Standard dense transformer — quantization is proven and reliable
3. Q4 (~19GB) fits comfortably on RTX 5090 with room for KV cache
4. No MoE fused-tensor quantization headaches
5. Serves via Triton + vLLM backend (same path as existing Llama/Mistral models)
6. Apache 2.0 license

What we gave up:
- The 26B MoE would be faster per token (only 3.8B active vs 31B active)
- The 26B MoE is only 2-3 points behind on most benchmarks
- But its quantization story is immature and risky right now

---

## Open Questions / Future Work

1. **TRT-LLM support**: When TRT-LLM adds Gemma4ForCausalLM, the model could be
   converted to a TRT engine for better throughput. Watch the TRT-LLM releases.

2. **MoE quantization maturity**: If/when AWQ or GPTQ properly handle Gemma 4's
   fused 3D expert tensors, the 26B A4B becomes a very attractive option.

3. **create_configs.py update**: Needs quantization parameter support for models
   that don't fit in BF16 on the target GPU.

4. **Context length tuning**: Starting at 8192 tokens is conservative. With Q4 leaving
   ~13GB for KV cache, longer contexts may be possible. Needs testing.

5. **NVFP4 on Blackwell**: The 5090 is a Blackwell consumer GPU. NVIDIA's NVFP4
   quantized checkpoint (`nvidia/Gemma-4-31B-IT-NVFP4`) may work and could offer
   better quality-per-bit than generic NF4. Worth testing.
